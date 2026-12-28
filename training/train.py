import copy
import json
from functools import partial
from time import monotonic

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import CudaGraphModule
from torch.func import functional_call, stack_module_state, vmap
from torchrl.objectives.llm import GRPOLoss

from .arena import Arena, score
from .policy import HISTORY, Policy, load
from .tournament import tournament

GROUP = 8
STEPS = 800
TOURNAMENT_STEPS = 80
SIZE = 16
GROUPS = 16
WINDOWS = (4, 8, 16, HISTORY)
CHECK_EVERY = 25
PATIENCE = 4
MIN_STAGE = 150
MIN_GAIN = 0.02


def plateau(stage):
    target = -1.0
    improved = stage["start"]
    for check in stage["checks"]:
        if check["win_rate"] >= target + MIN_GAIN:
            target = check["win_rate"]
            improved = check["update"]
    step = stage["checks"][-1]["update"]
    return (
        step - stage["start"] >= MIN_STAGE and step - improved >= PATIENCE * CHECK_EVERY
    )


def stage_limit(updates, stages):
    if updates < 2 * PATIENCE * CHECK_EVERY + (len(WINDOWS) - 1) * MIN_STAGE:
        return updates
    return max(
        stages[-1]["start"] + MIN_STAGE,
        updates - (len(WINDOWS) - len(stages)) * MIN_STAGE,
    )


def advantages(rewards, group_size):
    groups = rewards.view(-1, group_size)
    centered = groups - groups.mean(1, keepdim=True)
    return (centered / groups.std(1, keepdim=True).clamp_min(1e-6)).flatten()


def sample(logits, group_size=1):
    noise = torch.empty_like(logits[::group_size]).exponential_().log_()
    return (logits - noise.repeat_interleave(group_size, dim=0)).argmax(-1)


def live_slots(alive, pairs):
    groups = alive.view(pairs, -1)
    width = groups.shape[1]
    largest = int(groups.sum(1).max())
    size = 1 << (max(1, largest) - 1).bit_length()
    if size >= width:
        return torch.arange(alive.numel())
    offsets = torch.arange(pairs)[:, None] * width
    return (groups.int().topk(size, 1).indices + offsets).flatten()


def make_rollout(policy, opponent, group_size=1):
    def predict(frames, other, slots):
        count = len(frames)
        if slots.numel() < count:
            frames = frames.index_select(0, slots)
            other = other.index_select(0, slots)
        logits, rivals = policy(frames), opponent(other)
        if slots.numel() < count:
            logits = logits.new_zeros((count, 5, 9)).index_copy_(0, slots, logits)
            rivals = rivals.new_zeros((count, 5, 9)).index_copy_(0, slots, rivals)
        action = sample(logits)
        rival = sample(rivals, group_size)
        logp = logits.log_softmax(-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, rival, logp

    graphs = {}

    def decide(frames, other, slots):
        if not policy.bias.is_cuda:
            return predict(frames, other, slots)
        size = slots.numel()
        if size not in graphs:
            graphs[size] = CudaGraphModule(predict)
        return graphs[size](frames, other, slots)

    pairs = SIZE * opponent.count if isinstance(opponent, Population) else 1
    local = (policy.local, opponent.local)
    history = max(policy.history, opponent.history)
    return partial(
        rollout, decide, policy.bias.device, local, group_size, history, pairs
    )


@torch.no_grad()
def rollout(
    decide,
    device,
    local,
    group_size,
    length,
    pairs,
    seeds,
    side,
    steps=STEPS,
    tape=None,
):
    records = []
    with Arena(seeds, local if side == 0 else local[::-1]) as arena:
        obs = arena.step()
        history = obs.to(device).unsqueeze(2).expand(-1, -1, length, -1)
        alive = (obs[:, :, 6] > 0).all(0)
        for tick in range(steps):
            frames = history[side]
            if tick % 16 == 0:
                slots = live_slots(alive, pairs).to(device)
            action, rival, logp = decide(frames, history[1 - side], slots)
            if group_size > 1:
                records.append((frames[:, -1].clone(), action, logp, alive))
            pair = torch.stack([action, rival] if side == 0 else [rival, action])
            pair = pair.byte()
            if tape is not None:
                tape.append(pair.transpose(0, 1))
            obs = arena.step(pair)
            alive = (obs[:, :, 6] > 0).all(0)
            if not alive.any():
                break
            history = torch.cat([history[:, :, 1:], obs.to(device).unsqueeze(2)], dim=2)

    own, enemy = obs[side, :, 6], obs[1 - side, :, 6]
    win = (own > 0) & (enemy == 0)
    loss = (enemy > 0) & (own == 0)
    if not records:
        return {
            "wins": int(win.sum()),
            "losses": int(loss.sum()),
            "draws": int((~win & ~loss).sum()),
        }
    reward = score(own, enemy).to(device)
    advantage = advantages(reward, group_size)
    frames, actions, logp, alive = (torch.stack(col, dim=1) for col in zip(*records))
    valid = alive.to(device)
    firing = (actions[..., 2] != 0) & (frames[..., 7] > 0)
    prefix = frames[:, :1].expand(-1, length - 1, -1)
    frames = torch.cat((prefix, frames), 1).unfold(1, length, 1).transpose(2, 3)
    mask = torch.ones_like(actions, dtype=torch.bool)
    mask[..., 3:] = firing[..., None]
    data = TensorDict(
        {
            "frames": frames,
            "actions": actions,
            "old": logp,
            "mask": mask,
            "advantage": advantage[:, None, None, None].expand(-1, valid.size(1), 1, 1),
        },
        batch_size=valid.shape,
    )
    return data, valid


def grpo(policy):
    objective = GRPOLoss(policy, entropy_coeff=0.003, masking_strategy="generic")
    objective.set_keys(action="actions", sample_log_prob="old")
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=0.0006, fused=policy.bias.is_cuda
    )
    return objective, optimizer


def optimize(objective, optimizer, data):
    for _ in range(2):
        indices = torch.randperm(len(data), device=data["frames"].device)
        result = objective(data[indices])
        loss = result.loss_objective + result.loss_entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            objective.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()


def evaluate(policy, opponents, count=128, seed=700001):
    results = {}
    for index, (label, opponent) in enumerate(opponents.items()):
        start = seed + index * count
        torch.manual_seed(start)
        play = make_rollout(policy, opponent)
        seeds = np.arange(start, start + count)
        scores = [play(seeds, side) for side in range(2)]
        results[label] = {
            key: sum(s[key] for s in scores) for key in ("wins", "losses", "draws")
        }
    return results


class Population:
    def __init__(self, bots, opponents=False):
        self.model = bots[0]
        self.local = self.model.local
        self.history = self.model.history
        self.bias = self.model.bias
        self.opponents = opponents
        self.count = len(bots)
        self.params, self.buffers = stack_module_state(bots)

    @torch.no_grad()
    def refresh(self, bots):
        for name, value in self.params.items():
            torch.stack([b.get_parameter(name) for b in bots], out=value)

    @torch.no_grad()
    def copy_to(self, bots):
        for name, params in self.params.items():
            torch._foreach_copy_(
                [bot.get_parameter(name) for bot in bots], params.unbind()
            )

    def __call__(self, frames):
        def predict(params, buffers, x):
            return functional_call(self.model, (params, buffers), x)

        if self.opponents:
            frames = (
                frames.unflatten(0, (SIZE, self.count, -1))
                .transpose(0, 1)
                .flatten(1, 2)
            )
        else:
            frames = frames.unflatten(0, (SIZE, -1))
        logits = vmap(predict)(self.params, self.buffers, frames)
        if self.opponents:
            logits = logits.unflatten(1, (SIZE, -1)).transpose(0, 1)
        return logits.reshape(-1, 5, 9)


def validate(learners, panel):
    play = make_rollout(learners, panel)
    seeds = np.arange(700001, 700001 + SIZE * SIZE * 4)
    with torch.random.fork_rng(devices=[0] if learners.bias.is_cuda else []):
        torch.manual_seed(700001)
        return sum(play(seeds, side)["wins"] for side in range(2)) / (2 * len(seeds))


def snapshot(bots, trainers):
    return copy.deepcopy(
        ([bot.state_dict() for bot in bots], [opt.state_dict() for _, opt in trainers])
    )


def restore(bots, trainers, saved):
    for bot, (_, optimizer), weights, state in zip(bots, trainers, *saved, strict=True):
        bot.load_state_dict(weights)
        optimizer.load_state_dict(state)


def train(out, updates, seed, previous=None, device="cpu", deadline=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = retained = 0
    stages = []
    panel = None
    if previous:
        row = json.loads((previous / "metrics.jsonl").read_text())
        start = row["updates"]
        retained = row["retained"]
        stages = row["stages"]
        bots = [load(previous / "round-1" / f"{i}.pt") for i in range(SIZE)]
    else:
        bots = [Policy().eval() for _ in range(SIZE)]
    for bot in bots:
        bot.to(device)
    trainers = [grpo(bot) for bot in bots]
    if previous:
        saved = torch.load(
            previous / "optimizers.pt", map_location="cpu", weights_only=True
        )
        for (_, optimizer), state in zip(trainers, saved, strict=True):
            optimizer.load_state_dict(state)
        reference = torch.load(
            previous / "panel.pt", map_location=device, weights_only=True
        )
        if reference:
            frozen = copy.deepcopy(bots)
            for bot, weights in zip(frozen, reference, strict=True):
                bot.history = stages[-1]["reference"]
                bot.load_state_dict(weights)
            panel = Population(frozen, opponents=True)

    folder = out / "round-1"
    folder.mkdir(parents=True)
    step = start
    while step < updates:
        if not stages or stages[-1]["plateau"] or stages[-1].get("budget"):
            length = WINDOWS[len(stages)]
            stage = {"history": length, "start": step, "checks": [], "plateau": False}
            stages.append(stage)
            if step:
                frozen = copy.deepcopy(bots)
                panel = Population(frozen, opponents=True)
        else:
            stage = stages[-1]
            length = stage["history"]
        for bot in bots:
            bot.history = length
        learners = Population(bots)
        opponents = Population(bots[:2], opponents=True)
        play = make_rollout(learners, opponents, GROUP)
        best = snapshot(bots, trainers) if stage["checks"] else None
        limit = min(updates, stage_limit(updates, stages))
        rivals = None
        while step < limit:
            if rivals is None or step % 10 == 0:
                rivals = copy.deepcopy(bots)
            opponents.refresh([rivals[i] for i in rng.choice(SIZE, 2, replace=False)])
            learners.refresh(bots)
            seeds = rng.integers(1, 2**32, GROUPS, dtype=np.uint32).repeat(GROUP)
            data, valid = play(np.tile(seeds, SIZE), step % 2)
            for (objective, optimizer), rows, mask in zip(
                trainers, data.chunk(SIZE), valid.chunk(SIZE), strict=True
            ):
                optimize(objective, optimizer, rows[mask])
            step += 1
            retained += 1
            if deadline is not None and step < updates and monotonic() >= deadline:
                print(f"Experiment time limit at update {step}/{updates}", flush=True)
                limit = updates = step
            if step == start + 1 or step % 10 == 0 or step == updates:
                print(f"Update {step}/{updates}, {length} frames", flush=True)
            if (step - stage["start"]) % CHECK_EVERY and step < limit:
                continue
            if panel is None:
                if step < PATIENCE * CHECK_EVERY:
                    continue
                frozen = copy.deepcopy(bots)
                panel = Population(frozen, opponents=True)
            stage["reference"] = panel.history
            learners.refresh(bots)
            rate = validate(learners, panel)
            stage["checks"].append({"update": step, "win_rate": rate})
            if best is None or rate > stage["rate"]:
                stage.update(best=step, rate=rate, retained=retained)
                best = snapshot(bots, trainers)
            print(f"Win rate {rate:.1%}, best at update {stage['best']}", flush=True)
            if plateau(stage):
                stage["plateau"] = True
                break
        if best is not None:
            restore(bots, trainers, best)
            retained = stage["retained"]
        if step < updates and not stage["plateau"]:
            stage["budget"] = True
        if stage["plateau"] or stage.get("budget"):
            panel = None
            print(f"Kept update {stage['best']} at {length} frames", flush=True)
            if length == HISTORY:
                break

    scores = tournament(bots, seed + step, TOURNAMENT_STEPS)
    torch.save([b.state_dict() for b in frozen] if panel else None, out / "panel.pt")
    for i, bot in enumerate(bots):
        torch.save(
            {
                "local": bot.local,
                "policy": bot.state_dict(),
                "update": retained,
                "history": bot.history,
            },
            folder / f"{i}.pt",
        )
    torch.save([opt.state_dict() for _, opt in trainers], out / "optimizers.pt")
    row = {
        "round": 1,
        "scores": scores,
        "seed": seed,
        "start": start,
        "history": length,
        "updates": step,
        "experiment": deadline is not None,
        "retained": retained,
        "stages": stages,
    }
    (out / "metrics.jsonl").write_text(json.dumps(row) + "\n")
