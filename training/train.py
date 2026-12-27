import copy
import json
from functools import partial

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import CudaGraphModule
from torch.func import functional_call, stack_module_state, vmap
from torchrl.objectives.llm import GRPOLoss

from .arena import Arena
from .policy import HISTORY, Policy, load
from .tournament import tournament

GROUP = 8
STEPS = 800
TOURNAMENT_STEPS = 80
SIZE = 16
GROUPS = 16


def history_for_update(update):
    if update <= 200:
        return 4
    if update <= 325:
        return 8
    if update <= 475:
        return 16
    return HISTORY


def advantages(rewards, group_size):
    groups = rewards.view(-1, group_size)
    centered = groups - groups.mean(1, keepdim=True)
    return (centered / groups.std(1, keepdim=True).clamp_min(1e-6)).flatten()


def sample(logits, group_size=1):
    noise = torch.empty_like(logits[::group_size]).exponential_().log_()
    return (logits - noise.repeat_interleave(group_size, dim=0)).argmax(-1)


def make_rollout(policy, opponent, group_size=1):
    def decide(frames, other):
        logits = policy(frames)
        action = sample(logits)
        rival = sample(opponent(other), group_size)
        logp = logits.log_softmax(-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, rival, logp

    if policy.bias.is_cuda and group_size > 1:
        decide = CudaGraphModule(decide)
    local = (policy.local, opponent.local)
    history = max(policy.history, opponent.history)
    return partial(rollout, decide, policy.bias.device, local, group_size, history)


@torch.no_grad()
def rollout(decide, device, local, group_size, length, seeds, side, steps=STEPS):
    records = []
    with Arena(seeds, local if side == 0 else local[::-1]) as arena:
        obs = arena.step()
        history = obs.to(device).unsqueeze(2).expand(-1, -1, length, -1)
        alive = (obs[:, :, 6] > 0).all(0)
        for _ in range(steps):
            frames = history[side]
            action, rival, logp = decide(frames, history[1 - side])
            pair = torch.stack([action, rival] if side == 0 else [rival, action])
            if group_size > 1:
                records.append((frames[:, -1].clone(), action, logp, alive))
            obs = arena.step(pair.byte())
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
    reward = (win.float() - loss.float() + own - enemy).to(device)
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
    for label, opponent in opponents.items():
        play = make_rollout(policy, opponent)
        seeds = np.arange(seed, seed + count)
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
        self.params, self.buffers = stack_module_state(bots)

    @torch.no_grad()
    def refresh(self, bots):
        for name, value in self.params.items():
            torch.stack([b.get_parameter(name) for b in bots], out=value)

    def __call__(self, frames):
        def predict(params, buffers, x):
            return functional_call(self.model, (params, buffers), x)

        if self.opponents:
            frames = frames.unflatten(0, (SIZE, 2, -1)).transpose(0, 1).flatten(1, 2)
        else:
            frames = frames.unflatten(0, (SIZE, -1))
        logits = vmap(predict)(self.params, self.buffers, frames)
        if self.opponents:
            logits = logits.unflatten(1, (SIZE, -1)).transpose(0, 1)
        return logits.reshape(-1, 5, 9)


def train(out, updates, seed, previous=None, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = 0
    if previous:
        start = json.loads((previous / "metrics.jsonl").read_text())["updates"]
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
    folder = out / "round-1"
    folder.mkdir(parents=True)
    length = None
    for step in range(start, updates):
        window = history_for_update(step + 1)
        if window != length:
            length = window
            for bot in bots:
                bot.history = length
            learners = Population(bots)
            opponents = Population(bots[:2], opponents=True)
            play = make_rollout(learners, opponents, GROUP)
            rivals = copy.deepcopy(bots)
        elif step % 10 == 0:
            rivals = copy.deepcopy(bots)
        opponents.refresh([rivals[i] for i in rng.choice(SIZE, 2, replace=False)])
        learners.refresh(bots)
        seeds = rng.integers(1, 2**32, GROUPS, dtype=np.uint32).repeat(GROUP)
        data, valid = play(np.tile(seeds, SIZE), step % 2)
        for (objective, optimizer), rows, mask in zip(
            trainers, data.chunk(SIZE), valid.chunk(SIZE), strict=True
        ):
            optimize(objective, optimizer, rows[mask])
        if step == start or (step + 1) % 10 == 0 or step + 1 == updates:
            print(f"Update {step + 1}/{updates}", flush=True)

    scores = tournament(bots, seed + updates, TOURNAMENT_STEPS)
    for i, bot in enumerate(bots):
        torch.save(
            {
                "local": bot.local,
                "policy": bot.state_dict(),
                "update": updates,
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
        "updates": updates,
    }
    (out / "metrics.jsonl").write_text(json.dumps(row) + "\n")
