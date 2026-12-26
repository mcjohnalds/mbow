import copy
import json
import random
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import CudaGraphModule
from torchrl.objectives.llm import GRPOLoss

from .arena import Arena
from .policy import HISTORY, Policy

GROUP = 8
STEPS = 80
EVAL_INTERVAL = 25
PATIENCE = 4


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
    return partial(rollout, decide, policy.bias.device, group_size, local)


@torch.no_grad()
def rollout(decide, device, group_size, local, seeds, side, steps=STEPS, sequences=False):
    records = []
    trajectory = []
    with Arena(seeds, local if side == 0 else local[::-1]) as arena:
        obs = arena.step()
        history = obs.to(device).unsqueeze(2).expand(-1, -1, HISTORY, -1)
        alive = (obs[:, :, 6] > 0).all(0)
        for _ in range(steps):
            frames = history[side]
            action, rival, logp = decide(frames, history[1 - side])
            pair = torch.stack([action, rival] if side == 0 else [rival, action])
            if group_size > 1:
                records.append((frames, action, logp, alive))
            obs = arena.step(pair.byte())
            if sequences:
                trajectory.append(arena.trajectory_frame(side))
            alive = (obs[:, :, 6] > 0).all(0)
            if not sequences and not alive.any():
                break
            history = torch.cat([history[:, :, 1:], obs.to(device).unsqueeze(2)], dim=2)

    own, enemy = obs[side, :, 6], obs[1 - side, :, 6]
    win = (own > 0) & (enemy == 0)
    loss = (enemy > 0) & (own == 0)
    stats = {
        "wins": int(win.sum()),
        "losses": int(loss.sum()),
        "draws": int((~win & ~loss).sum()),
        "damage": round(float((1 - enemy).mean()) * 20, 2),
    }
    if not records:
        return stats
    reward = win.float() - loss.float() + own - enemy
    frames, actions, logp, alive = (torch.cat(col) for col in zip(*records))
    valid = alive.to(device)
    firing = (actions[:, 2] != 0) & (frames[:, -1, 7] > 0)
    mask = torch.ones_like(actions, dtype=torch.bool)
    mask[:, 3:] = firing[:, None]
    data = TensorDict(
        {
            "frames": frames,
            "actions": actions,
            "old": logp,
            "mask": mask,
        },
        batch_size=[len(valid)],
    )
    if sequences:
        data["valid"] = valid
        data["trajectory"] = torch.cat(trajectory).to(device)
        return data.view(len(records), -1).transpose(0, 1), reward.to(device)
    advantage = advantages(reward, group_size)
    data["advantage"] = advantage.to(device).repeat(len(records))[:, None, None]
    return data[valid], stats


def grpo(policy):
    objective = GRPOLoss(policy, entropy_coeff=0.003, masking_strategy="generic")
    objective.set_keys(action="actions", sample_log_prob="old")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0006, fused=policy.bias.is_cuda)
    return objective, optimizer


def optimize(objective, optimizer, data):
    for _ in range(2):
        indices = torch.randperm(len(data), device=data["frames"].device)
        for index in indices.split(16384):
            result = objective(data[index])
            loss = result.loss_objective + result.loss_entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(objective.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return round(result.entropy.item(), 3)


def evaluate(policy, opponents, count=128, seed=700001):
    results = {}
    for label, opponent in opponents.items():
        play = make_rollout(policy, opponent)
        seeds = np.arange(seed, seed + count)
        scores = [play(seeds, side) for side in range(2)]
        results[label] = {key: sum(s[key] for s in scores) for key in ("wins", "losses", "draws")}
    return results


def validate(policy, opponents):
    with torch.random.fork_rng():
        torch.manual_seed(700001)
        results = evaluate(policy, opponents)
    points = sum(r["wins"] + 0.5 * r["draws"] for r in results.values())
    games = sum(r["wins"] + r["losses"] + r["draws"] for r in results.values())
    return results, points / games


def train(
    path: Path,
    updates,
    groups,
    seed,
    device,
    validation,
    commit=lambda: None,
    archive=(),
    patience=PATIENCE,
    initial=None,
    self_play=True,
    peers=(),
):
    if not self_play and not archive and not peers:
        raise ValueError("Training without self-play requires opponents")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = Policy().to(device).eval()
    if initial is not None:
        if not initial.local:
            raise ValueError("GRPO requires local observations")
        policy.load_state_dict(initial.state_dict())
    opponent = copy.deepcopy(policy)
    play = make_rollout(policy, opponent, GROUP)
    pool = deque([copy.deepcopy(policy)] if self_play else [], maxlen=6)
    sources = [source for source in (pool, list(archive), peers) if source] if peers else []
    best_score = -1
    stale = 0
    objective, optimizer = grpo(policy)
    path.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    for update in range(1, updates + 1):
        seeds = np.array([rng.randrange(1, 2**32) for _ in range(groups)], dtype=np.uint32)
        candidates = rng.choice(sources) if sources else [*pool, *archive]
        opponent.load_state_dict(rng.choice(candidates).state_dict())
        data, stats = play(seeds.repeat(GROUP), update % 2)
        entropy = optimize(objective, optimizer, data)
        if self_play and update % 10 == 0:
            pool.append(copy.deepcopy(policy))
        check = update % EVAL_INTERVAL == 0 or update == updates
        if update == 1 or update % 10 == 0 or check:
            row = dict(
                update=update,
                seconds=round(time.monotonic() - start, 2),
                decisions=len(data),
                entropy=entropy,
                **stats,
            )
            if check:
                row["eval"], score = validate(policy, validation)
                checkpoint = {
                    "local": policy.local,
                    "policy": policy.state_dict(),
                    "update": update,
                }
                if score > best_score:
                    best_score = score
                    best_update = update
                    stale = 0
                    torch.save(checkpoint, path / "best.pt")
                else:
                    stale += 1
                row.update(score=score, best_update=best_update, stale=stale)
                finished = update == updates or stale >= patience
                if update % 100 == 0 or finished:
                    torch.save(checkpoint, path / f"policy-{update}.pt")
                if finished:
                    torch.save(checkpoint, path / "policy.pt")
            print(json.dumps(row), flush=True)
            with (path / "metrics.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if check:
                commit()
                if finished:
                    break
