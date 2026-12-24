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


def advantages(rewards, group_size):
    groups = rewards.view(-1, group_size)
    centered = groups - groups.mean(1, keepdim=True)
    return (centered / groups.std(1, keepdim=True).clamp_min(1e-6)).flatten()


def sample(logits, group_size=1):
    noise = torch.empty_like(logits[::group_size]).exponential_().log_()
    return (logits - noise.repeat_interleave(group_size, dim=0)).argmax(-1)


def archer(frames, strafe):
    obs = frames[:, -1]
    actions = torch.zeros((len(obs), 5), dtype=torch.long, device=obs.device)
    actions[:, 0] = 5 if strafe else 4
    actions[:, 2] = (obs[:, 7] == 1).long()
    actions[:, 3:] = 3
    return actions


def make_rollout(policy, opponent, group_size=1):
    def decide(frames, other):
        logits = policy(frames)
        action = sample(logits)
        if isinstance(opponent, Policy):
            rival = sample(opponent(other), group_size)
        else:
            rival = archer(other, opponent == "strafe")
        logp = logits.log_softmax(-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, rival, logp

    if policy.bias.is_cuda and group_size > 1:
        decide = CudaGraphModule(decide)
    local = (policy.local, opponent.local if isinstance(opponent, Policy) else True)
    return partial(rollout, decide, policy.bias.device, group_size, local)


@torch.no_grad()
def rollout(decide, device, group_size, local, seeds, side, steps=STEPS):
    records = []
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
            alive = (obs[:, :, 6] > 0).all(0)
            if not alive.any():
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
    advantage = advantages(reward, group_size)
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
            "advantage": advantage.to(device).repeat(len(records))[:, None, None],
        },
        batch_size=[len(valid)],
    )
    return data[valid], stats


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


def train(path: Path, updates, groups, seed, device, commit=lambda: None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = Policy().to(device).eval()
    opponent = copy.deepcopy(policy)
    play = make_rollout(policy, opponent, GROUP)
    initial = copy.deepcopy(policy)
    pool = deque([initial], maxlen=6)
    objective = GRPOLoss(policy, entropy_coeff=0.003, masking_strategy="generic")
    objective.set_keys(action="actions", sample_log_prob="old")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0006, fused=policy.bias.is_cuda)
    path.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    for update in range(1, updates + 1):
        seeds = np.array([rng.randrange(1, 2**32) for _ in range(groups)], dtype=np.uint32)
        opponent.load_state_dict(rng.choice(pool).state_dict())
        data, stats = play(seeds.repeat(GROUP), update % 2)
        entropy = optimize(objective, optimizer, data)
        if update % 10 == 0:
            pool.append(copy.deepcopy(policy))
        if update == 1 or update % 10 == 0 or update == updates:
            row = dict(
                update=update,
                seconds=round(time.monotonic() - start, 2),
                decisions=len(data),
                entropy=entropy,
                **stats,
            )
            if update % 100 == 0 or update == updates:
                row["eval"] = evaluate(
                    policy,
                    {"initial": initial, "still": "still", "strafe": "strafe", "recent": pool[0]},
                )
                torch.save(
                    {"local": policy.local, "policy": policy.state_dict()},
                    path / f"policy-{update}.pt",
                )
            print(json.dumps(row), flush=True)
            with (path / "metrics.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if "eval" in row:
                commit()
