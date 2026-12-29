import io
import json

import numpy as np
import torch
from tensordict.nn import CudaGraphModule

from .critic import Critic
from .interleave import replay_update
from .policy import Policy
from .selfplay import log_probs, policy_loss, trace
from .tournament import tournament
from .train import SIZE, STEPS, Population, sample


def seats(size, count, shift, device):
    first = torch.arange(size * count, device=device).view(size, count)
    second = first.roll(shift, 0) + first.numel()
    return torch.cat([first, second], 1)


def collect_games(predict, seeds, history, steps, order, critic=None):
    indices = order.flatten()
    inverse = indices.argsort()

    def decide(frames):
        actions, logp = predict(frames[indices])
        return actions[inverse], logp[inverse]

    return trace(decide, seeds, history, steps, order.device, critic)


def update(learners, optimizer, games, order, batches, batch_size):
    frames, actions, old, gain, live = games
    size = len(order)
    live = live[order].flatten(1)
    gain = gain[order].flatten(1)
    rms = ((gain.square() * live).sum(1) / live.sum(1)).sqrt().clamp_min(0.01)
    indices = torch.multinomial(live.float(), batches * batch_size, replacement=True)
    rows = torch.arange(size, device=order.device)[:, None]
    for idx in indices.split(batch_size, 1):
        duel = order[rows, idx // frames.size(1)]
        tick = idx % frames.size(1)
        inputs = frames[duel, tick].flatten(0, 1)
        chosen = actions[duel, tick].long().flatten(0, 1)
        logp = log_probs(learners(inputs), chosen).view(size, batch_size, -1)
        loss = policy_loss(logp, old[duel, tick], gain[rows, idx] / rms[:, None])
        optimizer.zero_grad(set_to_none=True)
        (size * loss).backward()
        optimizer.step()


def replay_references(bots, scores):
    leaders = np.argsort(scores)[::-1][: max(1, len(bots) // 4)]
    return Population([bots[i] for i in np.resize(leaders, len(bots))])


def train_league(seed, pilot, device="cuda", use_critic=False):
    torch.manual_seed(seed)
    bots = [Policy().eval().to(device) for _ in range(SIZE)]
    learners = Population(bots)
    count, steps, batch_size = (16, 16, 64) if pilot else (128, 96, 2048)
    critic = Critic(device) if use_critic else None
    if critic is not None:
        steps = STEPS
    warm, replay, finish = (1, 1, 0) if pilot else (80, 40, 80)
    batches = 2 if pilot else 32
    total = warm + replay + finish
    scale = None

    def decide(frames):
        logits = learners(frames)
        actions = sample(logits)
        return actions.byte(), log_probs(logits, actions)

    def optimizer(lr):
        return torch.optim.AdamW(
            learners.params.values(), lr=lr, fused=learners.bias.is_cuda
        )

    rng = np.random.default_rng(seed)
    predict = CudaGraphModule(decide) if learners.bias.is_cuda else decide
    opt = optimizer(0.0006)
    for phase, rounds in enumerate((warm, replay, finish)):
        if phase == 1:
            initial = replay_references(bots, tournament(bots, seed, steps))
            opt = optimizer(0.0002)
            replay_opt = optimizer(0.0005)
        for step in range(rounds):
            seeds = rng.integers(1, 2**32, SIZE * count, dtype=np.uint32)
            shift = int(rng.integers(1, SIZE))
            order = seats(SIZE, count, shift, device)
            games = collect_games(
                predict, seeds, learners.history, steps, order, critic
            )
            update(
                learners,
                opt,
                games,
                order,
                1 if pilot else (4 if phase == 0 else 8),
                batch_size,
            )
            if phase == 1:
                frames, actions, _, _, live = games
                side = step % 2
                tape = actions.unflatten(0, (2, -1)).movedim(0, 2)
                scale = replay_update(
                    learners,
                    initial,
                    replay_opt,
                    seeds,
                    side,
                    tape,
                    frames.chunk(2)[side],
                    live.chunk(2)[side],
                    batches,
                    scale,
                    critic,
                )
            if step == 0 or (step + 1) % 20 == 0:
                if critic is not None:
                    print(critic.metrics[-1], flush=True)
                print(f"Phase {phase + 1}, round {step + 1}/{rounds}", flush=True)
        learners.copy_to(bots)
    scores = tournament(bots, seed + replay, STEPS)
    result = {f"round-1/{i}.pt": checkpoint(bot) for i, bot in enumerate(bots)}
    metrics = {
        "round": 1,
        "seed": seed,
        "scores": scores,
        "updates": total,
        "population": "league",
        "experiment": True,
        "replay_rounds": replay,
        "batches": batches,
    }
    if critic is not None:
        result["critic.pt"] = serialize(critic.state_dict())
        metrics.update(critic_replay="variable", critic=critic.metrics)
    result["metrics.jsonl"] = (json.dumps(metrics) + "\n").encode()
    return result


def serialize(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def checkpoint(policy):
    return serialize(
        {
            "local": policy.local,
            "history": policy.history,
            "policy": policy.state_dict(),
        }
    )
