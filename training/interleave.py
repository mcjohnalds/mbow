import copy
import json

import numpy as np
import torch

from .arena import alternatives
from .direct import checkpoint, objective
from .selfplay import self_play
from .tournament import tournament
from .train import (
    GROUP,
    GROUPS,
    SIZE,
    TOURNAMENT_STEPS,
    Population,
    grpo,
    make_rollout,
    optimize,
)


def replay_update(
    learners,
    initial,
    optimizer,
    seeds,
    side,
    tape,
    frames,
    valid,
    batches,
    scale,
    critic=None,
):
    with torch.no_grad():
        device = learners.bias.device
        frames, mask = frames[::2], valid[::2]
        if critic is None:
            scores = alternatives(seeds[::2], tape[::2], side, 5, 1).to(device)
            scores = scores.flatten(0, 1)
            frames = frames.flatten(0, 1)
            indices = torch.multinomial(
                mask.flatten().float(), SIZE * batches * 512, replacement=True
            )
        else:
            frames, scores = critic.replay(seeds[::2], tape[::2], side, frames, mask)
            indices = torch.randint(len(frames), (SIZE * batches * 512,), device=device)
        best = (scores + learners.bias).amax(-1, keepdim=True)
        cost = best - scores
        if critic is None:
            cost = (cost / 0.35).clamp(0, 1)
        cost = cost[indices].unflatten(0, (SIZE, -1))
        frames = frames[indices]
        groups = frames.unflatten(0, (SIZE, -1))
        prior = torch.cat(
            [
                initial(chunk.flatten(0, 1)).softmax(-1).unflatten(0, (SIZE, -1))
                for chunk in groups.split(1024, 1)
            ],
            1,
        )
        if scale is None:
            scale = frames[:, -1].std(0).clamp(0.01, 1)
        frames = (frames / scale).unflatten(0, (SIZE, -1))
        learners.params["embed.weight"].mul_(scale)
    for inputs, target, penalties in zip(
        frames.split(512, 1), prior.split(512, 1), cost.split(512, 1), strict=True
    ):
        logits = learners(inputs.flatten(0, 1)).view_as(target)
        loss = objective(logits, target, penalties)
        optimizer.zero_grad(set_to_none=True)
        (loss * SIZE).backward()
        optimizer.step()
    with torch.no_grad():
        learners.params["embed.weight"].div_(scale)
    return scale


def train_population(bots, seed, pilot):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trainers = [grpo(bot) for bot in bots]
    initial = Population(bots)
    learners = Population(bots)
    opponents = Population(bots[:2], opponents=True)
    play = make_rollout(learners, opponents, GROUP)
    optimizer = torch.optim.AdamW(
        learners.params.values(), lr=0.0005, fused=learners.bias.is_cuda
    )
    rounds, batches, finish = (1, 2, 1) if pilot else (60, 32, 20)
    scale = None
    for step in range(rounds + finish):
        if step % 10 == 0:
            rivals = copy.deepcopy(bots)
        opponents.refresh([rivals[i] for i in rng.choice(SIZE, 2, replace=False)])
        learners.refresh(bots)
        seeds = rng.integers(1, 2**32, GROUPS, dtype=np.uint32).repeat(GROUP)
        seeds = np.tile(seeds, SIZE)
        side = step % 2
        tape = [] if step < rounds else None
        data, valid = play(seeds, side, steps=96, tape=tape)
        for (loss, opt), rows, mask in zip(
            trainers, data.chunk(SIZE), valid.chunk(SIZE), strict=True
        ):
            optimize(loss, opt, rows[mask])
        if tape is not None:
            learners.refresh(bots)
            scale = replay_update(
                learners,
                initial,
                optimizer,
                seeds,
                side,
                torch.stack(tape, 1),
                data["frames"],
                valid,
                batches,
                scale,
            )
            learners.copy_to(bots)
        if step == 0 or (step + 1) % 10 == 0:
            print(f"Update {step + 1}/{rounds + finish}", flush=True)
    return roster(
        bots, seed, "pilot" if pilot else "experiment", rounds + finish, rounds, batches
    )


def finish_population(bots, seed):
    for i, bot in enumerate(bots):
        self_play(bot, seed + i, 20)
        print(f"Finished bot {i + 1}/{len(bots)}", flush=True)
    return roster(bots, seed, "selfplay", 20)


def roster(bots, seed, mode, updates, rounds=0, batches=0, steps=TOURNAMENT_STEPS):
    scores = tournament(bots, seed + rounds, steps)
    result = {f"round-1/{i}.pt": checkpoint(bot) for i, bot in enumerate(bots)}
    result["best.pt"] = result[f"round-1/{np.argmax(scores)}.pt"]
    metrics = {
        "round": 1,
        "seed": seed,
        "scores": scores,
        "updates": updates,
        "population": mode,
        "experiment": True,
        "replay_rounds": rounds,
        "batches": batches,
    }
    result["metrics.jsonl"] = (json.dumps(metrics) + "\n").encode()
    return result
