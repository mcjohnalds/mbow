import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .arena import Arena, alternatives
from .policy import HEADS, Regret, load
from .train import SIZE, Population, sample


@torch.no_grad()
def replay(policy, rivals, seed, count, steps):
    device = policy.bias.device
    torch.manual_seed(seed)
    seeds = np.random.default_rng(seed).integers(1, 2**32, count, dtype=np.uint32)
    side = seed % 2
    temperature = 1 + torch.rand(count, 1, 1, device=device).square() * 1.5
    bias = (
        torch.randn(count, *policy.bias.shape, device=device)
        * torch.rand(count, len(HEADS), 1, device=device)
        * 4
    )
    frames, actions = [], []
    with Arena(seeds) as arena, sdpa_kernel(SDPBackend.MATH):
        hist = arena.step().to(device)[:, :, None].expand(-1, -1, policy.history, -1)
        for _ in range(steps):
            frames.append(hist[side, :, -1])
            logits = policy(hist[side])
            other = sample(rivals(hist[1 - side]) / temperature + bias)
            own = sample(logits)
            pair = torch.stack([other, own] if side else [own, other]).byte()
            actions.append(pair)
            hist = torch.cat(
                (hist[:, :, 1:], arena.step(pair).to(device)[:, :, None]), 2
            )
    tape = torch.stack(actions).permute(2, 0, 1, 3)
    return seeds, tape.cpu(), side, torch.stack(frames, 1)


def collect(policy, rivals, seed, horizon, hold, count=512, steps=44):
    seeds, tape, side, obs = replay(policy, rivals, seed, count, steps)
    scores = alternatives(seeds, tape, side, horizon, hold)
    live = (obs[:, :, 6] > 0) & (obs[:, :, 17] > 0)
    live[:, steps - horizon + 1 :] = False
    return obs[live], scores[live]


def fit(frames, scores, strength, updates=200):
    net = Regret(strength)
    target = ((scores.amax(-1, keepdim=True) - scores) / 0.35).clamp(0, 1)
    weight = 1 + 8 * target.amax(-1, keepdim=True)
    scale = frames.std(0).clamp(0.01, 1)
    inputs = frames / scale
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(updates):
        idx = torch.randint(len(inputs), (2048,))
        pred = net(inputs[idx])[:, : scores.size(1)]
        loss = F.binary_cross_entropy_with_logits(pred, target[idx], weight=weight[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        net[0].weight.div_(scale)
    return net.eval()


def refine(run, stages, seed):
    policy = load(run / "best.pt")
    bots = [load(run / "round-1" / f"{i}.pt") for i in range(SIZE)]
    if not all(bot.local and bot.history == policy.history for bot in bots):
        raise ValueError(
            "Expected a roster using local observations and shared history length"
        )
    rivals = Population(bots)
    for hold, horizon, strength, *heads in stages:
        batches = [collect(policy, rivals, seed + i, horizon, hold) for i in range(6)]
        frames, scores = map(torch.cat, zip(*batches))
        print(f"Training heads {heads} on {len(frames)} decisions", flush=True)
        for head in heads:
            torch.manual_seed(seed)
            policy.refinements[str(head)] = fit(
                frames, scores[:, head, : HEADS[head]], strength
            )
        seed += len(batches)
    return {
        "local": policy.local,
        "history": policy.history,
        "refinements": {key: net.strength for key, net in policy.refinements.items()},
        "policy": policy.state_dict(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage",
        nargs="+",
        type=int,
        action="append",
        required=True,
        help="hold horizon strength head [head ...]",
    )
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    for stage in args.stage:
        if (
            len(stage) < 4
            or not 1 <= stage[0] <= stage[1] <= 44
            or stage[2] <= 0
            or any(h not in range(len(HEADS)) for h in stage[3:])
        ):
            parser.error("Invalid stage")
    if args.output.exists():
        parser.error("Choose a new checkpoint path")
    torch.set_num_threads(5)
    torch.save(refine(args.run, args.stage, args.seed), args.output)


if __name__ == "__main__":
    main()
