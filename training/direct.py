import argparse
import copy
import io
from pathlib import Path

import modal
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .arena import alternatives
from .policy import HEADS, load
from .refine import replay
from .remote import EXPERIMENT_SECONDS, app, image, write
from .selfplay import self_play
from .train import SIZE, Population

STEPS = 72


@torch.no_grad()
def dataset(policy, base, rivals, seed, count, targets):
    seeds, tape, side, obs = replay(policy, rivals, seed, count, STEPS)
    live = (obs[:, :, 6] > 0) & (obs[:, :, 17] > 0)
    live[:, STEPS - max(t[1] for t in targets) + 1 :] = False
    scores = torch.zeros(count, STEPS, *policy.bias.shape)
    for hold, horizon, *heads in targets:
        branches = alternatives(seeds, tape, side, horizon, hold)
        scores[:, :, heads] = branches[:, :, heads]
    scores = scores.to(obs.device)[live]
    n = policy.history
    prefix = obs[:, :1].expand(-1, n - 1, -1)
    frames = torch.cat((prefix, obs), 1).unfold(1, n, 1).transpose(2, 3)[live]
    prior = torch.cat([base(x) for x in frames.split(1024)]).softmax(-1)
    best = (scores + policy.bias).amax(-1, keepdim=True)
    cost = ((best - scores) / 0.35).clamp(0, 1).masked_fill(policy.bias != 0, 0)
    return frames, prior, cost


def objective(logits, prior, cost):
    imitation = -(prior * logits.log_softmax(-1)).sum(-1)
    softened = logits / 2
    penalty = softened.logsumexp(-1) - (softened - 10 * cost).logsumexp(-1)
    return (imitation + 16 * penalty).mean()


def fit(policy, data, updates, lr):
    frames, prior, cost = data
    scale = frames[:, -1].std(0).clamp(0.01, 1)
    with torch.no_grad():
        policy.embed.weight.mul_(scale)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, fused=frames.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, updates, eta_min=lr / 10
    )
    for _ in range(updates):
        idx = torch.randint(len(frames), (512,), device=frames.device)
        loss = objective(policy(frames[idx] / scale), prior[idx], cost[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        policy.embed.weight.div_(scale)
    return loss.item()


def checkpoint(policy):
    buf = io.BytesIO()
    torch.save(
        {
            "local": policy.local,
            "history": policy.history,
            "policy": policy.state_dict(),
        },
        buf,
    )
    return buf.getvalue()


@app.function(
    image=image, gpu=["A10G", "L4"], cpu=3, memory=8192, timeout=EXPERIMENT_SECONDS
)
def train_direct(blobs, targets, rounds, seed, population=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    base, *bots = [load(io.BytesIO(blob)).cuda() for blob in blobs]
    if any(
        b.refinements or not b.local or b.history != base.history for b in [base, *bots]
    ):
        raise ValueError(
            "Expected standalone policies with shared local observation history"
        )
    with sdpa_kernel(SDPBackend.MATH):
        if population:
            from .interleave import finish_population, train_population

            if population == "selfplay":
                return finish_population(bots, seed)
            return train_population(bots, seed, population == "pilot")
        policy = copy.deepcopy(base)
        rivals = Population(bots)
        checkpoints = {}
        for r in range(rounds or 1):
            batches = [
                dataset(
                    policy,
                    base,
                    rivals if r == 0 or i < 2 else policy,
                    seed + r * 10 + i,
                    640 if rounds else 32,
                    targets,
                )
                for i in range(4 if rounds else 1)
            ]
            data = tuple(map(torch.cat, zip(*batches)))
            del batches
            loss = fit(policy, data, 900 if rounds else 2, 0.0005 if r else 0.0008)
            print(
                f"Round {r + 1}, {len(data[0])} decisions, loss {loss:.4f}", flush=True
            )
            del data
            checkpoints[f"round-{r + 1}.pt"] = checkpoint(policy)
        if rounds:
            self_play(policy, seed, 20)
            checkpoints["final.pt"] = checkpoint(policy)
            print("Finished self-play", flush=True)
    return checkpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument(
        "--target",
        type=int,
        nargs="+",
        action="append",
        help="hold horizon head [head ...]",
    )
    parser.add_argument(
        "--rounds", type=int, choices=range(1, 11), help="Omit for a two-update pilot"
    )
    parser.add_argument("--population", choices=["pilot", "experiment", "selfplay"])
    parser.add_argument("--recover")
    args = parser.parse_args()
    out = Path("runs") / args.name
    if not args.name or Path(args.name).name != args.name or out.exists():
        parser.error("Choose a new run name")
    if args.recover:
        result = modal.FunctionCall.from_id(args.recover).get()
    else:
        if not args.from_run:
            parser.error("Specify --from-run")
        if args.population and (args.target or args.rounds):
            parser.error("--population uses its own replay schedule")
        targets = args.target or [[1, 5, *range(len(HEADS))]]
        seen = set()
        for target in targets:
            if len(target) < 3 or not 1 <= target[0] <= target[1] <= STEPS:
                parser.error("Invalid target")
            for head in target[2:]:
                if head not in range(len(HEADS)) or head in seen:
                    parser.error("Invalid or repeated action head")
                seen.add(head)
        files = [args.from_run / "best.pt"] + [
            args.from_run / "round-1" / f"{i}.pt" for i in range(SIZE)
        ]
        blobs = [file.read_bytes() for file in files]
        with modal.enable_output(), app.run(detach=True):
            call = train_direct.spawn(
                blobs, targets, args.rounds, args.seed, args.population
            )
            print("Training call", call.object_id, flush=True)
            result = call.get()
    write(out, result)


if __name__ == "__main__":
    main()
