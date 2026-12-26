import argparse
import copy
import io
import json
import time
from pathlib import Path

import modal
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import parameters_to_vector

from .evolution import SIZE, Matches
from .export import export
from .policy import Policy
from .remote import image
from .train import (
    EVAL_INTERVAL,
    GROUP,
    PATIENCE,
    STEPS,
    advantages,
    grpo,
    make_rollout,
    optimize,
    validate,
)

app = modal.App("mbow-rotation")
DIVERSITY_WEIGHT = 1.0
LAYERS = 3
NORMALIZE = True


def rotate(queue, champion):
    chosen = [i for i in queue if i != champion][:4]
    queue[:] = [i for i in queue if i not in chosen] + chosen
    return chosen


class Opponents:
    local = True

    def __init__(self, bot):
        self.pair = [copy.deepcopy(bot) for _ in range(2)]

    def __call__(self, frames):
        return torch.cat([bot(x) for bot, x in zip(self.pair, frames.chunk(2))])


class TrajectoryEncoder(nn.Module):
    def __init__(self, layers=LAYERS, normalize=NORMALIZE):
        super().__init__()
        self.normalize = nn.BatchNorm1d(18, affine=False) if normalize else None
        self.input = nn.Linear(18, 64)
        self.position = nn.Parameter(torch.randn(STEPS, 64) * 0.05)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True)
            for _ in range(layers)
        )
        self.output = nn.Linear(64, 64)

    def forward(self, data):
        valid = data["valid"]
        states = data["trajectory"]
        if self.normalize is not None:
            states = states.clone()
            states[valid] = self.normalize(states[valid])
        x = self.input(states) + self.position[: valid.shape[1]]
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=~valid)
        pooled = (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        return F.normalize(self.output(pooled))


def contrastive(embeddings):
    n, games, width = embeddings.shape
    halves = embeddings.view(n, 2, games // 2, width).transpose(0, 1)
    centers = F.normalize(halves.mean(2))
    logits = halves.flatten(1, 2) @ centers.flip(0).transpose(1, 2) / 0.07
    labels = torch.arange(n, device=logits.device).repeat_interleave(games // 2)
    logp = logits.log_softmax(-1).gather(-1, labels[None, :, None].expand(2, -1, 1))
    accuracy = (logits.argmax(-1) == labels).float().mean()
    return logp.view(2, n, -1).transpose(0, 1).reshape(n, games), accuracy


def train_encoder(encoder, optimizer, batches):
    data = torch.cat([batch.select("trajectory", "valid") for batch, _ in batches])
    n, games = len(batches), len(batches[0][0])
    reward, accuracy = contrastive(encoder(data).view(n, games, -1))
    loss = -reward.mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return reward.detach(), accuracy


def training_data(batch, bonus, weight):
    data, reward = batch
    data = data.exclude("trajectory")
    advantage = advantages(reward + weight * bonus, GROUP)
    data["advantage"] = advantage[:, None, None, None].expand(-1, data.shape[1], 1, 1)
    return data[data["valid"]]


@torch.no_grad()
def measure(matches, bots, seed):
    weights = torch.stack([parameters_to_vector(bot.parameters()) for bot in bots])
    points, _ = matches(weights, weights, seed, pairwise=True)
    points = (points + 1 - points.T) / 2
    scores = points.fill_diagonal_(0).sum(1) / (len(bots) - 1)
    return scores.tolist()


def checkpoint(policy, update):
    file = io.BytesIO()
    torch.save({"local": True, "policy": policy.state_dict(), "update": update}, file)
    return file.getvalue()


def read_population(path):
    row = json.loads((path / "metrics.jsonl").read_text().splitlines()[-1])
    if "layers" not in row:
        raise ValueError("This run predates the game-state encoder. Start a fresh run.")
    folder = path / f"round-{row['round']}"
    return (
        row,
        [(folder / f"{i}.pt").read_bytes() for i in range(SIZE)],
        (folder / "encoder.pt").read_bytes(),
    )


def run(
    updates,
    groups,
    seed,
    patience,
    device,
    weight=DIVERSITY_WEIGHT,
    initial=None,
    layers=LAYERS,
    normalize=NORMALIZE,
):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bots = [Policy().to(device).eval() for _ in range(SIZE)]
    opponent = Opponents(bots[0])
    with torch.random.fork_rng(devices=[]):
        encoder = TrajectoryEncoder(layers, normalize).to(device)
    encoder_optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.003)
    trainers = [(make_rollout(bot, opponent, GROUP), *grpo(bot)) for bot in bots]
    peers = [[j for j in range(SIZE) if j != i] for i in range(SIZE)]
    matches = Matches(bots[0], SIZE, SIZE, 16)
    champion = 0
    queue = list(range(SIZE))
    turn = update = stale = 0
    if initial is not None:
        row, population, saved_encoder = initial
        for model, blob in zip(
            [*bots, encoder], [*population, saved_encoder], strict=True
        ):
            state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
            model.load_state_dict(state["policy"])
        turn, update, stale = row["round"], row["update"], row["stale"]
        champion, queue = row["winner"], list(row["queue"])
    while update < updates and stale < patience:
        turn += 1
        frozen = copy.deepcopy(bots)
        target = {"champion": frozen[champion]}
        exploiters = rotate(queue, champion)
        active = set(exploiters)
        scores = {i: [] for i in exploiters}
        while active and update < updates:
            update += 1
            side = update % 2
            batches = []
            seeds = rng.integers(1, 2**32, groups, dtype=np.uint32).repeat(GROUP)
            for i, (play, _, _) in enumerate(trainers):
                rivals = (
                    [champion] * 2
                    if i in active
                    else rng.choice(peers[i], 2, replace=False)
                )
                for model, rival in zip(opponent.pair, rivals):
                    model.load_state_dict(frozen[rival].state_dict())
                batches.append(play(seeds, side, sequences=True))
            bonus, accuracy = train_encoder(encoder, encoder_optimizer, batches)
            for i, (_, objective, optimizer) in enumerate(trainers):
                optimize(
                    objective, optimizer, training_data(batches[i], bonus[i], weight)
                )
            if update == 1 or update % 10 == 0 or update == updates:
                print(
                    update,
                    round(time.monotonic() - start, 1),
                    "accuracy",
                    round(accuracy.item(), 3),
                    "mean penalty",
                    round(-bonus.mean().item(), 3),
                    flush=True,
                )
            del batches
            if update % EVAL_INTERVAL and update < updates:
                continue
            for i in sorted(active):
                _, result = validate(bots[i], target)
                history = scores[i]
                history.append(result)
                if (
                    result > 0.5
                    or len(history) - 1 - history.index(max(history)) >= patience
                ):
                    active.remove(i)

        standings = measure(matches, bots, seed + turn)
        winner = int(np.argmax(standings))
        _, progress = validate(bots[winner], target)
        stale = 0 if progress > 0.5 else stale + 1
        row = {
            "round": turn,
            "update": update,
            "champion": champion,
            "queue": queue.copy(),
            "exploiters": scores,
            "unfinished": sorted(active),
            "accuracy": accuracy.item(),
            "weight": weight,
            "layers": layers,
            "normalized": normalize,
            "seconds": round(time.monotonic() - start, 2),
            "scores": standings,
            "winner": winner,
            "vs_previous": progress,
            "stale": stale,
        }
        yield (
            row,
            [checkpoint(bot, update) for bot in bots],
            checkpoint(encoder, update),
        )
        champion = winner


@app.function(image=image, gpu=["A10G", "L4"], cpu=3, memory=8192, timeout=1800)
def learn(updates, groups, seed, patience, weight, initial, layers, normalize):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    with sdpa_kernel(SDPBackend.MATH):
        return list(
            run(
                updates,
                groups,
                seed,
                patience,
                "cuda",
                weight,
                initial,
                layers,
                normalize,
            )
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train 16 bots on Modal and export the final roster and top three for the next build."
    )
    parser.add_argument("name", help="New run name under runs/")
    parser.add_argument(
        "--no-export", action="store_true", help="Keep the current game roster"
    )
    parser.add_argument("--from-run", type=Path)
    parser.add_argument(
        "--updates",
        type=int,
        default=50,
        help="Total update cap per bot, including earlier rounds (default 50)",
    )
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction)
    parser.add_argument("--weight", type=float, default=DIVERSITY_WEIGHT)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    args = parser.parse_args(argv)
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        parser.error("Use a simple run name")
    if min(args.updates, args.groups, args.patience) < 1:
        parser.error("Use positive training limits")
    if args.groups % 2:
        parser.error("Use an even number of groups for the two opponents")
    return args


def main(argv=None):
    args = parse_args(argv)
    path = Path("runs") / args.name
    initial = read_population(args.from_run) if args.from_run else None
    if initial and (args.layers is not None or args.normalize is not None):
        raise ValueError("A resumed run inherits the saved encoder settings")
    layers = initial[0]["layers"] if initial else args.layers
    normalize = initial[0].get("normalized", False) if initial else args.normalize
    if layers is not None and layers < 1:
        raise ValueError("Use at least one encoder layer")
    if initial and (
        args.updates <= initial[0]["update"] or args.patience <= initial[0]["stale"]
    ):
        raise ValueError(
            "The previous run already reached the update or patience limit"
        )
    path.mkdir(parents=True)
    with modal.enable_output(), app.run():
        results = learn.remote(
            args.updates,
            args.groups,
            args.seed,
            args.patience,
            args.weight,
            initial,
            layers if layers is not None else LAYERS,
            normalize if normalize is not None else NORMALIZE,
        )
    for row, population, encoder in results:
        folder = path / f"round-{row['round']}"
        folder.mkdir()
        (folder / "encoder.pt").write_bytes(encoder)
        for i, blob in enumerate(population):
            (folder / f"{i}.pt").write_bytes(blob)
        (path / "best.pt").write_bytes(population[row["winner"]])
        print(json.dumps(row), flush=True)
        with (path / "metrics.jsonl").open("a") as file:
            print(json.dumps(row), file=file)
    if not args.no_export:
        export(path)


if __name__ == "__main__":
    main()
