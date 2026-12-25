import argparse
import io
import json
import time
from pathlib import Path

import modal

from training import exploit
from training.remote import image, volume

app = modal.App("mbow-league")


@app.function(
    image=image,
    gpu=["A10G", "L4"],
    cpu=3,
    memory=8192,
    volumes={"/runs": volume},
    timeout=900,
    max_containers=8,
)
def learn(i, shared, names, validation, output, archive, updates, patience):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    import training.train as grpo
    from training.policy import load, load_archive

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root = Path("/runs")
    path = root / output / str(i)
    pool = load_archive(root / archive, "cuda")
    if not all(bot.local for bot in pool.values()):
        raise ValueError("Use a local-coordinate archive")
    refs = {name: pool[name] for name in names}
    refs.update({p: load(root / p).cuda() for p in validation})
    ids = [j for j in range(len(names)) if j != i]
    peers = [pool[names[j]] for j in ids]
    stopped = set()
    grpo.EVAL_INTERVAL = 100
    update = 0

    def sync():
        nonlocal update
        update = min(updates, update + grpo.EVAL_INTERVAL)
        done = (path / "policy.pt").exists()
        file = "best.pt" if done else f"policy-{update}.pt"
        shared.put((update, i), ((path / file).read_bytes(), done))
        if not done:
            deadline = time.monotonic() + 90
            for k, j in enumerate(ids):
                if j in stopped:
                    continue
                while (pair := shared.get((update, j))) is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError((update, i, j))
                    time.sleep(0.4)
                blob, finished = pair
                peers[k] = load(io.BytesIO(blob)).cuda()
                if finished:
                    stopped.add(j)
        volume.commit()

    with sdpa_kernel(SDPBackend.MATH):
        grpo.train(
            path,
            updates,
            96,
            512 + i,
            "cuda",
            refs,
            commit=sync,
            archive=list(pool.values()),
            initial=pool[names[i]],
            peers=peers,
            patience=patience,
        )
    return {file: (path / file).read_bytes() for file in ("best.pt", "metrics.jsonl")}


def select_starts(archive, count=8):
    import torch

    from training.evolution import SIZE, Matches, parameters_to_vector, select_elites
    from training.policy import load_archive

    pool = load_archive(archive, "cpu")
    if len(pool) < count:
        raise ValueError(f"Provide at least {count} evolved bots")
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            weights = torch.stack([parameters_to_vector(bot.parameters()) for bot in pool.values()])
            rivals = weights[::SIZE]
            run = Matches(next(iter(pool.values())), len(pool), len(rivals), 4)
            scores, paths = run(weights, rivals, 931248, trace=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    return [list(pool)[i] for i in select_elites(paths, scores, count)]


def rank(starts, validation):
    import numpy as np
    import torch

    from training.policy import load
    from training.train import make_rollout

    scores = [0.0] * len(starts)
    for i, start in enumerate(starts):
        metrics = (Path("runs") / start).with_name("metrics.jsonl")
        checks = [json.loads(s) for s in metrics.read_text().splitlines() if '"score"' in s]
        best = max(checks, key=lambda row: row["score"])
        for name in validation:
            r = best["eval"][name]
            scores[i] += (r["wins"] + r["draws"] / 2) / sum(r.values())
        for j in range(i):
            seed = 6021150 + i * 10000 + j * 1000
            torch.manual_seed(seed)
            play = make_rollout(load(Path("runs") / start), load(Path("runs") / starts[j]))
            for side in (0, 1):
                r = play(np.arange(seed, seed + 256), side, steps=400)
                scores[i] += (r["wins"] + r["draws"] / 2) / 512
                scores[j] += (r["losses"] + r["draws"] / 2) / 512
    return [score / (len(starts) - 1 + len(validation)) for score in scores]


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("archive")
    parser.add_argument("--validation", nargs="+", default=[])
    parser.add_argument("--history", nargs="+", default=[])
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--bots", type=int, choices=range(2, 9), default=8)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()
    for name in (args.name, args.archive):
        if not name or Path(name).name != name or name == "..":
            parser.error("Use simple run and archive names")
    for file in args.validation + args.history:
        if Path(file).is_absolute() or ".." in Path(file).parts:
            parser.error("Use paths relative to the volume")
    if min(args.updates, args.patience) < 1:
        parser.error("Use positive update and patience limits")
    existing = {item.path.strip("/") for item in volume.listdir("/")}
    counter = f"{args.name}-counter"
    for name in (args.name, counter):
        if (Path("runs") / name).exists() or name in existing:
            raise FileExistsError(name)
    torch.set_num_threads(4)
    names = select_starts(Path("runs") / args.archive, args.bots)
    target = Path("runs") / args.name
    target.mkdir()
    (target / "starts.json").write_text(json.dumps(names))
    with modal.enable_output(), modal.Dict.ephemeral() as shared, app.run():
        jobs = [
            (i, shared, names, args.validation, args.name, args.archive, args.updates, args.patience)
            for i in range(len(names))
        ]
        for i, files in enumerate(learn.starmap(jobs)):
            exploit.save(f"{args.name}/{i}", files)
    starts = [f"{args.name}/{i}/best.pt" for i in range(len(names))]
    scores = rank(starts, args.validation)
    champion = starts[scores.index(max(scores))]
    print("Champion", champion, scores, flush=True)
    (target / "ranking.json").write_text(json.dumps({"champ": champion, "scores": scores}))
    history = [p for p in starts if p != champion] + args.history
    with modal.enable_output(), exploit.app.run():
        exploit.main(counter, champion, ",".join(starts), ",".join(history), seed=1310)


if __name__ == "__main__":
    main()
