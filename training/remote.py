import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import modal
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .export import export
from .policy import HISTORY
from .train import SIZE, train

PILOT_UPDATES = 2
EXPERIMENT_UPDATES = 200
EXPERIMENT_SECONDS = 200

app = modal.App("mbow")
image = (
    modal.Image.from_registry("rust:1.90-slim-bookworm", add_python="3.12")
    .uv_pip_install(requirements=["training/requirements.txt"])
    .add_local_file("sim/Cargo.toml", "/game/sim/Cargo.toml", copy=True)
    .add_local_file("sim/Cargo.lock", "/game/sim/Cargo.lock", copy=True)
    .add_local_dir("sim/src", "/game/sim/src", copy=True)
    .workdir("/game")
    .run_commands("cargo build --manifest-path sim/Cargo.toml --locked --release --lib")
    .add_local_python_source("training")
)


def files(folder):
    names = ["metrics.jsonl", "optimizers.pt", "panel.pt"]
    names.extend(f"round-1/{i}.pt" for i in range(SIZE))
    return {name: (folder / name).read_bytes() for name in names}


def write(folder, blobs):
    folder.mkdir(parents=True)
    for name, data in blobs.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid checkpoint path")
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)


@app.function(image=image, gpu=["A10G", "L4"], cpu=3, memory=8192, timeout=7200)
def learn(updates, seed, previous, experiment=False):
    deadline = monotonic() + EXPERIMENT_SECONDS if experiment else None
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    with TemporaryDirectory() as temp, sdpa_kernel(SDPBackend.MATH):
        source = None
        if previous:
            source = Path(temp) / "previous"
            write(source, previous)
        out = Path(temp) / "run"
        train(out, updates, seed, source, "cuda", deadline=deadline)
        return files(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train 16 bots on Modal.")
    parser.add_argument("name", help="New run name under runs/")
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--recover", help="Download a training call after a disconnect")
    parser.add_argument(
        "--no-export", action="store_true", help="Keep the current game roster"
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--experiment",
        action="store_true",
        help=f"Screen a change for up to {EXPERIMENT_UPDATES} updates "
        f"or {EXPERIMENT_SECONDS}s without exporting",
    )
    budget.add_argument(
        "--updates",
        type=int,
        default=PILOT_UPDATES,
        help="Maximum total updates per bot (default %(default)s for a pilot)",
    )
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args(argv)
    if args.experiment:
        args.updates = EXPERIMENT_UPDATES
    out = Path("runs") / args.name
    if (
        not args.name
        or Path(args.name).name != args.name
        or args.name == ".."
        or out.exists()
    ):
        parser.error("Choose a new run name")
    if args.updates < 1:
        parser.error("Use a positive update count")
    if args.recover:
        result = modal.FunctionCall.from_id(args.recover).get()
    else:
        previous = None
        if args.from_run:
            row = json.loads(
                (args.from_run / "metrics.jsonl").read_text().splitlines()[-1]
            )
            if row["updates"] >= args.updates:
                parser.error("Continue with a higher update count")
            if "stages" not in row:
                parser.error(
                    "Start a new run. This checkpoint predates adaptive memory."
                )
            if row["stages"][-1]["plateau"] and row["history"] == HISTORY:
                parser.error("Training already stopped at maximum memory")
            previous = files(args.from_run)
        with modal.enable_output(), app.run(detach=True):
            call = learn.spawn(args.updates, args.seed, previous, args.experiment)
            print(f"Training call {call.object_id}", flush=True)
            result = call.get()
    row = json.loads(result["metrics.jsonl"])
    row["from_run"] = str(args.from_run) if args.from_run else None
    result["metrics.jsonl"] = (json.dumps(row) + "\n").encode()
    write(out, result)
    winner = max(range(len(row["scores"])), key=row["scores"].__getitem__)
    (out / "best.pt").write_bytes(result[f"round-1/{winner}.pt"])
    if (
        not args.no_export
        and not row.get("experiment")
        and row["updates"] > PILOT_UPDATES
    ):
        export(out)


if __name__ == "__main__":
    main()
