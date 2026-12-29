import argparse
import json
from pathlib import Path

import modal
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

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


def write(folder, blobs):
    folder.mkdir(parents=True)
    for name, data in blobs.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid checkpoint path")
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)


@app.function(image=image, gpu=["A10G", "L4"], cpu=3, memory=8192, timeout=7200)
def learn(seed, pilot, use_critic):
    from .league import train_league

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)
    with sdpa_kernel(SDPBackend.MATH):
        return train_league(seed, pilot, use_critic=use_critic)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="npm run train --",
        description="Train a 16-bot league on a Modal GPU. By default run 200 rounds with "
        "counterfactual replay in rounds 81 through 120. Save the roster and "
        "tournament winner under runs/ without changing the game.",
    )
    parser.add_argument("name", help="New run name under runs/")
    parser.add_argument("--recover", help="Download a training call after a disconnect")
    parser.add_argument(
        "--seed",
        type=int,
        default=72,
        help="Training seed (default %(default)s)",
    )
    parser.add_argument(
        "--critic",
        choices=["variable"],
        help="Learn from game outcomes and score replay with variable delays",
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--pilot",
        action="store_true",
        help="Run two small rounds to check the pipeline",
    )
    budget.add_argument(
        "--experiment",
        dest="pilot",
        action="store_false",
        help="Use the standard 200-round budget (default)",
    )
    args = parser.parse_args(argv)
    out = Path("runs") / args.name
    if (
        not args.name
        or Path(args.name).name != args.name
        or args.name == ".."
        or out.exists()
    ):
        parser.error("Choose a new run name")
    if args.recover:
        result = modal.FunctionCall.from_id(args.recover).get()
    else:
        with modal.enable_output(), app.run(detach=True):
            call = learn.spawn(args.seed, args.pilot, args.critic is not None)
            print(f"Training call {call.object_id}", flush=True)
            result = call.get()
    row = json.loads(result["metrics.jsonl"])
    winner = max(range(len(row["scores"])), key=row["scores"].__getitem__)
    result["best.pt"] = result[f"round-1/{winner}.pt"]
    write(out, result)
    print(f"Saved {out}/best.pt (bot {winner}) and the roster in {out}/round-1/")
    print(f"Preview with npm run export-bot -- {out} --preview candidate")


if __name__ == "__main__":
    main()
