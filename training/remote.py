from pathlib import Path

import modal

app = modal.App("mbow")
volume = modal.Volume.from_name("mbow-training", create_if_missing=True)
image = (
    modal.Image.from_registry("rust:1.90-slim-bookworm", add_python="3.12")
    .uv_pip_install(requirements=["training/requirements.txt"])
    .add_local_file("Cargo.toml", "/game/Cargo.toml", copy=True)
    .add_local_file("Cargo.lock", "/game/Cargo.lock", copy=True)
    .add_local_dir("src", "/game/src", copy=True)
    .workdir("/game")
    .run_commands("cargo build --locked --release --lib")
    .add_local_python_source("training")
)


@app.function(
    image=image, gpu=["L4", "A10G"], cpu=3, memory=8192, volumes={"/runs": volume}, timeout=1800
)
def train(name: str, updates: int, groups: int, seed: int, evolution: bool, archive: str):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from training.policy import load

    if evolution:
        from training.evolution import train as run
    else:
        from training.train import train as run

    torch.set_float32_matmul_precision("high")
    runs = Path("/runs")
    validation = {
        opponent: load(runs / opponent / "policy-300.pt").cuda()
        for opponent in ("duel-1", "local-43", "local-44")
    }
    options = {}
    if archive:
        files = sorted((runs / archive).glob("elite-*.pt"))
        if not files:
            raise ValueError(f"No archived policies in {archive}")
        options["archive"] = [load(file).cuda() for file in files]
    with sdpa_kernel(SDPBackend.MATH):
        run(runs / name, updates, groups, seed, "cuda", validation, volume.commit, **options)


@app.local_entrypoint()
def main(
    name: str = "duel",
    updates: int = 400,
    groups: int = 96,
    seed: int = 42,
    evolution: bool = False,
    archive: str = "",
):
    if not name or Path(name).name != name or name == ".." or min(updates, groups) < 1:
        raise ValueError("Use a run name and positive update and group counts")
    if archive and (evolution or Path(archive).name != archive or archive == ".."):
        raise ValueError("Specify a previous evolution run for GRPO")
    path = Path("runs") / name
    if path.exists():
        raise FileExistsError(path)
    job = train.with_options(cpu=8, timeout=5400) if evolution else train
    job.remote(name, updates, groups, seed, evolution, archive)
    path.mkdir(parents=True)
    for file in volume.listdir(name):
        with (path / Path(file.path).name).open("wb") as f:
            for chunk in volume.read_file(file.path):
                f.write(chunk)
