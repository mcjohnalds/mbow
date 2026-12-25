from pathlib import Path

import modal

app = modal.App("mbow")
volume = modal.Volume.from_name("mbow-training", create_if_missing=True)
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


@app.function(
    image=image, gpu=["L4", "A10G"], cpu=3, memory=8192, volumes={"/runs": volume}, timeout=5400
)
def train(
    name: str, updates: int, groups: int, seed: int, archive: str, patience: int, validation: str
):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from training.policy import load, load_archive

    torch.set_float32_matmul_precision("high")
    root = Path("/runs")
    references = {file: load(root / file).cuda() for file in validation.split(",") if file}
    options = {}
    if archive:
        from training.train import train as run

        opponents = load_archive(root / archive, "cuda")
        options["archive"] = opponents.values()
        references = references or opponents
    else:
        from training.evolution import train as run

    with sdpa_kernel(SDPBackend.MATH):
        run(
            root / name,
            updates,
            groups,
            seed,
            "cuda",
            references,
            commit=volume.commit,
            patience=patience,
            **options,
        )


def launch(name, updates, groups, seed, archive, patience, validation):
    job = train if archive else train.with_options(cpu=8, timeout=10800)
    job.remote(name, updates, groups, seed, archive, patience, validation)
    path = Path("runs") / name
    path.mkdir(parents=True)
    for file in volume.listdir(name):
        with (path / Path(file.path).name).open("wb") as f:
            for chunk in volume.read_file(file.path):
                f.write(chunk)


@app.local_entrypoint()
def main(
    name: str = "duel",
    updates: int | None = None,
    groups: int | None = None,
    seed: int = 44,
    archive: str = "",
    evolution: bool = False,
    cycles: int = 32,
    pairs: int = 32,
    patience: int = 4,
    validation: str = "",
):
    if not name or any(Path(s).name != s or s == ".." for s in (name, archive)):
        raise ValueError("Use simple run and archive names")
    if any(Path(f).is_absolute() or ".." in Path(f).parts for f in validation.split(",")):
        raise ValueError("Use paths relative to the training volume")
    if archive and evolution:
        raise ValueError("Choose either opponent generation or an existing archive")
    if updates is None:
        updates = cycles if evolution else 2000
    if groups is None:
        groups = pairs if evolution else 96
    if min(updates, groups, cycles, pairs, patience) < 1:
        raise ValueError("Training limits and batch sizes must be positive")
    for run in [name] if archive or evolution else [name, f"{name}-opponents"]:
        if (Path("runs") / run).exists():
            raise FileExistsError(run)
    if not archive and not evolution:
        archive = f"{name}-opponents"
        launch(archive, cycles, pairs, seed, "", patience, validation)
    launch(name, updates, groups, seed, archive, patience, validation)
