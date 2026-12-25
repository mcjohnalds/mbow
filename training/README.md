# Bow duel training

Sign in once with `uvx modal token new`. Run from the repository root and give each run a unique name.

## From scratch

```
uvx modal@1.7.1 run -m training.remote --name duel-new
```

This starts two GPU jobs in sequence. It works with an empty `mbow-training` volume. Each stage saves checkpoints and `metrics.jsonl` on Modal and downloads its output to `runs/` when it finishes.

1. ME-ES starts 16 random policies. It alternates novelty search and competition, keeping the strongest policy in each of 16 behavior groups. It saves the final opponents in `duel-new-opponents/elite-*.pt`.
2. GRPO starts a fresh transformer. Each update samples one frozen opponent uniformly from the generated archive and up to six recent self-play snapshots. The learner adds a snapshot every ten updates. Use `duel-new/best.pt` for playtesting. The last update also goes to `duel-new/policy.pt`.

## Reuse or regenerate opponents

```
uvx modal@1.7.1 run -m training.remote --name pool-new --evolution
uvx modal@1.7.1 run -m training.remote --name duel-another --archive pool-new
```

Run only the second command to reuse an existing archive in the volume. Regenerate opponents after incompatible model or game changes.

## Stopping and validation

Both stages stop after four consecutive checks without a new high score. Change this with `--patience`. The limits below are ceilings.

| Stage | Default limit | Batch size | Progress check |
| --- | --- | --- | --- |
| ME-ES | `--cycles 32` | `--pairs 32` positive and negative perturbation pairs | Best individual win rate each cycle |
| GRPO | `--updates 2000` | `--groups 96` groups of eight duels | Wins plus half credit for draws every 25 updates and at the limit |

Evolution freezes a copy of the first completed generation for comparison. GRPO measures performance against the frozen archive. Validation uses fixed seeds and plays 128 duels on each side per opponent. These scores track progress against familiar opponents. To test generalization, evaluate separately against other bots.

For a separate validation panel, pass `--validation run-a/best.pt,run-b/best.pt` with checkpoint paths relative to the volume. Both stages use the supplied panel. No checkpoint names are required by default.

## League training

The browser bot came from an eight-bot league with 80 evolved opponents and two rounds of exploiters. The basic training command above runs a single learner.

Use the local setup below and an evolved archive available in both `runs/` and the Modal volume.

```
uv pip install modal==1.7.1
.venv/bin/python -m training.league league-new pool-new
```

Eight diverse starters train in parallel by default. Each update samples the original archive, other learners, or recent self-play with equal probability. Every 100 updates they exchange snapshots. Each stops after four checks without improvement or `--updates 1200`, leaving its best snapshot in the pool.

For a cheaper run, add `--bots 4 --patience 2`. This trains four starters, stops each after two checks without improvement, and uses four exploiters in each of the two rounds.

A round robin and optional `--validation` opponents select the champion. Two rounds of main exploiters follow. Use `--history` to add opponents for the champion. Both flags take space-separated checkpoint paths relative to the volume. The final checkpoint is `runs/league-new-counter/round-2/main/best.pt` if both rounds find successful exploiters.

## Main exploiters

Start from a local-coordinate champion and diverse checkpoints on the Modal volume.

```
uvx modal@1.7.1 run -m training.exploit --name league-new --champion duel-new/best.pt --starts duel-new-opponents/elite-0.pt,duel-new-opponents/elite-1.pt
```

Each round trains one exploiter per start in parallel against the frozen champion alone. The champion then trains against all exploiters that scored above 50% in their round, past champions, and any additional checkpoints in `--history` (comma-separated). Each round resets the exploiters to their starting weights. Defaults are `--rounds 2 --updates 100` per learner. Playtest `runs/league-new/round-2/main/best.pt`.

## Local checks

```
~/.cargo/bin/cargo build --manifest-path sim/Cargo.toml --locked --release --lib
uv venv --python 3.12
uv pip install -r training/requirements.txt
.venv/bin/python -m unittest discover -s training/tests
.venv/bin/python -m training.evaluate runs/duel-new/best.pt runs/duel-new-opponents/elite-*.pt
```

Evaluation plays 512 duels per side against each supplied checkpoint. To update the browser bot, run `.venv/bin/python -m training.export runs/duel-new/best.pt` and rebuild the game.
