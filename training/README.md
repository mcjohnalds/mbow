# Bow duel training

## Train and play

Run from the repository root with Node.js 24, Rust, and [uv](https://docs.astral.sh/uv/getting-started/installation/). For first-time setup, run `npm ci`, `rustup target add wasm32-unknown-unknown`, and `uvx modal@1.7.1 token new --activate --verify`.

```
npm run train pilot-01
```

Use the default two-update pilot for debugging. It runs training and the tournament, saves checkpoints under `runs/pilot-01/`, and leaves the game roster unchanged. Choose a new run name each time.

For a low-cost experiment, run the first 200 updates of the same training process.

```
npm run train -- experiment-01 --experiment
```

This keeps the game roster unchanged. The 200-update baseline cost $0.064 on an A10G. If training reaches 200 seconds, the trainer finishes the current update, evaluates the bots, and saves the run. Startup and final evaluation also cost money, so the timer cannot guarantee a fixed bill. Check the actual update count in `metrics.jsonl` before comparing runs.

Compare champions against the same outside opponents using the command below. Reuse the baseline for later experiments. This tests early learning with four observations. Changes that depend on longer memory need a later training stage.

For a full run, request the larger budget explicitly.

```
npm run train -- duel-01 --updates 750
npm run dev
```

Modal trains 16 bots from scratch on a GPU. It needs no previous bots or recorded duels. Explicit `--updates` runs above two updates replace `web/public/bots.bin` unless you pass `--no-export`.

Terminator plays as one bot for the entire duel. The published game uses Bot 0. Open `/?bots` to choose any opponent with the number buttons or arrow keys.

## Preview or continue a run

```
npm run export-bot -- runs/pilot-01 --preview pilot
npm run train -- duel-02 --from-run runs/pilot-01 --updates 200 --seed 45
```

Open `/?bots=pilot` on the development server to try the preview. Previews stay in `web/rosters/` and never ship in the production build. To make a finished run the default, use `npm run export-bot runs/duel-02` and rebuild the game.

The continuation command restores the GRPO checkpoints, optimizer states, validation opponents, and stopping progress. The update cap includes all previous updates, including any that training discarded. Checkpoints from the earlier fixed schedule lack this information.

If you lose the connection, use the printed training call ID with `npm run train -- duel-01 --recover fc-...` to download the result without paying for another run.

## How it works

Each bot uses a single transformer layer of width 128. Training duels last up to 120 seconds. Bots make a decision every 0.15 seconds and gradually gain access to more observations.

Memory grows from 4 to 8 to 16 to 34 observations, covering 0.45 to 4.95 seconds. At update 100, training freezes a copy of all 16 bots as validation opponents. At each later memory increase, the best roster from the previous stage becomes the new validation group.

Every 25 updates, the current roster plays 2,048 duels against that fixed group using the same seeds and both sides. Only wins count. Training saves every new high, but only a gain of at least two percentage points since the last qualifying check restarts the 100-update wait. Smaller gains can add up across checks.

After at least 150 updates at a memory length, training can advance when the wait expires. It restores the best weights and optimizer states before advancing. At 34 observations it stops instead.

`--updates` caps the total work. New runs with at least 650 updates reserve 150 updates for each later memory length. If a stage uses its share, training advances from its best checkpoint even if the win rate still improves. Shorter runs can end before reaching 34 observations. The run records each check, total updates, and retained updates in `metrics.jsonl`.

Each update picks two random opponents from a copy of the population that refreshes every ten updates. Each learner plays 64 duels against each opponent. Groups of eight share the starting seed and opponent sampling noise.

Each bot earns one point for a win, zero for a draw, or minus one for a loss, plus its remaining health fraction minus its opponent's. GRPO normalizes this reward within each group of eight and trains each bot for two passes over its own games.

A round robin ranks all 16 bots. Each pair plays 16 times per side with a 12-second limit. Wins earn one point and draws earn half. The tournament winner becomes `best.pt`. Training keeps all 16 checkpoints under `round-1/` and saves optimizer states in `optimizers.pt`.

## Local checks

```
npm run test:training
npm run build
```

Compare both champions against the same separate roster. Use the overall win rate to judge performance across opponents. A single matchup can favor one strategy even when another strategy beats it consistently.

```
for run in duel-01 duel-02; do
  uv run --python 3.12 --with-requirements training/requirements.txt python -m training.evaluate "runs/$run/best.pt" runs/duel-03/round-1/*.pt --per-side 32
done
```
