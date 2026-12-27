# Bow duel training

## Train and play

Run from the repository root with Node.js 24, Rust, and [uv](https://docs.astral.sh/uv/getting-started/installation/). For first-time setup, run `npm ci`, `rustup target add wasm32-unknown-unknown`, and `uvx modal@1.7.1 token new --activate --verify`.

```
npm run train pilot-01
```

Use the default two-update pilot for debugging. It runs training and the tournament, saves checkpoints under `runs/pilot-01/`, and leaves the game roster unchanged. Choose a new run name each time.

Once the pilot works, request a larger run explicitly.

```
npm run train -- duel-01 --updates 600
npm run dev
```

Modal trains 16 bots from scratch on a GPU. It needs no previous bots or recorded duels. Runs above two updates replace `web/public/bots.bin` unless you pass `--no-export`.

Terminator plays as one bot for the entire duel. The published game uses Bot 6. Open `/?bots` to choose any opponent with the number buttons or arrow keys.

## Preview or continue a run

```
npm run export-bot -- runs/pilot-01 --preview pilot
npm run train -- duel-02 --from-run runs/pilot-01 --updates 200 --seed 45
```

Open `/?bots=pilot` on the development server to try the preview. Previews stay in `web/rosters/` and never ship in the production build. To make a finished run the default, use `npm run export-bot runs/duel-02` and rebuild the game.

The continuation command restores the bots and their optimizer states. It runs 198 more updates with a new opponent snapshot and seed. The update count includes previous training.

If you lose the connection, use the printed training call ID with `npm run train -- duel-01 --recover fc-...` to download the result without paying for another run.

## How it works

Each bot uses a single transformer layer of width 128. Training duels last up to 120 seconds. Bots make a decision every 0.15 seconds and gradually gain access to more observations.

| Updates | Observations | History |
| --- | ---: | ---: |
| 1 to 200 | 4 | 0.45 s |
| 201 to 325 | 8 | 1.05 s |
| 326 to 475 | 16 | 2.25 s |
| 476 onward | 34 | 4.95 s |

The original run tested Bot 6 against six fixed opponents to select checkpoints before increasing memory. It kept 600 of 750 updates. New runs follow the table directly and skip checkpoint selection.

Each update picks two random opponents from a copy of the population that refreshes every ten updates. Each learner plays 64 duels against each opponent. Groups of eight share the starting seed and opponent sampling noise.

Each bot earns one point for a win, zero for a draw, or minus one for a loss, plus its remaining health fraction minus its opponent's. GRPO normalizes this reward within each group of eight and trains each bot for two passes over its own games.

A final round robin ranks all 16 bots. Each pair plays 16 times per side with a 12-second limit. Wins earn one point and draws earn half. The run saves the winner as `best.pt`, all policies under `round-1/`, and the optimizer states in `optimizers.pt`.

## Local checks

```
npm run test:training
npm run build
```

To compare two saved policies after building the native simulator with the training tests, run the following command.

```
uv run --python 3.12 --with-requirements training/requirements.txt python -m training.evaluate runs/duel-01/best.pt runs/duel-02/best.pt
```
