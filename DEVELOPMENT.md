# Development

Run commands from the repository root with Node.js 24.

## Run locally

Install [Rust](https://rustup.rs/) and start the game.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

Run `npm test` for the Rust simulation and browser gameplay tests. The browser tests require Google Chrome. Run `npm run build` to compile WebAssembly, check TypeScript, and build the site in `web/dist/`.

## Train a league

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Run `npm run test:training` to build the native simulator and test the trainer locally.

Sign in to Modal once, then choose a fresh name for each training run.

```
uvx modal@1.7.1 token new --activate --verify
npm run train -- bow-01
```

One Modal GPU job trains 16 bots for 200 rounds and selects a champion. Training leaves the game unchanged.

| Task | Command |
| --- | --- |
| Check the pipeline in two small rounds | `npm run train -- smoke-01 --pilot` |
| Override the default seed of 72 | `npm run train -- bow-02 --seed 51` |
| Train a critic on match outcomes | `npm run train -- critic-01 --critic variable` |
| Recover a disconnected run with its original name and call ID | `npm run train -- bow-01 --recover fc-...` |

Keep the whole `runs/bow-01/` directory. Export needs the 16 policies in `round-1/` and the tournament scores in `metrics.jsonl`. The trainer also saves the champion as `best.pt`.

## Preview and compare

After [local setup](#run-locally), export a preview without replacing the current roster.

```
npm run export-bot -- runs/bow-01 --preview candidate
npm run evaluate:dodge -- web/public/bots.bin web/rosters/candidate.bin
npm run dev
```

Open `/?bots=candidate` on the dev server. The preview starts on the champion. Use the number buttons or arrow keys to switch bots.

The dodge test compares both champions against five scripted archers. For a head-to-head match, run `npm run test:training` first, then substitute two run names below.

```
uv run --python 3.12 --with-requirements training/requirements.txt \
  python -m training.evaluate runs/bow-01/best.pt runs/bow-02/best.pt --per-side 512
```

The evaluator reports wins, losses, and draws from the first bot's perspective across both starting positions.

## Publish

To replace the roster, run `npm run export-bot -- runs/bow-01`. This overwrites `web/public/bots.bin`. The WebAssembly build embeds the champion and the `?bots` menu loads the full roster.

Run `npm run build` and `npm test` before publishing. Run `npm run deploy` to rebuild and publish to GitHub Pages.

## Bot behavior

All three difficulties use Bot 7 from `two-arrow72`. Terminator plays at full strength. Tune WALL-E and RoboCop in [bot.rs](sim/src/bot.rs).

The [policy](training/policy.py) reads the last four [observations](sim/src/controls.rs) every 150 ms and chooses movement, stance, bow timing, yaw, and pitch.

The [league](training/league.py) trains every bot throughout the run. After round 80, a tournament picks four leaders. In rounds 81 through 120, bots also imitate a leader and learn from [replays](training/interleave.py) that change one choice while holding later actions fixed. The [final tournament](training/tournament.py) selects the champion by wins plus half a point per draw.

By default, bots learn from changes in health advantage and a terminal bonus or penalty. With `--critic variable`, the [critic](training/critic.py) estimates tournament points from both players' observations. The current champion's run also used a smoothing penalty that the trainer no longer includes.
