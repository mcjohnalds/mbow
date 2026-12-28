# Training

Run commands from the repository root. Use a new name for each run.

## Setup

Install Node.js 24, Rust, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run once.

```
npm ci
rustup target add wasm32-unknown-unknown
uvx modal@1.7.1 token new --activate --verify
```

## Check the pipeline

```
npm run test:training
npm run train pilot-01
```

The pilot runs two updates on Modal.

## Experiment

```
npm run train -- experiment-01 --experiment
```

Training stops after 200 updates or 200 seconds, whichever comes first. Check `updates` and `retained` in `runs/experiment-01/metrics.jsonl` for the total updates and saved checkpoint. Pilots and experiments leave the game roster unchanged.

## Production

```
npm run train -- duel-01 --updates 750
```

This replaces `web/public/bots.bin`. Add `--no-export` to keep the current roster.

Publish the current roster to GitHub Pages.

```
npm run deploy
```

## Recover a disconnected run

Use the original run name and printed call ID. Repeat `--no-export` if you used it.

```
npm run train -- duel-01 --recover fc-...
```
