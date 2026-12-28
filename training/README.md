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

## Fine-tune the champion on Modal

Start with a completed population run. The same transformer learns from counterfactual replays and then plays against itself. The browser runs just that transformer.

```
npm run train:direct -- direct-01 --from-run runs/duel-01 --rounds 7
npm run export-bot -- runs/duel-01 --champion runs/direct-01/final.pt --preview direct
npm run evaluate:dodge -- web/rosters/direct.bin
```

In round one the bot faces the original roster. Later rounds split opponents evenly between the roster and the current policy. For every control, the simulator changes one choice for one decision and replays the other recorded choices over five decisions (0.75 seconds). Training penalizes choices that produce a worse health margin than the best alternative and rewards matching the original champion's probabilities. Each round saves `round-N.pt`.

The final phase runs 20 batches of 384 self-play duels, each lasting up to 96 decisions. Both players react to the new state at every decision. Clipped policy updates use the joint probability of all choices and reward changes in the same health and win score as population training. Each decision gets credit for later changes with a discount of 0.96 per step. The run saves the result in `final.pt`.

Omit `--rounds` for a two-update replay pilot that saves only `round-1.pt`. To override replay settings for experiments, each `--target` takes a hold duration, a simulation duration (both in decisions), and the action head indices to score.

Open `/?bots=direct` on the local dev server to play the preview. To recover a disconnected run, use `npm run train:direct -- direct-01 --recover fc-...`.

## Refine a champion locally

Run this after a population run. It uses the local CPU and leaves the original checkpoints intact.

```
npm run refine -- runs/duel-01 runs/duel-01/refined.pt --stage 3 3 40 0 --stage 1 5 20 2 3
npm run export-bot -- runs/duel-01 --refined runs/duel-01/refined.pt
npm run evaluate:dodge
```

Each stage replays duels against the roster with varied opponent action probabilities. It changes one action at a time, holds the remaining decisions fixed, and trains a small network to predict how much health advantage each choice costs compared with the best alternative. The next stage uses the updated champion.

`--stage` takes the number of decisions to hold a choice, the number to simulate, the penalty strength, and one or more action head indices. The example refines movement (0) first, then bow timing (2) and horizontal aim (3). Use `--preview NAME` on export to leave the default roster untouched.

`evaluate:dodge` tests the default WebAssembly champion or a standalone roster file you supply. When the default champion includes auxiliary networks, it also tests the champion with those networks disabled. The shooter leads toward the last dodge, alternates sides, aims at center, or always leads to the left or right. Each mode runs 48 duels with a 45-second limit. Scores report the bot's wins, losses, and draws. Switches count consecutive lateral dodges that changed direction. This evaluation runs separately from the test suite.

## Publish

Publish the current roster to GitHub Pages.

```
npm run deploy
```

## Recover a disconnected run

Use the original run name and printed call ID. Repeat `--no-export` if you used it.

```
npm run train -- duel-01 --recover fc-...
```
