# Train a league on a Modal GPU

```
npm run train -- bow-01
```

Run commands from the repository root. Choose a fresh name each time. The default job trains 16 independent bots from scratch for 200 rounds. It uses seed 72, the settings for the Hard bot, and costs about $0.035 at the rates we measured. One job handles training and tournament selection. Training leaves the web game unchanged. GPU runs can produce different winners.

## Setup and troubleshooting

Install Node.js 24, Rust, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run `npm ci` and `rustup target add wasm32-unknown-unknown`. If needed, authenticate once with `uvx modal@1.7.1 token new --activate --verify`.

- Check the code locally with `npm run test:training`.
- Check the full pipeline with `npm run train -- smoke-01 --pilot`. This runs just two small rounds. Use a normal run for a playable opponent.
- To repeat an experiment with a different starting seed, run `npm run train -- bow-02 --seed 51`. The optional `--experiment` flag uses the same budget as the default.
- After a disconnect, run `npm run train -- bow-01 --recover fc-...` using the original name and printed call ID.

## Preview and evaluate

```
npm run export-bot -- runs/bow-01 --preview candidate
npm run evaluate:dodge -- web/rosters/candidate.bin
npm run dev
```

Open `/?bots=candidate` on the dev server. It starts on the tournament winner. Use the numbered buttons or arrow keys to compare all 16 bots. The dodge check plays the winner against five scripted archers for 48 games each. Use head-to-head matches to compare strength as well.

The run directory contains the winner in `best.pt`, all 16 policies in `round-1/`, and tournament scores and training settings in `metrics.jsonl`. Keep the run directory for future comparisons.

## Update the web game

```
npm run export-bot -- runs/bow-01
npm run build
npx playwright test -c web
```

Export replaces `web/public/bots.bin`. All three levels use the tournament winner. Easy and Medium adjust arrow visibility and set aim and bow temperatures in `web/main.ts`. On Easy and Medium, aim choices below the fourth-best score or more than 6.25 points behind the best score lose probability smoothly as the gap grows. The simulator favors scores near the midpoint of the third and fourth choices, up to five points behind the best. Hard and the `/?bots` roster use the original probabilities. Bow timing controls shot strength. Easy uses temperatures of 2 for aim and 0.45 for bow timing. Medium uses 0.55 for aim and 0.06 for bow timing to favor higher scores. Both give a bonus to bow scores near the second-best choice and smoothly penalize choices more than one point behind the best. While drawing, they multiply the release probability by the draw fraction raised to the power of 2.5. The remaining probability goes to continuing the draw. After firing, Easy waits 2 seconds to draw again and Medium waits 0.1 seconds. Hard has no cooldown. All levels sample movement at temperature 1. Easy ignores the player’s bow draw and incoming arrows. Medium sees both the draw and the arrow for roughly half of shots. Both choose movement and stance every 0.75 seconds. Easy pauses on two thirds of movement decisions. Medium pauses on one third when it sees no arrow. Spotting a new arrow lets Medium move immediately. Wall steering pauses while an arrow is visible so Medium can dodge. The menu defaults to Easy.

Use `npm run deploy` to publish the current build to GitHub Pages when requested. Pushing the source branch alone leaves the live game unchanged.

## How the league learns

Each bot sees four observations per decision, including the current one. The league keeps that window fixed. The older GRPO trainer increased the window from 4 to 8, 16, and 34 observations as training progressed. The `legacy:*` scripts exist for historical comparisons.

Every round rotates opponents and trains both players on their own decisions. Each bot plays 128 games on each side, up to 96 decisions per game. It learns from changes in its health advantage plus a bonus for winning or a penalty for losing. Each decision gets credit for the next change, plus later changes discounted by 0.96 per decision. The trainer adjusts the probability of the whole action and limits how much a change in probability can improve the training objective.

After round 80 a short tournament selects four leaders. The trainer saves a frozen copy of each leader and assigns it to four bots as a reference. All 16 bots keep their own weights.

Rounds 81 through 120 add counterfactual replay. The simulator changes one choice for one decision, holds all other recorded choices fixed, and compares the resulting health margins after up to five decisions (0.75 seconds). Each bot takes 32 extra training steps per round on batches of 512 examples from across the league. It learns to avoid costly choices while trying to match its reference's action probabilities. Only training uses the frozen copies.

The last 80 rounds continue regular league play without replay. A full-length tournament picks the winner. No bot needs a separate phase of training against itself.

To adapt this method to another game, supply observations, discrete choices, scoring, and a termination condition. Replay needs a simulator that can reproduce a trajectory and try alternative choices. The trainer has no rules for particular movements or shots. These experiments cover only mbow.

### League experiment results

The comparison roster used 200 GRPO rounds, 60 GRPO rounds with replay, 20 more GRPO rounds, then 20 batches against each bot's own copy. Each league played that same roster in 4,096 full-length games, with every pairing on both sides. Champions played separately in 2,048 games per run. Draws count as games played.

| Training seed | Roster win rate | Champion win rate | Modal training cost |
| --- | ---: | ---: | ---: |
| 44 | 58.2% | 93.8% | $0.034 |
| 51 | 64.5% | 94.0% | $0.036 |
| 72 | 62.8% | 55.0% | $0.034 |
| 93 | 66.5% | 48.7% | $0.036 |

League training averaged $0.035 versus $0.117 for the comparison roster. A separate 260-round league won 57% against the four shorter leagues combined. It used more training and different settings, and only one starting seed.

With seed 72, the standard league won 94% against a league that skipped replay, 98% against one that moved replay to the last 40 rounds, and 98% against one that spread 40 replay rounds over the last 120 rounds. Each comparison covered 2,048 games. All runs kept regular training active for 200 rounds. The result supports giving the bots time to adjust after replay. It does not establish why this helps.

To separate opponent choice from scoring, four runs started from the same bots just before individual self-play. Each ran 20 rounds with 32 weight updates per round. Against the previous champion (joint-01), rewarding each decision for subsequent score changes won 52% with rotating opponents and 50% against copies during training. Giving every decision the game's final score relative to seven other games won 35% and 34%, respectively. Halving the weight updates produced the same ordering.
