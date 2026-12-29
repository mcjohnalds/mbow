# Train a league on a Modal GPU

```
npm run train -- bow-01
```

Run commands from the repository root. Choose a fresh name each time. The default job trains 16 independent bots from scratch for 200 rounds. It uses seed 72 and costs about $0.035 at the rates we measured. One job handles training and tournament selection. Training leaves the web game unchanged. GPU runs can produce different winners.

The live champion is Bot 7 from `two-arrow72`. It tracks the two most recent visible enemy arrows and won 1,432 of 2,048 games (69.9%) against Bot 11 from `critic-c72`. We used seed 72, variable replay delays, and critic smoothing for this experiment. The standard trainer omits smoothing.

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

Export replaces `web/public/bots.bin`. All three levels use the tournament winner. The menu defaults to Easy. Hard and the `/?bots` roster use the original policy.

Tune Easy and Medium in `sim/src/bot.rs`. In `Difficulty::weights`, each row sets a target rank (zero means best), the largest allowed score gap between the target and the best option, and the spread around that target. A wider spread gives more options a chance. Easy aims around the third choice and favors the second bow choice. Medium favors the best scores. Both become more likely to release as they draw the bow.

| Setting | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Player draws and arrows seen | None | Half | All |
| Wait before drawing again | 2 s | 0.1 s | None |
| Movement decision interval | 0.75 s | 0.75 s | 0.15 s |
| Extra chance to pause without a visible arrow | 2/3 | 1/3 | None |

Easy and Medium steer away from walls. Spotting an arrow lets Medium change movement immediately and overrides wall steering.

Use `npm run deploy` to publish the current build to GitHub Pages when requested. Pushing the source branch alone leaves the live game unchanged.

## How the league learns

Each bot sees four observations per decision, including the current one. Each observation includes the position, velocity, and age of the two most recent visible enemy arrows still flying inside the arena, newest first. Missing arrows have zeroes in their slots. Older checkpoints ignore the second slot. The league keeps the history window fixed. The older GRPO trainer increased the window from 4 to 8, 16, and 34 observations as training progressed. The `legacy:*` scripts exist for historical comparisons.

Every round rotates opponents and trains both players on their own decisions. Each bot plays 128 games on each side, up to 96 decisions per game. It learns from changes in its health advantage plus a bonus for winning or a penalty for losing. Each decision gets credit for the next change, plus later changes discounted by 0.96 per decision. The trainer adjusts the probability of the whole action and limits how much a change in probability can improve the training objective.

After round 80 a short tournament selects four leaders. The trainer saves a frozen copy of each leader and assigns it to four bots as a reference. All 16 bots keep their own weights.

Rounds 81 through 120 add counterfactual replay. The simulator changes one choice for one decision, holds all other recorded choices fixed, and compares the resulting health margins after up to five decisions (0.75 seconds). Each bot takes 32 extra training steps per round on batches of 512 examples from across the league. It learns to avoid costly choices while trying to match its reference's action probabilities. Only training uses the frozen copies.

The last 80 rounds continue regular league play without replay. A full-length tournament picks the winner. No bot needs a separate phase of training against itself.

To adapt this method to another game, supply observations, discrete choices, scoring, and a termination condition. Replay needs a simulator that can reproduce a trajectory and try alternative choices. The trainer has no rules for particular movements or shots. These experiments cover only mbow.

### Outcome-only critic experiment

```
npm run train -- critic-01 --critic variable
```

With `--critic`, games run until a result or the tournament limit of 800 decisions. The critic sees both players' current observations during training. Each bot still sees only its own history. The critic learns to predict the final tournament points (win 1, draw 0.5, loss 0) from 65,536 live positions per round. Health stays in the observations. The trainer gives no reward for a health lead.

Bots learn from changes in the critic's estimate, using the actual result at the end. This gives generalized advantage estimation with gamma 1 and lambda 0.96. Replay changes one choice at a time at 16 sampled decisions per selected game. It scores each alternative with the critic or the actual result if the branch ends. Replay keeps the other recorded choices fixed.

- `--critic one-step` scores the next state.
- `--critic variable` samples a delay on a logarithmic scale from one decision through the remaining recording. All alternatives at a given decision use the same delay.

The run saves `critic.pt` separately from the bots. In `metrics.jsonl`, compare `mse` with `constant_mse` to see how well the critic predicts each new round before fitting on it. The constant predictor always gives both players 0.5.

For each variant, we trained two leagues from scratch with seeds 44 and 72. Each faced both standard leagues from those seeds. Each row covers 16,384 full-length games across all bot pairings and 8,192 separate champion games. We counted draws in the denominator. Each run used 200 rounds. The critic runs used longer games and more compute.

| Critic mode | Roster win rate | Champion win rate |
| --- | ---: | ---: |
| One step | 7.9% | 1.2% |
| Variable delay | 38.7% | 30.4% |
| Variable delay with smoothing | 43.0% | 29.8% |

We removed smoothing after repeating the variable-delay comparison with four more seeds (17, 51, 93, and 108) against the same opponents. The penalty added 0.25 times the mean absolute change in the critic's log odds between consecutive states. On the four new seeds, smoothing reduced the average roster win rate from 49.0% to 44.7%.

Across all six seeds, smoothing helped three rosters and hurt three. Each variant played 49,152 roster games and 24,576 champion games.

| Variable-delay critic | Roster win rate | Champion win rate |
| --- | ---: | ---: |
| Without smoothing | 45.6% | 37.6% |
| With smoothing | 44.1% | 31.3% |

We also ran seed 72 for 200 rounds without replay. Against the two standard leagues, the variable-delay critic roster won 26.0% with replay and 5.0% without it. Head to head, the roster with replay won 3,593 of 4,096 games (87.7%). Skipping replay also removed the extra updates and leader imitation, so this single-seed test measures the whole stage.

### Two-arrow experiment

We matched the seed, 200 rounds, variable replay, and critic smoothing of `critic-c72` for one experimental run, `two-arrow72`. Bot 7 beat Bot 11 in 1,432 of 2,048 games (69.9%), with 605 losses and 11 draws. The new roster won 2,460 of 4,096 games (60.1%). Both comparisons swapped sides. Bot 11 and its roster used the original single-arrow observation.

In 1,200 scripted openings per condition, a full-power shot hit Bot 11 13 times alone and 103 times when a minimum-power shot followed four ticks later. It hit Bot 7 4 times alone and 56 times with the follow-up. Hiding the second arrow from Bot 7 increased the latter count to 68. This one run cannot establish how much of the overall win rate came from the extra input.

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
