# Train a bow duel league

Install Node.js 24 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Sign in to Modal once with `uvx modal@1.7.1 token new --activate --verify`. Run commands from the repository root.

```
npm run train -- bow-01
```

Choose a fresh name for each run. One Modal GPU job trains 16 bots from scratch and selects a champion without changing the game. Four runs with the default schedule averaged $0.035 each.

| Task | Command |
| --- | --- |
| Test training code locally (requires Rust) | `npm run test:training` |
| Check the Modal pipeline in two small rounds | `npm run train -- smoke-01 --pilot` |
| Change the default seed of 72 | `npm run train -- bow-02 --seed 51` |
| Train on match outcomes alone | `npm run train -- critic-01 --critic variable` |
| Recover after a disconnect | `npm run train -- bow-01 --recover fc-...` |

For recovery, reuse the original name and printed call ID. Keep the entire run directory. Export needs all 16 policies in `round-1/` and the scores in `metrics.jsonl`. The trainer copies the winner to `best.pt`.

## Preview and compare

Complete the [local game setup](../README.md#run-locally) through `npm ci`.

```
npm run export-bot -- runs/bow-01 --preview candidate
npm run evaluate:dodge -- web/public/bots.bin web/rosters/candidate.bin
npm run dev
```

Open `/?bots=candidate` on the dev server. The preview starts on the winner. Use the number buttons or left and right arrow keys to switch bots.

The dodge test pits both champions against five scripted archers for 48 games each. For a head-to-head match, build the native simulator with `npm run test:training`, then substitute your run names below.

```
uv run --python 3.12 --with-requirements training/requirements.txt \
  python -m training.evaluate runs/bow-01/best.pt runs/bow-02/best.pt --per-side 512
```

The evaluator reports wins, losses, and draws from the first bot's perspective across both starting positions.

## Release a roster

```
npm run export-bot -- runs/bow-01
npm run build
npm test
```

Export replaces `web/public/bots.bin`. The WebAssembly build embeds the champion. The `?bots` menu loads the full roster. Run `npm run deploy` to rebuild and publish to GitHub Pages.

Tune difficulty in [bot.rs](../sim/src/bot.rs). Easy and Medium hide the player's aim, steer away from walls, and change how the bot samples aim and bow actions. Medium can interrupt a movement pause to dodge a visible shot.

| Setting | WALL-E | RoboCop | Terminator |
| --- | ---: | ---: | ---: |
| Chance to see a draw and its arrow | 0% | 50% | 100% |
| Delay before drawing again | 2 s | 0.1 s | None |
| Normal movement interval | 0.75 s | 0.75 s | 0.15 s |
| Extra chance to pause without a visible arrow | 2/3 | 1/3 | None |

## How training works

Every 150 ms, a [single-layer transformer](policy.py) with four attention heads and 128-dimensional embeddings reads the last four observations. Each [observation](../sim/src/controls.rs) contains 41 values covering both archers, nearby walls, elapsed time, and the two newest visible enemy arrows in flight. Five outputs control movement, stance, bow timing, yaw, and pitch.

All 16 bots learn for 200 rounds. Each plays 128 games per side per round against rotating opponents. The [trainer](selfplay.py) uses a clipped policy gradient on the joint action and discounts later score changes by 0.96 per decision.

| Rounds | What happens |
| --- | --- |
| 1 through 80 | Bots learn from their own decisions. A tournament then picks four leaders. |
| 81 through 120 | Each bot also learns from league-wide replays and imitates a frozen copy of one leader. All bots keep their own weights. |
| 121 through 200 | Bots keep playing and learning without replay or imitation. |

[Counterfactual replay](interleave.py) changes one choice at a time and holds all other recorded choices fixed. Each bot takes 32 extra updates per replay round, with 512 examples per update.

| | Default | `--critic variable` |
| --- | --- | --- |
| Game limit | 96 decisions (14.4 s) | 800 decisions (120 s) |
| Learning signal | Changes in health advantage plus a win bonus or loss penalty | Changes in predicted tournament points, ending with the actual result |
| Replay comparison | Health advantage after up to five decisions | Predicted points or final result after a delay sampled on a logarithmic scale |

The [critic](critic.py) sees both players' observations during training. It learns from 65,536 positions per round. The trainer saves it separately in `critic.pt`. The browser runs only the bot.

The [final tournament](tournament.py) gives each bot 16 games per side against each rival. A win earns one point, a draw earns half, and a loss earns zero. If both bots survive 120 seconds, they draw regardless of health.

## Current champion

Terminator uses **Bot 7** from `two-arrow72`. That run used seed 72, variable replay delays, and a penalty for sudden changes in the critic's predictions. The current trainer omits that smoothing penalty.

Bot 7 won 1,432 of 2,048 games (69.9%) against the previous champion, Bot 11 from `critic-c72`. Its roster won 2,460 of 4,096 games (60.1%) against the previous roster. Both comparisons swapped sides and counted draws in the denominator.

Bot 11 tracked only the newest arrow. To test whether a weak follow-up shot could distract it, we fired one four ticks after a full-power shot. Each condition covered 1,200 openings.

| Hits from the full-power shot | Bot 11 | Bot 7 | Bot 7 with the older arrow hidden |
| --- | ---: | ---: | ---: |
| Alone | 13 | 4 | 4 |
| With a follow-up | 103 | 56 | 68 |

Tracking the older arrow helped Bot 7 in this opening. The two training runs cannot isolate how much it contributed to the overall win rate.

## Why these defaults?

- **Replay timing.** In a single-seed comparison, the standard roster won 94% against a roster that skipped replay and 98% against one that delayed replay until the last 40 rounds. Each matchup covered 2,048 games.
- **Scoring.** Across six seeds, outcome-only critic rosters won 45.6% of 49,152 games against two health-reward rosters. Smoothing lowered that to 44.1%. The corresponding champions won 37.6% and 31.3% of 24,576 games per variant. These experiments used the earlier single-arrow observations.
