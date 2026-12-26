# Bow duel training

## Train and play

Run from the repository root with Node.js 24, Rust, and [uv](https://docs.astral.sh/uv/getting-started/installation/). For first-time setup, run `npm ci`, `rustup target add wasm32-unknown-unknown`, and `uvx modal@1.7.1 token new --activate --verify`.

```
npm run train duel-01
npm run dev
```

Each run needs a new name. The default Modal pilot caps each bot at 50 updates. Training saves the rounds in `runs/duel-01/` and automatically replaces `web/public/bots.bin` after the last tournament. For experiments that leave the playable roster alone, use `npm run train -- experiment-01 --no-export`.

- The build embeds the three highest scorers in the game. Each duel starts with one at random. Terminator switches to a different finalist every 2 to 5 seconds of play, keeping its observation history and the duel state.
- Append `?bots` to load all 16 bots. Click a number or use the arrow keys to pick a fixed opponent. Rematches keep your choice.
- To reuse a finished run, run `npm run export-bot runs/duel-01`. The exporter reads the last tournament even if you pass the run's `best.pt`. Restart `npm run dev` after changing the roster.
- Commit `web/public/bots.bin` to share the roster. `npm run deploy` builds and publishes it to GitHub Pages. Builds never train or search local runs.

## Continue training

```
npm run train -- duel-02 --from-run runs/duel-01 --updates 125 --seed 45
npm run train -- duel-03 --from-run runs/duel-02 --updates 200 --seed 46
npm run train -- duel-04 --from-run runs/duel-03 --updates 1000 --seed 47
```

These are the stages of the original 1,000-update run. Each cap includes earlier updates. Resuming starts a new round, keeping all bot and encoder weights, encoder settings, champion, rotation order, and plateau checks. Optimizers start fresh. Use `npm run train -- --help` for options.

## How it works

Sixteen randomly initialized bots learn through GRPO. Bot 0 starts as champion. Each round freezes the opponent pool. Twelve generalists, including the champion, split each update between two random peers. Four exploiters play only the champion. Every 25 updates, exploiters that score above 50% or go four checks without improvement rejoin the generalists.

When all four finish, a round robin selects the next champion. Wins score one point and draws score half. Four different non-champions take their turn. Training stops after four consecutive rounds where the winner fails to beat the previous frozen champion. `--patience` controls both stopping rules. At the update cap, a final tournament runs even if exploiters are still training.

Each bot plays 16 groups of eight duels per update. A shared, three-layer transformer embeds the duels. Every 150 ms it sees each player's position, draw, health, last arrow launch velocity, and time since firing. It standardizes features across valid timesteps. It compares each duel with each bot's mean embedding from the other half of its batch, then learns to identify the bot. GRPO adds the log probability of the correct identity to competitive reward before group normalization. `--weight` scales this diversity reward and defaults to 1. Each update discards its games.

## Local checks

```
npm run test:training
npm test
```

For direct Python commands, run `uv venv --python 3.12` and `uv pip install -r training/requirements.txt modal==1.7.1`. The training tests build the native simulation. Evaluate a single checkpoint against independent opponents with `.venv/bin/python -m training.evaluate runs/duel-01/best.pt runs/duel-02/best.pt`. Evaluation plays 512 duels per side by default.

<details>
<summary>Earlier experiments</summary>

These commands reproduce earlier experiments. Use the population trainer above for the browser roster.

### ME-ES and single-learner GRPO

```
uvx modal@1.7.1 run -m training.remote --name duel-new
```

This starts two GPU jobs in sequence. It works with an empty `mbow-training` volume. Each stage saves checkpoints and `metrics.jsonl` on Modal and downloads its output to `runs/` when it finishes.

1. ME-ES starts 16 random policies. It alternates novelty search and competition, keeping the strongest policy in each of 16 behavior groups. It saves the final opponents in `duel-new-opponents/elite-*.pt`.
2. GRPO starts a fresh transformer. Each update samples one frozen opponent uniformly from the generated archive and up to six recent self-play snapshots. The learner adds a snapshot every ten updates. Use `duel-new/best.pt` for evaluation. The last update also goes to `duel-new/policy.pt`.

### Reuse or regenerate opponents

```
uvx modal@1.7.1 run -m training.remote --name pool-new --evolution
uvx modal@1.7.1 run -m training.remote --name duel-another --archive pool-new
```

Run only the second command to reuse an existing archive in the volume. Regenerate opponents after incompatible model or game changes.

### Stopping and validation

Both stages stop after four consecutive checks without a new high score. Change this with `--patience`. The limits below are ceilings.

| Stage | Default limit | Batch size | Progress check |
| --- | --- | --- | --- |
| ME-ES | `--cycles 32` | `--pairs 32` positive and negative perturbation pairs | Best individual win rate each cycle |
| GRPO | `--updates 2000` | `--groups 96` groups of eight duels | Wins plus half credit for draws every 25 updates and at the limit |

Evolution freezes a copy of the first completed generation for comparison. GRPO measures performance against the frozen archive. Validation uses fixed seeds and plays 128 duels on each side per opponent. These scores track progress against familiar opponents. To test generalization, evaluate separately against other bots.

For a separate validation panel, pass `--validation run-a/best.pt,run-b/best.pt` with checkpoint paths relative to the volume. Both stages use the supplied panel. No checkpoint names are required by default.

### League training

The previous browser bot came from an eight-bot league with 80 evolved opponents and two rounds of exploiters. The legacy ME-ES command above runs a single learner.

Use the local setup above and an evolved archive available in both `runs/` and the Modal volume.

```
uv pip install modal==1.7.1
.venv/bin/python -m training.league league-new pool-new
```

Eight diverse starters train in parallel by default. Each update samples the original archive, other learners, or recent self-play with equal probability. Every 100 updates they exchange snapshots. Each stops after four checks without improvement or `--updates 1200`, leaving its best snapshot in the pool.

For a cheaper run, add `--bots 4 --patience 2`. This trains four starters, stops each after two checks without improvement, and uses four exploiters in each of the two rounds.

A round robin and optional `--validation` opponents select the champion. Two rounds of main exploiters follow. Use `--history` to add opponents for the champion. Both flags take space-separated checkpoint paths relative to the volume. The final checkpoint is `runs/league-new-counter/round-2/main/best.pt` if both rounds find successful exploiters.

### Main exploiters

Start from a local-coordinate champion and diverse checkpoints on the Modal volume.

```
uvx modal@1.7.1 run -m training.exploit --name league-new --champion duel-new/best.pt --starts duel-new-opponents/elite-0.pt,duel-new-opponents/elite-1.pt
```

Each round trains one exploiter per start in parallel against the frozen champion alone. The champion then trains against all exploiters that scored above 50% in their round, past champions, and any additional checkpoints in `--history` (comma-separated). Each round resets the exploiters to their starting weights. Defaults are `--rounds 2 --updates 100` per learner. Evaluate `runs/league-new/round-2/main/best.pt`.

</details>
