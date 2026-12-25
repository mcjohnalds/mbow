# Bow duel training

Run from the repo root. Modal needs one login per machine with `uvx modal token new`. Give each run a unique name.

```
uvx modal@1.7.1 run -m training.remote --name duel-2
```

The default run trains for up to 400 updates of 96 groups of 8 duels. Every group shares a simulation seed, starting side, frozen opponent, and opponent sampling noise. TorchRL GRPO compares the eight results using win or loss plus the remaining health difference divided by 20. The opponent pool keeps six snapshots, adding one every ten updates.

The transformer sees four observations and decides every three ticks. It chooses movement, stance, bow timing, and aim offsets relative to the opponent's current center. The simulator supplies the bearing. The policy learns to adjust for motion and arrow drop. Duels time out after 12 seconds.

Every 25 updates and at the end, the trainer plays 128 duels per side against each of three fixed opponents. It loads `policy-300.pt` from `duel-1`, `local-43`, and `local-44` in the `mbow-training` volume. These opponents only participate in evaluation. The score counts wins as one point and draws as half a point, divided by the number of duels.

Training stops after four consecutive checks without a new high score. Modal saves the highest-scoring policy as `best.pt`, logs each check in `metrics.jsonl`, and keeps numbered checkpoints every 100 updates and at the end. The launcher downloads them to `runs/<name>/` on completion. To recover the first run on another machine, run `uvx modal volume get mbow-training duel-1 runs/duel-1`.

## ME-ES experiment

```
uvx modal@1.7.1 run -m training.remote --name me-es-test --evolution --updates 18 --groups 32 --seed 72
```

Here `--updates` caps cycles and `--groups` sets the number of paired positive and negative weight perturbations per step. The archive starts with 16 randomly initialized policies.

Each cycle explores for 10 steps from a random elite. Novelty averages the five nearest trajectory distances among the current elites and the models visited during this exploration. Each comparison averages Euclidean distance at aligned 150 ms samples across matches with identical opponents, sides, seeds, and action sampling noise. Samples use the simulator's normalized world position, movement, health, and bow draw.

Then each elite takes 20 steps against frozen copies of the other 15. Each variation plays both sides against every opponent. Wins earn one point and draws earn half. The trainer ranks the variations and updates the parent using their paired differences in rank.

After each phase, the trainer tests the incumbents and candidates from every fifth step against the same 16 frozen elites. It chooses the strongest model as the first group center. It then adds the trajectory farthest from its nearest center until it has 16 centers. Each group keeps its highest scorer.

The trainer saves the 16 survivors as `elite-0.pt` through `elite-15.pt` and the highest validation win rate as `best.pt`. Four cycles without an improvement end the run. The three validation opponents never participate in evolution.

## Train against an archive

```
uvx modal@1.7.1 run -m training.remote --name archive-test --archive me-es-16 --seed 44
```

Use the name of a completed ME-ES run in the Modal volume. GRPO starts a fresh policy and samples one opponent uniformly per update from the archive's `elite-*.pt` files and up to six recent self-play snapshots. The archived policies stay fixed. The default GRPO rewards, validation opponents, and stopping rule still apply.

## Local checks

```
~/.cargo/bin/cargo build --locked --release --lib
uv venv --python 3.12
uv pip install -r training/requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m training.evaluate runs/duel-1/policy-300.pt runs/duel-1/policy-400.pt
```

The evaluation plays 512 duels per side against each opponent. Both scripted archers shoot at full charge. One stands still and one strafes right. In `duel-1`, checkpoint 300 won 2,005 of 2,048 duels against them. Checkpoint 400 won 1,546 of 2,048 against them and beat checkpoint 300 head-to-head. Use checkpoint 300 for the first human playtest.
