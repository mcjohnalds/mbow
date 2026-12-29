import copy
import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
from torchrl.objectives.llm import GRPOLoss

from training.arena import Arena, alternatives
from training.evaluate import summarize
from training.policy import FEATURES, HEADS, Policy
from training.train import (
    GROUP,
    WINDOWS,
    advantages,
    evaluate,
    live_slots,
    make_rollout,
    optimize,
    plateau,
    sample,
    stage_limit,
    train,
)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_both_sides_can_win_and_terminal_games_freeze(self):
        with Arena([11, 11, 12, 12]) as arena:
            obs = arena.step()
            torch.testing.assert_close(obs[:, :, 0] * 16, torch.full((2, 4), 28.0))
            for _ in range(40):
                actions = torch.tensor([4, 0, 2, 3, 4], dtype=torch.uint8).repeat(
                    2, 4, 1
                )
                for side in range(2):
                    actions[side, side::2, 2] = obs[side, side::2, 7] == 1
                obs = arena.step(actions)
                torch.testing.assert_close(obs[:, :, 6], obs.flip(0)[:, :, 17])
            self.assertEqual(obs[:, :, 6].tolist(), [[1, 0, 1, 0], [0, 1, 0, 1]])
            torch.testing.assert_close(arena.step(actions), obs)

    def test_replay_branches_from_the_same_state_on_both_sides(self):
        seeds = [11, 12]
        tape = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 12, 2, 1)
        for side in range(2):
            actions = tape.clone()
            actions[:, 7, side, 2] = 1
            scores = alternatives(seeds, actions, side, 5, 1)
            for aim in (3, 8):
                actions[:, 7, side, 3] = aim
                with Arena(seeds) as arena:
                    for pair in actions.permute(1, 2, 0, 3):
                        obs = arena.step(pair)
                margin = obs[side, :, 6] - obs[1 - side, :, 6]
                torch.testing.assert_close(scores[:, 7, 3, aim], margin)
            self.assertTrue((scores[:, 7, 3, 3] > scores[:, 7, 3, 8]).all())

    def test_refinement_preserves_other_heads_and_masks(self):
        from training.policy import load
        from training.refine import fit

        bot = Policy().eval()
        x = torch.randn(32, 4, FEATURES)
        before = bot(x)
        net = fit(x[:, -1], torch.rand(32, 3), 20, updates=2)
        bot.refinements["2"] = net
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "refined.pt"
            torch.save(
                {
                    "policy": bot.state_dict(),
                    "history": 4,
                    "local": True,
                    "refinements": {"2": net.strength},
                },
                file,
            )
            after = load(file)(x)
            legacy = torch.load(file, weights_only=True)
            for key in ("embed.weight", "refinements.2.0.weight"):
                legacy["policy"][key] = legacy["policy"][key][:, :34]
            torch.save(legacy, file)
            single = x.clone()
            single[:, :, 34:] = 0
            torch.testing.assert_close(load(file)(x), bot(single))
        torch.testing.assert_close(after, bot(x))
        torch.testing.assert_close(after[:, [0, 1, 3, 4]], before[:, [0, 1, 3, 4]])
        self.assertFalse(torch.equal(after[:, 2], before[:, 2]))
        self.assertTrue((after[:, 2, 3:] == -1e9).all())

    def test_direct_loss_reduces_costly_choices_and_leaves_ties_alone(self):
        from training.direct import objective

        logits = torch.zeros(2, 3, requires_grad=True)
        prior = logits.detach().softmax(-1)
        cost = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        objective(logits, prior, cost).backward()
        self.assertGreater(logits.grad[0, 1], 0)
        self.assertTrue((logits.grad[0, [0, 2]] < 0).all())
        torch.testing.assert_close(logits.grad[1], torch.zeros(3))

    def test_direct_training_updates_the_transformer_without_extra_networks(self):
        from training.direct import dataset, fit

        policy = Policy().eval()
        base = copy.deepcopy(policy)
        data = dataset(policy, base, base, 44, 16, [[3, 3, 0], [1, 5, 2, 3]])
        frames, prior, cost = data
        torch.testing.assert_close(prior, base(frames).softmax(-1))
        self.assertFalse(cost[:, [1, 4]].any())
        self.assertFalse(cost[:, 2, 3:].any())
        self.assertTrue(cost.any())
        fit(policy, data, 2, 0.0008)
        self.assertFalse(policy.refinements)
        self.assertFalse(
            torch.equal(policy.encoder.linear1.weight, base.encoder.linear1.weight)
        )
        self.assertTrue(torch.isfinite(policy(frames)).all())

    def test_self_play_shares_delayed_credit_and_terminal_score(self):
        from training.arena import score
        from training.selfplay import returns

        health = torch.tensor([[1.0, 1.0, 0.75, 0.75], [1.0, 1.0, 1.0, 0.0]])
        margin = score(health, health.flip(0))
        first = torch.tensor([0.375, 0.75, 2.0])
        torch.testing.assert_close(returns(margin, 0.5), torch.stack([first, -first]))

    def test_self_play_updates_one_policy_on_both_sides(self):
        from training.selfplay import collect, log_probs, self_play

        policy = Policy().eval()

        def predict(frames):
            actions = torch.tensor([4, 0, 0, 3, 4]).repeat(len(frames), 1)
            n = len(frames) // 2
            actions[:n, 2] = (frames[:n, -1, 7] == 1).long()
            return actions.byte(), log_probs(policy(frames), actions)

        frames, actions, old, advantage = collect(predict, [11], 4, 64, "cpu")
        self.assertLess(len(frames), 128)
        self.assertTrue((frames[:, -1, [6, 17]] > 0).all())
        torch.testing.assert_close(log_probs(policy(frames), actions), old)
        first, second = advantage.chunk(2)
        self.assertTrue((first > 0).all())
        torch.testing.assert_close(first, -second)
        before = policy.output.weight.detach().clone()
        self_play(policy, 44, 1, count=16, steps=40)
        self.assertFalse(torch.equal(before, policy.output.weight))
        self.assertTrue(torch.isfinite(policy(frames)).all())
        self.assertFalse(policy.refinements)

    def test_enemy_arrow_age(self):
        with Arena([11]) as arena:
            self.assertEqual(arena.step()[:, 0, 33].tolist(), [0, 0])
            actions = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 1, 1)
            for _ in range(7):
                arena.step(actions)
            actions[0, 0, 2] = 2
            for age in (3 / 8, 6 / 8, 1, 0):
                self.assertEqual(arena.step(actions)[:, 0, 33].tolist(), [0, age])

    def test_weak_followup_keeps_full_power_arrow_visible(self):
        with Arena([11]) as arena:
            actions = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 1, 1)
            for bow in [0] * 7 + [1, 0, 1]:
                actions[0, 0, 2] = bow
                obs = arena.step(actions)
            enemy = obs[1, 0]
            self.assertEqual(enemy[[33, 40]].tolist(), [3 / 8, 1])
            self.assertLess(abs(enemy[31]), 0.2)
            self.assertLess(enemy[39], -0.8)
            self.assertFalse(arena.step(actions)[1, 0, 34:].any())

    def test_elapsed_time_for_both_players(self):
        with Arena([11]) as arena:
            self.assertEqual(arena.step()[:, 0, 32].tolist(), [0, 0])
            idle = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 1, 1)
            for _ in range(400):
                obs = arena.step(idle)
            self.assertEqual(obs[:, 0, 32].tolist(), [0.5, 0.5])

    def test_group_normalization_and_shared_opponent_noise(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
        torch.testing.assert_close(
            advantages(rewards, 3), torch.tensor([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        )
        action = sample(torch.zeros(6, 5, 9), 3)
        torch.testing.assert_close(action, action[::3].repeat_interleave(3, dim=0))

    def test_opponent_comparison_includes_draws_and_reuses_match_seeds(self):
        samples = []

        def play(seeds, side):
            samples.append((seeds.tolist(), side, torch.rand(1).item()))
            return {"wins": 1, "losses": 2, "draws": 1}

        with patch("training.train.make_rollout", return_value=play):
            for _ in range(2):
                results = evaluate(None, {"a": None, "b": None}, count=4, seed=10)
                torch.rand(5)
        self.assertEqual(samples[:4], samples[4:])
        self.assertEqual([s[0][0] for s in samples[:4]], [10, 10, 14, 14])
        self.assertEqual(
            summarize(results), {"wins": 4, "losses": 8, "draws": 4, "win_rate": 0.25}
        )

    def test_initial_bias_only_masks_invalid_actions(self):
        policy = Policy()
        bias = policy.bias + policy.output.bias.view_as(policy.bias)
        for row, size in zip(bias, HEADS, strict=True):
            self.assertTrue((row[:size] == 0).all())
            self.assertTrue((row[size:] == -1e9).all())

    def test_history_curriculum(self):
        policy = Policy().eval()
        frames = torch.randn(3, 34, FEATURES)
        for length in WINDOWS:
            policy.history = length
            tokens = policy.embed(frames[:, -length:]) + policy.position[-length:]
            last = policy.encoder(tokens)[:, -1]
            expected = policy.output(last).view(3, 5, 9) + policy.bias
            torch.testing.assert_close(policy(frames), expected)

    def test_small_records_do_not_reset_patience(self):
        checks = []
        stage = {"start": 325, "checks": checks}
        for step, wins in enumerate(
            [563, 658, 820, 898, 1006, 1134, 1105, 1168, 1081, 1164], 1
        ):
            checks.append({"update": 325 + step * 25, "win_rate": wins / 2048})
            self.assertEqual(plateau(stage), step == 10)
        checks[-1]["win_rate"] = 1175 / 2048
        self.assertFalse(plateau(stage))

    def test_budget_leaves_room_for_long_memory(self):
        stages = []
        start = 0
        for end in [300, 450, 600, 750]:
            stages.append({"start": start})
            self.assertEqual(stage_limit(750, stages), end)
            start = end
        self.assertEqual(stage_limit(2, [{"start": 0}]), 2)

    def test_skip_finished_games_without_changing_decisions(self):
        alive = torch.zeros(4, 16, dtype=torch.bool)
        alive[0, ::6] = True
        alive[2, 5] = True
        alive[3, -1] = True
        slots = live_slots(alive.flatten(), 4).view(4, -1)
        self.assertEqual(slots.shape, (4, 4))
        self.assertTrue((slots // 16 == torch.arange(4)[:, None]).all())
        self.assertEqual(alive.flatten()[slots].sum(), alive.sum())
        policy = Policy().eval()
        play = make_rollout(policy, policy, GROUP)
        seeds = np.arange(8)
        torch.manual_seed(7)
        full, _ = play(seeds, 0, steps=16)
        slots = torch.tensor([6, 3, 0, 7])
        torch.manual_seed(7)
        with patch("training.train.live_slots", return_value=slots):
            partial, _ = play(seeds, 0, steps=16)
        for key in ("actions", "old", "frames"):
            torch.testing.assert_close(partial[key][slots], full[key][slots])

    def test_grpo_replay_records_both_players_in_arena_order(self):
        policy = Policy().eval()
        play = make_rollout(policy, policy, GROUP)
        seeds = np.arange(1, 3).repeat(GROUP)
        for side in range(2):
            tape = []
            rows, _ = play(seeds, side, steps=24, tape=tape)
            pairs = torch.stack(tape, 1)
            torch.testing.assert_close(pairs[:, :, side].long(), rows["actions"])
            with Arena(seeds) as arena:
                obs = arena.step()
                for step, pair in enumerate(tape):
                    torch.testing.assert_close(obs[side], rows["frames"][:, step, -1])
                    obs = arena.step(pair.transpose(0, 1))

    def test_population_replay_trains_all_bots_and_saves_winner(self):
        from training.interleave import train_population
        from training.policy import load
        from training.remote import write

        bots = [Policy().eval() for _ in range(2)]
        initial = [bot.output.weight.detach().clone() for bot in bots]
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(None),
            patch("training.train.SIZE", 2),
            patch("training.interleave.SIZE", 2),
            patch("training.interleave.GROUPS", 2),
            patch("training.interleave.tournament", return_value=[0.3, 0.7]),
            patch("training.interleave.optimize"),
        ):
            result = train_population(bots, 45, True)
            out = Path(tmp) / "population"
            write(out, result)
            self.assertEqual(result["best.pt"], result["round-1/1.pt"])
            for i, before in enumerate(initial):
                bot = load(out / f"round-1/{i}.pt")
                self.assertFalse(torch.equal(bot.output.weight, before))
                torch.testing.assert_close(bot.state_dict(), bots[i].state_dict())
                self.assertFalse(bot.refinements)

    def test_population_self_play_ranks_the_updated_bots(self):
        from training.interleave import finish_population

        bots = [Policy().eval() for _ in range(2)]
        with (
            redirect_stdout(None),
            patch("training.interleave.self_play") as play,
            patch("training.interleave.tournament", return_value=[0.6, 0.4]),
        ):
            result = finish_population(bots, 46)
        play.assert_has_calls(
            [unittest.mock.call(bots[0], 46, 20), unittest.mock.call(bots[1], 47, 20)]
        )
        self.assertEqual(result["best.pt"], result["round-1/0.pt"])

    def test_grpo_changes_only_the_learner(self):
        policy = Policy(history=34).eval()
        opponent = copy.deepcopy(policy)
        opponent.history = 4
        before = policy.output.weight.detach().clone()
        play = make_rollout(policy, opponent, GROUP)
        data, valid = play(np.arange(1, 3).repeat(GROUP), 1, steps=80)
        self.assertEqual(data["frames"].shape[-2:], (34, FEATURES))
        torch.testing.assert_close(data["frames"][:, 33], data["frames"][:, :34, -1])
        data = data[valid]
        self.assertTrue((data["frames"][:, -1, [6, 17]] > 0).all())
        self.assertTrue(data["mask"][:, 3].any())
        self.assertTrue((~data["mask"][:, 3]).any())
        objective = GRPOLoss(policy, masking_strategy="generic")
        objective.set_keys(action="actions", sample_log_prob="old")
        self.assertAlmostEqual(objective(data).kl_approx.item(), 0.0, places=5)
        optimize(
            objective, torch.optim.AdamW(policy.parameters(), weight_decay=0), data
        )
        self.assertFalse(torch.equal(before, policy.output.weight))
        self.assertTrue(torch.equal(before, opponent.output.weight))

    def test_plateau_restores_weights_and_optimizer_across_resume(self):
        def short_rollout(bot, opponent, group):
            play = make_rollout(bot, opponent, group)
            return lambda *args: play(*args, steps=2)

        rates = [0.4, 0.5, 0.5, 0.3] + [0.4, 0.3, 0.2] * 3
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(None),
            patch("training.train.SIZE", 2),
            patch("training.train.GROUPS", 2),
            patch("training.train.CHECK_EVERY", 1),
            patch("training.train.PATIENCE", 2),
            patch("training.train.MIN_STAGE", 3),
            patch("training.train.validate", side_effect=rates) as validate,
            patch("training.train.make_rollout", side_effect=short_rollout),
            patch("training.train.tournament", return_value=[1, 0]),
        ):
            first = Path(tmp) / "first"
            second = Path(tmp) / "second"
            final = Path(tmp) / "final"
            train(first, 3, 44)
            train(second, 5, 45, first)
            for name in ("round-1/0.pt", "optimizers.pt"):
                original = torch.load(first / name, weights_only=True)
                restored = torch.load(second / name, weights_only=True)
                torch.testing.assert_close(original, restored)
            train(final, 20, 46, second)
            row = json.loads((final / "metrics.jsonl").read_text())
            self.assertEqual((row["updates"], row["retained"]), (14, 6))
            self.assertEqual([s["best"] for s in row["stages"]], [3, 6, 9, 12])
            self.assertEqual([s["reference"] for s in row["stages"]], [4, 4, 8, 16])
            self.assertEqual([s["history"] for s in row["stages"]], list(WINDOWS))
            self.assertTrue(all(s["plateau"] for s in row["stages"]))
            self.assertEqual(validate.call_count, len(rates))
            saved = torch.load(final / "optimizers.pt", weights_only=True)
            self.assertEqual(saved[0]["state"][0]["step"].item(), 12)

    def test_tournament_pairs_every_bot_on_both_sides(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from training.tournament import scores, tournament

        self.assertEqual(scores(torch.tensor([[1.0, 1.0], [0.5, 0.0]])), [0.75, 0.25])
        bots = [Policy().eval() for _ in range(3)]
        for i, bot in enumerate(bots):
            bot.bias[0, i] = 1000
        self.addCleanup(
            torch.backends.mha.set_fastpath_enabled,
            torch.backends.mha.get_fastpath_enabled(),
        )
        torch.backends.mha.set_fastpath_enabled(False)
        with patch("training.tournament.Arena") as arena, sdpa_kernel(SDPBackend.MATH):
            play = arena.return_value.__enter__.return_value.step
            play.return_value = torch.ones(2, 3 * 3 * 16, FEATURES)
            self.assertEqual(tournament(bots, 42, 1), [0.5] * 3)
            left, right = play.call_args.args[0][:, :, 0].reshape(2, 3, 3, 16)
            self.assertEqual(
                left.tolist(), torch.arange(3)[:, None, None].expand_as(left).tolist()
            )
            self.assertEqual(right.tolist(), left.transpose(0, 1).tolist())

    def test_train_resume_and_export(self):
        from training import remote
        from training.export import encode, export

        def short_rollout(bot, opponent, group):
            play = make_rollout(bot, opponent, group)
            return lambda *args, **kwargs: play(*args, steps=8, **kwargs)

        def local(updates, seed, previous, experiment):
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "run"
                source = None
                if previous:
                    source = Path(tmp) / "source"
                    remote.write(source, previous)
                train(path, updates, seed, source, deadline=0 if experiment else None)
                return remote.files(path)

        with (
            TemporaryDirectory() as tmp,
            chdir(tmp),
            redirect_stdout(None),
            patch("training.remote.app"),
            patch("training.remote.learn") as learn,
            patch("training.train.make_rollout", side_effect=short_rollout),
            patch("training.train.tournament", return_value=list(range(16))),
        ):
            learn.spawn.side_effect = lambda *args: Mock(get=lambda: local(*args))
            public = Path("web/public")
            public.mkdir(parents=True)
            remote.main(["--legacy-grpo", "pilot", "--updates", "1", "--no-export"])
            roster = public / "bots.bin"
            self.assertFalse(roster.exists())
            remote.main(
                [
                    "--legacy-grpo",
                    "more",
                    "--updates",
                    "2",
                    "--from-run",
                    "runs/pilot",
                    "--seed",
                    "45",
                ]
            )
            for step, path in enumerate((Path("runs/pilot"), Path("runs/more")), 1):
                row = json.loads((path / "metrics.jsonl").read_text())
                self.assertEqual((row["start"], row["updates"]), (step - 1, step))
                bots = torch.load(path / "optimizers.pt", weights_only=True)
                for optimizer in bots:
                    first_param = next(iter(optimizer["state"].values()))
                    self.assertEqual(first_param["step"].item(), step * 2)
                self.assertEqual(
                    (path / "best.pt").read_bytes(),
                    (path / "round-1/15.pt").read_bytes(),
                )
            expected = bytes([15]) + b"".join(
                encode(path / "round-1" / f"{i}.pt") for i in range(16)
            )
            self.assertFalse(roster.exists())
            remote.main(
                ["--legacy-grpo", "screen", "--experiment", "--from-run", "runs/more"]
            )
            learn.spawn.assert_called_with(200, 44, unittest.mock.ANY, True)
            row = json.loads(Path("runs/screen/metrics.jsonl").read_text())
            self.assertEqual(row["updates"], 3)
            self.assertTrue(row["experiment"])
            self.assertFalse(roster.exists())
            export(path)
            self.assertEqual(roster.read_bytes(), expected)
            export(path, "test-2")
            self.assertEqual(Path("web/rosters/test-2.bin").read_bytes(), expected)
            replacement = path / "round-1/0.pt"
            export(path, "direct", champion=replacement)
            weights = encode(replacement)
            self.assertEqual(
                Path("web/rosters/direct.bin").read_bytes(),
                expected[: -len(weights)] + weights,
            )
            self.assertEqual(roster.read_bytes(), expected)
            (path / "round-1/0.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                export(path)
            self.assertEqual(roster.read_bytes(), expected)

    def test_default_budget(self):
        from training import remote

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(None),
            patch.object(remote, "app"),
            patch.object(remote, "learn") as learn,
            patch.object(remote, "export") as export,
            chdir(tmp),
        ):
            result = {
                "metrics.jsonl": b'{"scores":[1],"updates":200}',
                "round-1/0.pt": b"bot",
            }
            learn.spawn.return_value.get.return_value = result
            remote.main(["duel"])
            with patch("modal.FunctionCall.from_id") as recover:
                recover.return_value.get.return_value = result
                remote.main(["copy", "--recover", "fc-test", "--no-export"])
                recover.assert_called_once_with("fc-test")
                self.assertEqual(Path("runs/copy/best.pt").read_bytes(), b"bot")
            learn.spawn.assert_called_once_with(None, 72, None, league="experiment")
            remote.main(["trial", "--experiment", "--seed", "51"])
            learn.spawn.assert_called_with(None, 51, None, league="experiment")
            remote.main(["critic", "--pilot", "--critic", "variable"])
            learn.spawn.assert_called_with(
                None, 72, None, league="pilot", critic="variable"
            )
            export.assert_not_called()
            remote.main(["--legacy-grpo", "full", "--updates", "200"])
            learn.spawn.assert_called_with(200, 44, None, False)
            export.assert_called_once_with(Path("runs/full"))
