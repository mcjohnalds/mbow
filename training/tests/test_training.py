import copy
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torchrl.objectives.llm import GRPOLoss

from training.arena import Arena
from training.policy import Policy, load
from training.train import (
    GROUP,
    advantages,
    evaluate,
    make_rollout,
    optimize,
    sample,
    train,
    validate,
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
                actions = torch.tensor([4, 0, 2, 3, 4], dtype=torch.uint8).repeat(2, 4, 1)
                for side in range(2):
                    actions[side, side::2, 2] = obs[side, side::2, 7] == 1
                obs = arena.step(actions)
                torch.testing.assert_close(obs[:, :, 6], obs.flip(0)[:, :, 17])
            self.assertEqual(obs[:, :, 6].tolist(), [[1, 0, 1, 0], [0, 1, 0, 1]])
            torch.testing.assert_close(arena.step(actions), obs)

    def test_group_normalization_and_shared_opponent_noise(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
        torch.testing.assert_close(
            advantages(rewards, 3), torch.tensor([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        )
        action = sample(torch.zeros(6, 5, 9), 3)
        torch.testing.assert_close(action, action[::3].repeat_interleave(3, dim=0))

    def test_validation_repeats_without_changing_training_randomness(self):
        policy = Policy().eval()
        opponents = {"old": Policy(local=False).eval()}
        state = torch.get_rng_state()
        first = validate(policy, opponents)
        torch.testing.assert_close(torch.get_rng_state(), state)
        torch.rand(10)
        self.assertEqual(validate(policy, opponents), first)

    def test_four_checks_without_improvement_keep_the_best_checkpoint(self):
        loss = {"bot": {"wins": 0, "losses": 1, "draws": 0}}
        draw = {"bot": {"wins": 0, "losses": 0, "draws": 1}}
        with (
            TemporaryDirectory() as tmp,
            patch("training.train.make_rollout", return_value=lambda *_: ([], {})),
            patch("training.train.optimize", return_value=0),
            patch(
                "training.train.evaluate", side_effect=[loss, loss, draw, draw, loss, draw, loss]
            ),
            redirect_stdout(None),
        ):
            path = Path(tmp) / "run"
            train(path, 2000, 1, 42, "cpu", {"bot": Policy()})
            rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            checks = [row for row in rows if "eval" in row]
            self.assertEqual([r["update"] for r in checks], list(range(25, 176, 25)))
            self.assertEqual(checks[2]["score"], 0.5)
            self.assertEqual(rows[-1]["update"], 175)
            self.assertEqual(torch.load(path / "best.pt", weights_only=True)["update"], 75)
            self.assertTrue((path / "policy-175.pt").exists())

    def test_improving_run_continues_past_400_until_configured_limit(self):
        with (
            TemporaryDirectory() as tmp,
            patch("training.train.make_rollout", return_value=lambda *_: ([], {})),
            patch("training.train.optimize", return_value=0),
            patch("training.train.validate", side_effect=[({}, i / 20) for i in range(18)]),
            redirect_stdout(None),
        ):
            path = Path(tmp) / "run"
            train(path, 431, 1, 42, "cpu", {"bot": Policy()})
            self.assertEqual(torch.load(path / "best.pt", weights_only=True)["update"], 431)

    def test_training_exports_a_playable_checkpoint(self):
        with TemporaryDirectory() as tmp, redirect_stdout(None):
            path = Path(tmp) / "run"
            train(path, 2, 1, 44, "cpu", {"ref": Policy().eval()})
            policy = load(path / "policy.pt")
            self.assertTrue(policy.local)
            opponents = {"old": Policy(local=False).eval()}
            record = evaluate(policy, opponents, count=4)["old"]
            self.assertEqual(sum(record.values()), 8)

    def test_grpo_starts_from_a_copy_of_an_evolved_opponent(self):
        elite = Policy().eval()
        with (
            TemporaryDirectory() as tmp,
            patch("training.train.make_rollout", return_value=lambda *_: ([], {})) as rollout,
            patch("training.train.optimize", return_value=0),
            patch("training.train.validate", return_value=({}, 0.5)),
            redirect_stdout(None),
        ):
            train(Path(tmp) / "run", 1, 1, 44, "cpu", {}, archive=[elite], initial=elite)
            learner = rollout.call_args.args[0]
            torch.testing.assert_close(learner.state_dict(), elite.state_dict())
            self.assertNotEqual(learner.output.weight.data_ptr(), elite.output.weight.data_ptr())

    def test_exploiter_fights_only_its_target_even_after_snapshot_updates(self):
        target = Policy().eval()
        with (
            TemporaryDirectory() as tmp,
            patch("training.train.make_rollout", return_value=lambda *_: ([], {})),
            patch("training.train.optimize", return_value=0),
            patch("training.train.validate", return_value=({}, 0.5)),
            patch("random.Random.choice", side_effect=lambda pool: pool[0]) as choose,
            redirect_stdout(None),
        ):
            path = Path(tmp) / "run"
            with self.assertRaises(ValueError):
                train(path, 1, 1, 44, "cpu", {}, self_play=False)
            train(path, 21, 1, 44, "cpu", {}, archive=[target], self_play=False)
            self.assertEqual(choose.call_count, 21)
            for call in choose.call_args_list:
                self.assertEqual(call.args[0], [target])

    def test_peer_training_samples_sources_and_sees_refreshed_opponents(self):
        original, first, second = Policy(), Policy(), Policy()
        peers = [first]
        seen = []

        def refresh():
            peers[0] = second

        def choose(options):
            if len(options) == 3:
                self.assertEqual([len(group) for group in options], [1, 80, 1])
                return options[2]
            seen.append(options[0])
            return options[0]

        with (
            TemporaryDirectory() as tmp,
            patch("training.train.EVAL_INTERVAL", 1),
            patch("training.train.make_rollout", return_value=lambda *_: ([], {})),
            patch("training.train.optimize", return_value=0),
            patch("training.train.validate", return_value=({}, 0.5)),
            patch("random.Random.choice", side_effect=choose),
            redirect_stdout(None),
        ):
            train(Path(tmp) / "run", 2, 1, 44, "cpu", {}, refresh, [original] * 80, peers=peers)
        self.assertEqual(seen, [first, second])

    def test_grpo_changes_only_the_learner(self):
        policy = Policy().eval()
        opponent = copy.deepcopy(policy)
        before = policy.output.weight.detach().clone()
        play = make_rollout(policy, opponent, GROUP)
        data, stats = play(np.arange(1, 9).repeat(GROUP), 1)
        self.assertEqual(stats["wins"] + stats["losses"] + stats["draws"], 64)
        self.assertTrue((data["frames"][:, -1, [6, 17]] > 0).all())
        self.assertTrue(data["mask"][:, 3].any())
        self.assertTrue((~data["mask"][:, 3]).any())
        objective = GRPOLoss(policy, masking_strategy="generic")
        objective.set_keys(action="actions", sample_log_prob="old")
        self.assertAlmostEqual(objective(data).kl_approx.item(), 0.0, places=5)
        optimize(objective, torch.optim.AdamW(policy.parameters(), weight_decay=0), data)
        self.assertFalse(torch.equal(before, policy.output.weight))
        self.assertTrue(torch.equal(before, opponent.output.weight))


class FromScratchTest(unittest.TestCase):
    def test_evolve_then_train_in_an_empty_directory(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from training import evolution
        from training.policy import load_archive

        self.addCleanup(
            torch.backends.mha.set_fastpath_enabled, torch.backends.mha.get_fastpath_enabled()
        )

        with (
            TemporaryDirectory() as tmp,
            patch.object(evolution, "SIZE", 3),
            patch.object(evolution, "STEPS", 4),
            sdpa_kernel(SDPBackend.MATH),
            redirect_stdout(None),
        ):
            archive = Path(tmp) / "opponents"
            run = Path(tmp) / "learner"
            evolution.train(archive, 1, 1, 44, "cpu")
            opponents = load_archive(archive, "cpu")
            self.assertEqual(len(opponents), 3)
            train(run, 2, 1, 44, "cpu", opponents, archive=opponents.values())
            self.assertTrue(load(run / "best.pt").local)
            self.assertTrue(load(run / "policy.pt").local)
            row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(set(row["eval"]), set(opponents))
