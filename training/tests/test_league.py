import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from training import league, remote
from training.policy import Policy, load
from training.selfplay import log_probs
from training.train import Population, sample


class LeagueTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_rotated_opponents_keep_actions_and_probabilities_on_the_right_side(self):
        bots = [Policy().eval() for _ in range(3)]
        for i, bot in enumerate(bots):
            with torch.no_grad():
                bot.output.bias[i] = 100
        order = league.seats(3, 4, 1, "cpu")
        self.assertEqual(order.flatten().sort().values.tolist(), list(range(24)))
        self.assertTrue((order[:, :4] != order[:, 4:] - 12).all())
        with patch("training.train.SIZE", 3), sdpa_kernel(SDPBackend.MATH):
            population = Population(bots)

            def predict(frames):
                logits = population(frames)
                actions = sample(logits)
                return actions.byte(), log_probs(logits, actions)

            frames, actions, old, gain, live = league.collect_games(
                predict, np.arange(12) + 1, 4, 16, order
            )
            for i, bot in enumerate(bots):
                rows = order[i]
                self.assertTrue((actions[rows, :, 0] == i).all())
                expected = log_probs(
                    bot(frames[rows].flatten(0, 1)), actions[rows].flatten(0, 1).long()
                )
                torch.testing.assert_close(old[rows].flatten(0, 1), expected)
            torch.testing.assert_close(gain[:12], -gain[12:])
            torch.testing.assert_close(live[:12], live[12:])

    def test_joint_policy_update_ignores_finished_steps_and_updates_every_bot(self):
        bots = [Policy().eval() for _ in range(3)]
        with patch("training.train.SIZE", 3), sdpa_kernel(SDPBackend.MATH):
            model = Population(bots)
            opt = torch.optim.AdamW(model.params.values(), lr=0.001, weight_decay=0)
            order = league.seats(3, 1, 1, "cpu")
            frames = torch.randn(6, 2, 4, model.model.embed.in_features)
            actions = torch.zeros(6, 2, 5, dtype=torch.uint8)
            old = torch.zeros_like(actions, dtype=torch.float32)
            for i, bot in enumerate(bots):
                actions[order[i], 0, 0] = i
                old[order[i], 0] = log_probs(
                    bot(frames[order[i], 0]), actions[order[i], 0].long()
                ).detach()
            gain = torch.ones(6, 2)
            live = torch.tensor([[True, False]]).repeat(6, 1)
            actions[:, 1] = 255
            league.update(model, opt, (frames, actions, old, gain, live), order, 1, 16)
            bias = model.params["output.bias"][:, :3]
            torch.testing.assert_close(bias.argmax(1), torch.arange(3))

    def test_references_freeze_and_repeat_the_top_quarter(self):
        bots = [Policy().eval() for _ in range(8)]
        with torch.no_grad():
            for i, bot in enumerate(bots):
                bot.output.bias.fill_(i)
            refs = league.replay_references(bots, [2, 8, 1, 3, 5, 6, 9, 4])
            bots[6].output.bias.zero_()
        self.assertEqual(refs.params["output.bias"][:, 0].tolist(), [6, 1] * 4)

    def test_pilot_trains_and_exports_only_to_run_directory(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(None),
            patch("training.train.SIZE", 3),
            patch("training.interleave.SIZE", 3),
            patch("training.league.SIZE", 3),
            patch("training.interleave.tournament", return_value=[0.4, 0.8, 0.3]),
            patch.object(remote, "app"),
            patch.object(remote, "learn") as learn,
            patch.object(remote, "export") as export,
            sdpa_kernel(SDPBackend.MATH),
        ):
            result = league.train_league(43, True, "cpu")
            learn.spawn.return_value = Mock(get=lambda: result)
            with chdir(tmp):
                remote.main(["trial", "--pilot", "--seed", "43"])
            learn.spawn.assert_called_once_with(None, 43, None, league="pilot")
            export.assert_not_called()
            root = Path(tmp) / "runs/trial"
            metrics = json.loads((root / "metrics.jsonl").read_text())
            self.assertEqual((metrics["updates"], metrics["replay_rounds"]), (2, 1))
            self.assertTrue(metrics["experiment"])
            self.assertEqual(
                (root / "round-1/1.pt").read_bytes(), (root / "best.pt").read_bytes()
            )
            for i in range(3):
                bot = load(root / f"round-1/{i}.pt")
                self.assertTrue(all(torch.isfinite(w).all() for w in bot.parameters()))
