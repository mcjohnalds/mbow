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

from training.arena import Arena
from training.policy import Policy
from training.train import (
    GROUP,
    advantages,
    history_for_update,
    make_rollout,
    optimize,
    sample,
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

    def test_group_normalization_and_shared_opponent_noise(self):
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
        torch.testing.assert_close(
            advantages(rewards, 3), torch.tensor([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        )
        action = sample(torch.zeros(6, 5, 9), 3)
        torch.testing.assert_close(action, action[::3].repeat_interleave(3, dim=0))

    def test_history_curriculum(self):
        policy = Policy().eval()
        frames = torch.randn(3, 34, 32)
        for update, length in (
            (1, 4),
            (200, 4),
            (201, 8),
            (325, 8),
            (326, 16),
            (475, 16),
            (476, 34),
            (600, 34),
        ):
            policy.history = history_for_update(update)
            self.assertEqual(policy.history, length)
            tokens = policy.embed(frames[:, -length:]) + policy.position[-length:]
            last = policy.encoder(tokens)[:, -1]
            expected = policy.output(last).view(3, 5, 9) + policy.bias
            torch.testing.assert_close(policy(frames), expected)

    def test_grpo_changes_only_the_learner(self):
        policy = Policy(history=34).eval()
        opponent = copy.deepcopy(policy)
        opponent.history = 4
        before = policy.output.weight.detach().clone()
        play = make_rollout(policy, opponent, GROUP)
        data, valid = play(np.arange(1, 3).repeat(GROUP), 1, steps=80)
        self.assertEqual(data["frames"].shape[-2:], (34, 32))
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
            play.return_value = torch.ones(2, 3 * 3 * 16, 32)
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

        def local(updates, seed, previous):
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "run"
                source = None
                if previous:
                    source = Path(tmp) / "source"
                    remote.write(source, previous)
                train(path, updates, seed, source)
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
            remote.main(["pilot", "--updates", "1", "--no-export"])
            roster = public / "bots.bin"
            self.assertFalse(roster.exists())
            remote.main(
                ["more", "--updates", "2", "--from-run", "runs/pilot", "--seed", "45"]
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
            export(path)
            self.assertEqual(roster.read_bytes(), expected)
            export(path, "test-2")
            self.assertEqual(Path("web/rosters/test-2.bin").read_bytes(), expected)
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
                "metrics.jsonl": b'{"scores":[1],"updates":2}',
                "round-1/0.pt": b"bot",
            }
            learn.spawn.return_value.get.return_value = result
            remote.main(["duel"])
            with patch("modal.FunctionCall.from_id") as recover:
                recover.return_value.get.return_value = result
                remote.main(["copy", "--recover", "fc-test", "--no-export"])
                recover.assert_called_once_with("fc-test")
                self.assertEqual(Path("runs/copy/best.pt").read_bytes(), b"bot")
            learn.spawn.assert_called_once_with(2, 44, None)
            export.assert_not_called()
            result["metrics.jsonl"] = b'{"scores":[1],"updates":200}'
            remote.main(["full", "--updates", "200"])
            learn.spawn.assert_called_with(200, 44, None)
            export.assert_called_once_with(Path("runs/full"))
