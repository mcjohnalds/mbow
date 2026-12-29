import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from training.arena import Arena, alternatives
from training.evaluate import summarize
from training.policy import FEATURES, HEADS, Policy
from training.train import evaluate, live_slots, make_rollout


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
        from training.policy import Regret, load

        bot = Policy().eval()
        x = torch.randn(32, 4, FEATURES)
        before = bot(x)
        net = Regret(20)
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

    def test_replay_loss_reduces_costly_choices_and_leaves_ties_alone(self):
        from training.interleave import objective

        logits = torch.zeros(2, 3, requires_grad=True)
        prior = logits.detach().softmax(-1)
        cost = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        objective(logits, prior, cost).backward()
        self.assertGreater(logits.grad[0, 1], 0)
        self.assertTrue((logits.grad[0, [0, 2]] < 0).all())
        torch.testing.assert_close(logits.grad[1], torch.zeros(3))

    def test_self_play_shares_delayed_credit_and_terminal_score(self):
        from training.arena import score
        from training.selfplay import returns

        health = torch.tensor([[1.0, 1.0, 0.75, 0.75], [1.0, 1.0, 1.0, 0.0]])
        margin = score(health, health.flip(0))
        first = torch.tensor([0.375, 0.75, 2.0])
        torch.testing.assert_close(returns(margin, 0.5), torch.stack([first, -first]))

    def test_trace_credits_both_players_until_terminal(self):
        from training.selfplay import log_probs, trace

        policy = Policy().eval()

        def predict(frames):
            actions = torch.tensor([4, 0, 0, 3, 4]).repeat(len(frames), 1)
            actions[0, 2] = (frames[0, -1, 7] == 1).long()
            return actions.byte(), log_probs(policy(frames), actions)

        frames, actions, old, advantage, live = trace(predict, [11], 4, 64, "cpu")
        self.assertFalse(live.all())
        self.assertTrue((frames[live][:, -1, [6, 17]] > 0).all())
        torch.testing.assert_close(
            log_probs(policy(frames[live]), actions[live].long()), old[live]
        )
        self.assertTrue((advantage[0, live[0]] > 0).all())
        torch.testing.assert_close(advantage[0], -advantage[1])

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

    def test_checkpoint_history_lengths(self):
        policy = Policy().eval()
        frames = torch.randn(3, 34, FEATURES)
        for length in (4, 8, 16, 34):
            policy.history = length
            tokens = policy.embed(frames[:, -length:]) + policy.position[-length:]
            last = policy.encoder(tokens)[:, -1]
            expected = policy.output(last).view(3, 5, 9) + policy.bias
            torch.testing.assert_close(policy(frames), expected)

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
        play = make_rollout(policy, policy)
        seeds = np.arange(8)
        slots = torch.tensor([6, 3, 0, 7])

        def actions():
            torch.manual_seed(7)
            with patch.object(
                Arena, "step", autospec=True, side_effect=Arena.step
            ) as step:
                play(seeds, 0, steps=1)
            return step.call_args.args[1][:, slots]

        full = actions()
        with patch("training.train.live_slots", return_value=slots):
            torch.testing.assert_close(actions(), full)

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

    def test_release_and_preview_export(self):
        from training.export import encode, export
        from training.league import checkpoint

        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(None):
            roster = Path("web/public/bots.bin")
            roster.parent.mkdir(parents=True)
            path = Path("runs/test")
            folder = path / "round-1"
            folder.mkdir(parents=True)
            metrics = {"round": 1, "scores": list(range(16))}
            (path / "metrics.jsonl").write_text(json.dumps(metrics))
            for i in range(16):
                (folder / f"{i}.pt").write_bytes(checkpoint(Policy()))
            expected = bytes([15]) + b"".join(
                encode(path / "round-1" / f"{i}.pt") for i in range(16)
            )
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
                remote.main(["copy", "--recover", "fc-test"])
                recover.assert_called_once_with("fc-test")
                self.assertEqual(Path("runs/copy/best.pt").read_bytes(), b"bot")
            learn.spawn.assert_called_once_with(72, False, False)
            remote.main(["trial", "--experiment", "--seed", "51"])
            learn.spawn.assert_called_with(51, False, False)
            remote.main(["critic", "--pilot", "--critic", "variable"])
            learn.spawn.assert_called_with(72, True, True)
            self.assertFalse(Path("web").exists())
