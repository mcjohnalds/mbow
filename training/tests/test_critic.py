import unittest
from unittest.mock import patch

import torch

from training.arena import Arena, outcome, successors
from training.critic import Critic
from training.policy import FEATURES, HEADS
from training.selfplay import trace


class CriticTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        torch.set_num_threads(2)

    def test_terminal_points_ignore_health_margin(self):
        states = torch.zeros(5, 2, FEATURES)
        states[:, :, 6] = torch.tensor([[1, 0], [0.1, 0], [0, 0.2], [1, 0.1], [0, 0]])
        torch.testing.assert_close(
            outcome(states), torch.tensor([1.0, 1.0, 0.0, 0.5, 0.5])
        )

    def test_one_decision_branches_match_both_observations(self):
        seeds = [11, 12]
        tape = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 12, 2, 1)
        ticks = torch.tensor([[0, 7, 7], [1, 6, 11]])
        for side in range(2):
            states = successors(seeds, tape, side, ticks)
            for i, seed in enumerate(seeds):
                for j, t in enumerate(ticks[i].tolist()):
                    with Arena([seed]) as arena:
                        for pair in tape[i, :t]:
                            arena.step(pair[:, None])
                        shot = tape[i, t].clone()
                        shot[side, 2] = 2
                        obs = arena.step(shot[:, None])
                    expected = obs[[side, 1 - side], 0]
                    torch.testing.assert_close(
                        states[i, j, sum(HEADS[:2]) + 2], expected
                    )
        with self.assertRaises(ValueError):
            successors(seeds, tape, 0, ticks.flip(1))

    def test_delayed_branches_change_only_one_decision(self):
        tape = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(1, 12, 2, 1)
        ticks = torch.tensor([[7, 7]])
        ends = torch.tensor([[8, 12]])
        states = successors([11], tape, 0, ticks, ends)
        with Arena([11]) as arena:
            for t, pair in enumerate(tape[0]):
                action = pair.clone()
                if t == 7:
                    action[0, 2] = 1
                obs = arena.step(action[:, None])
                if t in (7, 11):
                    expected = states[0, int(t == 11), sum(HEADS[:2]) + 1]
                    torch.testing.assert_close(expected, obs[:, 0])
        with self.assertRaises(ValueError):
            successors([11], tape, 0, ticks, ends + 1)

    def test_replay_uses_exact_points_at_terminal_and_time_limit(self):
        critic = Critic("cpu", "one-step")
        states = torch.zeros(1, 16, sum(HEADS), 2, FEATURES)
        states[..., 6] = 1
        states[:, :, 0, 0, 6] = 0
        states[:, :, 1, 1, 6] = 0
        frames = torch.zeros(1, 1, 4, FEATURES)
        live = torch.ones(1, 1, dtype=torch.bool)
        with (
            patch("training.critic.successors", return_value=states),
            patch.object(
                critic, "values", return_value=torch.full(states.shape[:3], 0.75)
            ),
        ):
            for limit, value in [(1, 0.5), (2, 0.75)]:
                with patch("training.critic.STEPS", limit):
                    _, scores = critic.replay([11], None, 0, frames, live)
                self.assertEqual(scores[0, 0, :3].tolist(), [0, 1, value])

    def test_critic_learns_from_results_and_gives_opposite_credit(self):
        critic = Critic("cpu", "variable")
        initial = critic.net[0].weight.detach().clone()

        def predict(frames):
            actions = torch.tensor([4, 0, 0, 3, 4]).repeat(len(frames), 1)
            actions[:2, 2] = (frames[:2, -1, 7] == 1).long()
            return actions.byte(), torch.zeros_like(actions).float()

        frames, actions, _, gain, live = trace(predict, [11, 12], 4, 64, "cpu", critic)
        self.assertEqual(critic.metrics[0]["decisive"], 2)
        self.assertFalse(torch.equal(initial, critic.net[0].weight))
        self.assertTrue((gain[:2, 0] > 0).all())
        torch.testing.assert_close(gain[:2], -gain[2:])
        self.assertFalse(gain[~live].any())
        pairs = frames[:, :, -1].unflatten(0, (2, 2)).movedim(0, 2)
        values = critic.values(pairs)
        torch.testing.assert_close(values, 1 - critic.values(pairs.flip(-2)))
        self.assertTrue((values[:, -1] > 0.5).all())
        tape = actions.unflatten(0, (2, -1)).movedim(0, 2)
        sampled, scores = critic.replay([11, 12], tape, 0, frames[:2], live[:2])
        self.assertEqual(sampled.shape, (32, 4, FEATURES))
        self.assertEqual(scores.shape, (32, len(HEADS), max(HEADS)))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
