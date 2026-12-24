import copy
import unittest

import numpy as np
import torch
from torchrl.objectives.llm import GRPOLoss

from training.arena import Arena
from training.policy import Policy
from training.train import GROUP, advantages, make_rollout, optimize, sample


class TrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_both_sides_can_win_and_terminal_games_freeze(self):
        with Arena([11, 11, 12, 12]) as arena:
            obs = arena.step()
            for _ in range(40):
                actions = torch.tensor([4, 0, 2, 3, 3], dtype=torch.uint8).repeat(2, 4, 1)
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
