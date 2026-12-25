import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import parameters_to_vector

from training.evolution import (
    Matches,
    centered_ranks,
    distance,
    evolve,
    select_elites,
    train,
)
from training.policy import HISTORY, Policy


class EvolutionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)
        self.addCleanup(
            torch.backends.mha.set_fastpath_enabled, torch.backends.mha.get_fastpath_enabled()
        )
        torch.backends.mha.set_fastpath_enabled(False)
        self.enterContext(sdpa_kernel(SDPBackend.MATH))
        self.enterContext(torch.no_grad())

    def test_mean_of_pointwise_distances_and_elites(self):
        paths = torch.tensor(
            [[[0.0, 0.0], [0.0, 0.0]], [[3.0, 4.0], [0.0, 0.0]], [[3.0, 3.0], [0.0, 0.0]]]
        )
        self.assertEqual(float(distance(paths, paths)[0, 1]), 2.5)
        self.assertEqual(select_elites(paths, torch.tensor([0.8, 0.1, 0.7]), 2), [0, 2])
        scores = torch.tensor([0.0, 0.2, 0.2, 1.0])
        torch.testing.assert_close(centered_ranks(scores), torch.tensor([-0.5, 0.0, 0.0, 0.5]))

    def test_batched_decisions_match_each_policy_on_both_sides(self):
        bots = [Policy().eval() for _ in range(5)]
        weights = torch.stack([parameters_to_vector(p.parameters()) for p in bots])
        games = Matches(Policy().eval(), 3, 2, 2)
        games.actors.copy_(weights[:3])
        games.rivals.copy_(weights[3:])
        frames = torch.randn(2, 24, HISTORY, 32)
        noise = torch.randn(2, 2, 1, 2, 2, 5, 9) * 0.1
        actions = games.decide(frames, noise)
        for role in range(2):
            for i in range(24):
                side, actor, opponent = i // 12, (i // 4) % 3, (i // 2) % 2
                bot = bots[actor if role == 0 else 3 + opponent]
                logits = bot(frames[role, i : i + 1])[0]
                expected = (logits - noise[role, side, 0, opponent, i % 2]).argmax(-1)
                torch.testing.assert_close(actions[role, i], expected.byte())

    @patch("training.evolution.STEPS", 12)
    def test_shared_rollouts(self):
        actors = torch.stack([parameters_to_vector(Policy().parameters()) for _ in range(2)])
        matches = Matches(Policy().eval(), 4, 2, 2)
        _, paths = matches(actors.repeat(2, 1), actors, 35, trace=True)
        torch.testing.assert_close(paths[:2], paths[2:])
        self.assertGreater(float(distance(paths, paths)[0, 1]), 0.0)

    def test_exploration_ignores_wins_and_exploitation_improves_them(self):
        def matches(actors, rivals, seed, trace=False):
            return -actors[:, 0], actors[:, None]

        rng = np.random.default_rng(94)
        start = torch.ones(1)
        rivals = torch.zeros(4, 1)
        matches.n = 21
        novel = evolve(start, rivals, matches, 5, rng, explore=True)
        matches.n = 16
        stronger = evolve(start, rivals, matches, 5, rng)
        self.assertGreater(novel[-1].item(), 1)
        self.assertLess(stronger[-1].item(), 1)
        self.assertEqual(start.item(), 1)
        self.assertEqual(rivals.count_nonzero(), 0)

    def test_plateau_stops_evolution_and_retains_the_best_checkpoint(self):
        draw = {"bot": {"wins": 0, "losses": 0, "draws": 1}}
        with (
            TemporaryDirectory() as tmp,
            patch("training.evolution.SIZE", 3),
            patch("training.evolution.STEPS", 1),
            patch("training.evolution.validate", return_value=(draw, 0.5)),
            redirect_stdout(None),
        ):
            path = Path(tmp) / "pool"
            train(path, 12, 1, 44, "cpu", patience=2)
            rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["stale"] for r in rows], [0, 1, 2])
            self.assertEqual(torch.load(path / "best.pt", weights_only=True)["update"], 1)
            self.assertEqual(torch.load(path / "elite-0.pt", weights_only=True)["update"], 3)
