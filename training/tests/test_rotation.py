import io
import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from training import rotation
from training.arena import Arena
from training.export import encode, export
from training.policy import Policy, load


class RotationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.addCleanup(
            torch.backends.mha.set_fastpath_enabled,
            torch.backends.mha.get_fastpath_enabled(),
        )
        torch.backends.mha.set_fastpath_enabled(False)
        self.enterContext(rotation.sdpa_kernel(rotation.SDPBackend.MATH))

    def test_short_pilot_and_fair_rotation(self):
        args = rotation.parse_args(["pilot"])
        self.assertEqual((args.updates, args.groups), (50, 16))
        queue = list(range(16))
        previous = set()
        seen = set()
        for champion in [0, 6, 10, 13, 14]:
            chosen = set(rotation.rotate(queue, champion))
            self.assertEqual(len(chosen), 4)
            self.assertNotIn(champion, chosen)
            self.assertFalse(previous & chosen)
            seen.update(chosen)
            previous = chosen
        self.assertEqual(seen, set(range(16)))

    def test_training_exports_the_final_tournament_in_bot_order(self):
        with (
            TemporaryDirectory() as temp,
            chdir(temp),
            redirect_stdout(io.StringIO()),
            patch.object(rotation, "app"),
            patch.object(rotation, "learn") as learn,
        ):
            roster = Path("web/public/bots.bin")
            roster.parent.mkdir(parents=True)
            scores = [0.1] * 16
            scores[7], scores[12], scores[4] = 0.7, 0.6, 0.6
            bots = [rotation.checkpoint(Policy(), 50) for _ in scores]
            learn.remote.return_value = [
                (
                    {"round": 1, "winner": 0, "scores": sorted(scores, reverse=True)},
                    bots[::-1],
                    b"",
                ),
                ({"round": 2, "winner": 7, "scores": scores}, bots, b""),
            ]
            rotation.main(["pilot"])
            expected = bytes([7, 4, 12]) + b"".join(
                encode(io.BytesIO(bot)) for bot in bots
            )
            self.assertEqual(roster.read_bytes(), expected)
            self.assertEqual(Path("runs/pilot/best.pt").read_bytes(), bots[7])
            export("runs/pilot/best.pt")
            self.assertEqual(roster.read_bytes(), expected)

            roster.write_bytes(b"existing")
            rotation.main(["experiment", "--no-export"])
            self.assertEqual(roster.read_bytes(), b"existing")
            Path("runs/pilot/round-2/15.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                export("runs/pilot")
            self.assertEqual(roster.read_bytes(), b"existing")

    def test_contrastive_uses_only_other_half_as_references(self):
        vectors = torch.eye(4)[:, None].repeat(1, 8, 1)
        reward, accuracy = rotation.contrastive(vectors)
        self.assertEqual(accuracy.item(), 1)
        self.assertTrue((reward > -0.001).all())
        vectors[1, 0] = vectors[0, 0]
        varied, _ = rotation.contrastive(vectors)
        self.assertLess(varied[1, 0], -10)
        torch.testing.assert_close(varied[:, 1:4], reward[:, 1:4])
        _, chance = rotation.contrastive(torch.ones_like(vectors))
        self.assertEqual(chance.item(), 0.25)

    def test_latest_launch_is_in_shooter_coordinates_and_persists(self):
        with Arena([44]) as arena:
            action = torch.tensor([4, 0, 0, 3, 4], dtype=torch.uint8).repeat(2, 1, 1)
            self.assertEqual(arena.trajectory_frame(0)[0, 8], -1)
            for _ in range(7):
                arena.step(action)
            self.assertEqual(arena.trajectory_frame(1)[0, 3], 1)
            action[1, 0, 2] = 2
            arena.step(action)
            first = arena.trajectory_frame(1)[0]
            self.assertEqual(first[3], 0)
            self.assertLess(first[7], -0.9)
            self.assertAlmostEqual(first[8].item(), 0.1)
            self.assertEqual(first[17], -1)
            self.assertEqual(arena.trajectory_frame(0)[0, 16], -first[7])
            for _ in range(6):
                arena.step(action)
            later = arena.trajectory_frame(1)[0]
            torch.testing.assert_close(later[5:8], first[5:8])
            self.assertAlmostEqual(later[8].item(), 1)
            self.assertLess(later[13], 1)

    def test_encoder_ignores_padding_and_all_action_heads(self):
        play = rotation.make_rollout(Policy().eval(), Policy().eval(), 2)
        data, _ = play([1, 1, 2, 2], 0, steps=3, sequences=True)
        data["valid"][:, -1] = False
        encoder = rotation.TrajectoryEncoder()
        original = encoder(data)
        data["trajectory"][:, -1] = 10
        data["frames"].fill_(10)
        data["actions"].fill_(4)
        torch.testing.assert_close(encoder(data), original)
        self.assertTrue(torch.isfinite(original).all())

    def test_per_duel_rewards_enter_grpo_before_normalization(self):
        torch.manual_seed(42)
        n = rotation.GROUP
        play = rotation.make_rollout(Policy().eval(), Policy().eval(), n)
        batch = play([1] * n + [2] * n, 0, steps=3, sequences=True)
        batch[0]["valid"][0, 2] = False
        bonus = torch.arange(2 * n).float()
        data = rotation.training_data(batch, bonus, 1)
        expected = rotation.advantages(bonus, n).repeat_interleave(3)
        torch.testing.assert_close(
            data["advantage"].flatten(), torch.cat([expected[:2], expected[3:]])
        )
        self.assertEqual(
            rotation.training_data(batch, bonus, 0)["advantage"].abs().sum(), 0
        )

    def test_encoder_trains_without_policy_gradients(self):
        encoder = rotation.TrajectoryEncoder()
        original = encoder.output.weight.detach().clone()
        optimizer = torch.optim.AdamW(encoder.parameters())
        play = rotation.make_rollout(Policy().eval(), Policy().eval(), 2)
        batches = [play([1, 1, 2, 2], 0, steps=17, sequences=True) for _ in range(3)]
        batches[0][0]["valid"][0, 6:] = False
        reward, _ = rotation.train_encoder(encoder, optimizer, batches)
        self.assertEqual(reward.shape, (3, 4))
        self.assertTrue(torch.isfinite(reward).all())
        self.assertFalse(reward.requires_grad)
        self.assertFalse(torch.equal(original, encoder.output.weight))

    def test_round_robin_excludes_self_and_uses_both_sides(self):
        bots = [Policy(), Policy()]
        matches = rotation.Matches(bots[0], 2, 2, 1)
        points = torch.tensor([[1.0, 1.0], [0.5, 0.0]])
        with patch.object(rotation.Matches, "__call__", return_value=(points, None)):
            scores = rotation.measure(matches, bots, 44)
        self.assertEqual(scores, [0.75, 0.25])

    def test_roles_and_snapshots_until_all_exploiters_finish(self):
        seen = []

        def rollout(policy, opponent, group):
            def play(*args, **kwargs):
                seen.append(opponent.pair[0].output.weight.clone())
                return {"frames": torch.zeros(1, 4, 32)}, {}

            return play

        def optimize(objective, *args):
            with torch.no_grad():
                next(objective.parameters()).add_(1)

        def measure(matches, bots, seed):
            return [0, 1] + [0] * 14

        with (
            patch.object(rotation, "make_rollout", side_effect=rollout),
            patch.object(rotation, "measure", side_effect=measure),
            patch.object(
                rotation,
                "train_encoder",
                return_value=(torch.zeros(16), torch.tensor(0.0)),
            ),
            patch.object(rotation, "training_data", return_value=None),
            patch.object(rotation, "EVAL_INTERVAL", 1),
            patch.object(rotation, "optimize", side_effect=optimize),
            patch.object(
                rotation,
                "validate",
                side_effect=[
                    ({}, score)
                    for score in [0.6, 0.6, 0.6, 0.5, 0.5, 0.7, 0.5, 0.5, 0.5, 0.5, 0.4]
                ],
            ),
        ):
            (a, first, _), (b, second, _) = list(rotation.run(3, 2, 44, 1, "cpu"))
        self.assertEqual(a["update"], 2)
        self.assertEqual(a["exploiters"][4], [0.5, 0.5])
        self.assertEqual(a["unfinished"], [])
        self.assertEqual(b["champion"], 1)
        self.assertEqual(b["unfinished"], [0, 5, 6, 7])
        self.assertEqual(b["stale"], 1)
        self.assertTrue(all(torch.equal(seen[1], seen[j]) for j in [2, 3, 4, 20]))
        self.assertFalse(torch.equal(seen[1], seen[17]))
        initial = load(io.BytesIO(first[1]))
        torch.testing.assert_close(seen[37], initial.output.weight)
        final = load(io.BytesIO(second[1]))
        torch.testing.assert_close(final.position, initial.position + 1)

    def test_continue_from_last_tournament(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(rotation, "SIZE", 10),
            patch.object(rotation, "validate", return_value=({}, 0.5)),
            patch.object(rotation, "optimize"),
            patch.object(rotation, "measure", return_value=[0, 1] + [0] * 8),
        ):
            path = Path(temp)
            folder = path / "round-1"
            folder.mkdir()
            row = {"round": 1, "update": 50, "winner": 6, "champion": 0, "stale": 1}
            row.update(
                layers=1,
                normalized=False,
                queue=[0] + list(range(5, 10)) + [1, 2, 3, 4],
            )
            (path / "metrics.jsonl").write_text(json.dumps(row))
            bots = [Policy() for _ in range(10)]
            encoder = rotation.TrajectoryEncoder(1, False)
            for i, bot in enumerate(bots):
                (folder / f"{i}.pt").write_bytes(rotation.checkpoint(bot, 50))
            (folder / "encoder.pt").write_bytes(rotation.checkpoint(encoder, 50))
            initial = rotation.read_population(path)
            with patch.object(
                rotation,
                "train_encoder",
                return_value=(torch.zeros(10, 16), torch.tensor(0.0)),
            ):
                [(next_row, population, encoded)] = list(
                    rotation.run(
                        51,
                        2,
                        45,
                        4,
                        "cpu",
                        initial=initial,
                        layers=row["layers"],
                        normalize=row["normalized"],
                    )
                )
            self.assertEqual(next_row["round"], 2)
            self.assertEqual(next_row["update"], 51)
            self.assertEqual(next_row["stale"], 2)
            self.assertEqual(next_row["champion"], 6)
            self.assertEqual(list(next_row["exploiters"]), [0, 5, 7, 8])
            for bot, blob in zip(bots, population, strict=True):
                torch.testing.assert_close(
                    load(io.BytesIO(blob)).state_dict(), bot.state_dict()
                )
            torch.testing.assert_close(
                torch.load(io.BytesIO(encoded), weights_only=True)["policy"],
                encoder.state_dict(),
            )

    def test_population_plateau_stops_before_budget(self):
        with (
            patch.object(rotation, "SIZE", 6),
            patch.object(rotation, "EVAL_INTERVAL", 1),
            patch.object(
                rotation, "validate", side_effect=[({}, 0.6)] * 4 + [({}, 0.5)]
            ),
        ):
            [(row, bots, _)] = list(rotation.run(5, 2, 44, 1, "cpu"))
        self.assertEqual(row["update"], 1)
        self.assertEqual(row["stale"], 1)
        self.assertAlmostEqual(sum(row["scores"]), 3, places=5)
        self.assertEqual(len(bots), 6)
