"""Check the diverse PPO window's goal-only and grouped feedback contracts."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

import numpy as np

from horizon_parkour import Resources
from horizon_parkour.research.route_policy import RUNWAY_LAYOUT


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour import course_bytes  # noqa: E402
from diverse_parkour_v2 import OPEN_FOUR, recipes  # noqa: E402
from diverse_ppo import DiverseVecEnv, full_route_batch, learning_potential  # noqa: E402
from diverse_splits import digest  # noqa: E402
from evaluate_diverse_ppo import aggregate, episode_key, sealed_v3, verify_results  # noqa: E402
from evaluate_campaign import derived_seed  # noqa: E402
from multicourse_policy import batch_for  # noqa: E402
from parkour_probe_cases import course_json  # noqa: E402


class DiversePPOTests(unittest.TestCase):
    def test_certified_goal_only_drill_uses_original_spawn_and_goal(self):
        resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        recipe = recipes()[OPEN_FOUR]
        raw = course_bytes(course_json(recipe.plan))
        with self.assertRaisesRegex(ValueError, "requires authored route.targets"):
            batch_for(raw, 1, resources, RUNWAY_LAYOUT)
        with closing(full_route_batch(raw, 1, resources, RUNWAY_LAYOUT)) as batch:
            self.assertEqual(batch.stage_count, 1)
            batch.reset(seed=42)
            for controls in recipe.actions:
                _, _, terminal, truncated, info = batch.step(np.asarray([(*controls, 0)]))
            self.assertTrue(terminal[0])
            self.assertFalse(truncated[0])
            self.assertEqual(info["passed"].tolist(), [1])
            self.assertEqual(batch.policy_ticks, len(recipe.actions))
            self.assertEqual(batch.native_ticks, batch.policy_ticks)

    def test_duplicate_draws_aggregate_feedback_and_discount_mastered_levels(self):
        batch = SimpleNamespace(
            groups=[SimpleNamespace(policy_ticks=128, native_ticks=128) for _ in range(3)],
            slices=[slice(start, start + 2) for start in (0, 2, 4)],
        )
        env = object.__new__(DiverseVecEnv)
        env.batch = batch
        env.outcomes = [Counter(episodes=2, solves=1, progress_sum=1.5), Counter(episodes=3, progress_sum=1),
                        Counter(episodes=2, solves=2, progress_sum=2)]
        feedback = SimpleNamespace(abs_gae_by_slot=np.array([1., 3., 5., 7., 1., 3.]))
        result = env.observations_by_level(["frontier", "frontier", "solved"], feedback)
        self.assertEqual(result["frontier"], Counter(draws=2, ticks=256, episodes=5, solves=1,
                                                     progress_sum=2.5, gae_sum=1024))
        self.assertAlmostEqual(learning_potential(result["frontier"]), 3.28)
        self.assertAlmostEqual(learning_potential(result["solved"]), 0.2)

    def test_evaluation_verifies_attempt_seeds_even_with_recomputed_digest(self):
        row = {"id": "example", "fingerprint": "example-sha", "buckets": ["v1_general"],
               "occupancy_sha256": "example-occupancy"}
        raw = json.dumps({"route": {"targets": [{}]}}).encode()
        cases = [(row, raw)]
        seed = derived_seed(12, row["fingerprint"], 0)
        attempts = [
            {"mode": "greedy", "index": 0, "world_seed": seed, "stages": 2, "landings": 1,
             "status": "fell", "ticks": 41},
            {"mode": "sampled", "index": 0, "world_seed": seed, "stages": 2, "landings": 2,
             "status": "success", "ticks": 64},
        ]
        protocol = {"samples": 1, "seed": 12}
        aggregate_result = aggregate(cases, {"example": attempts})
        self.assertEqual(aggregate_result["all"]["greedy"]["mean_progress"], 0.5)
        self.assertEqual(aggregate_result["v1_general"]["sampled"]["solve_rate"], 1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audit.json").write_text("{}", encoding="utf-8")

            def write():
                episodes = json.dumps({**episode_key("dev", "uniform", row), "attempts": attempts}).encode()
                (root / "episodes.jsonl").write_bytes(episodes)
                summary = {**protocol, "episodes_sha256": digest(episodes),
                           "results": {"dev": {"uniform": aggregate_result}}}
                (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            write()
            verify_results(root, {"dev": cases}, ["uniform"], {}, protocol)
            attempts[1]["world_seed"] += 1
            write()
            with self.assertRaisesRegex(ValueError, "invalid evaluation attempts"):
                verify_results(root, {"dev": cases}, ["uniform"], {}, protocol)

    def test_v3_suite_rejects_substitution_before_accepting_sidecars(self):
        with TemporaryDirectory() as temp:
            suite = Path(temp) / "suite.json"
            suite.write_text('{"schema":1,"split":"final","courses":[]}', encoding="utf-8")
            suite.with_name("verification.json").write_text(
                json.dumps({"suite_sha256": digest(suite.read_bytes())}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "committed benchmark digest"):
                sealed_v3(suite)
