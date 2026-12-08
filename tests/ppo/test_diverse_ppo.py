"""Check the diverse PPO window's goal-only and grouped feedback contracts."""

from collections import Counter
from contextlib import closing
from pathlib import Path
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
