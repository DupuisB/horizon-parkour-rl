from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from audit_v3_opening_coverage import clearance
from v3_campaign_opening_obstacles import PLAN, PROFILE, challenge_sequence, construct, meets_clearance


class OpeningObstacleTests(unittest.TestCase):
    def test_clearance_uses_body_faces_and_is_independent_of_world_rotation(self):
        blocks = [(0, 63, 0), (-1, 64, 0), (1, 64, 0), (0, 66, 0), (0, 64, 2)]
        feet = [.5, 64., .5]
        distances = clearance(blocks, feet, (1, 0), (0, 1))
        for distance in distances:
            self.assertAlmostEqual(distance, .2)
        turned = [(-z - 1, y, x) for x, y, z in blocks]
        self.assertEqual(distances, clearance(turned, [-.5, 64., .5], (0, 1), (-1, 0)))
        self.assertEqual(clearance([(0, 63, 0), (0, 64, 2)], feet, (1, 0), (0, 1)), [None] * 3)

    def test_blueprints_keep_the_opening_order_and_route_length(self):
        for index, (profile, variant) in enumerate(PLAN):
            sampled = next((item for attempt in range(24) if (item := construct(index, attempt)) is not None), None)
            with self.subTest(profile=profile, variant=variant):
                self.assertIsNotNone(sampled)
                course, _, _, length, feature = sampled
                first = challenge_sequence(feature)
                self.assertEqual(tuple(item["family"] for item in first), PROFILE[profile])
                self.assertEqual([item["jump"] for item in first], list(range(1, len(first) + 1)))
                self.assertEqual(length, (3, 4, 5, 7)[variant])
                self.assertEqual(len(course["route"]["targets"]), length - 1)

    def test_clearance_gate_uses_spawn_and_takeoff(self):
        evidence = {"spawn_clearance": [.10, .29, None], "takeoff_clearance": [.18, None, .20]}
        self.assertTrue(meets_clearance(evidence))
        self.assertFalse(meets_clearance({**evidence, "spawn_clearance": [.10, None, None]}))
        self.assertFalse(meets_clearance({**evidence, "takeoff_clearance": [.34, None, .20]}))


if __name__ == "__main__":
    unittest.main()
