from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from audit_v3_connected_coverage import family_of
from v3_campaign_connected_sequences import ORDERS, PLAN, challenge_sequence, construct, layout, meets_native_entry


class ConnectedSequenceTests(unittest.TestCase):
    def test_plan_mixes_embedded_hazards_and_varies_spacing_and_entries(self):
        widths, heights = set(), set()
        self.assertEqual(Counter(profile for profile, _ in PLAN), dict.fromkeys(ORDERS, 8))
        for index, (name, _) in enumerate(PLAN):
            length, features, target, height, _, _ = layout(index)
            stages = tuple(features)
            self.assertEqual(tuple(features.values()), ORDERS[name])
            self.assertGreaterEqual(stages[0], 1)
            self.assertLess(stages[-1], length - 1)
            self.assertIn(length, range(6, 13))
            widths.update(second - first for first, second in zip(stages, stages[1:]))
            if target is not None:
                self.assertNotIn(target - 1, features)
                heights.add(height)
            sampled = next((item for attempt in range(16) if (item := construct(index, attempt)) is not None), None)
            with self.subTest(index=index):
                self.assertIsNotNone(sampled)
                self.assertEqual(tuple(map(family_of, challenge_sequence(sampled[-1]))), ORDERS[name])
        self.assertEqual(widths, {1, 2, 3, 4})
        self.assertEqual(heights, {-1, 0, 1})

    def test_native_gate_rejects_a_straight_landing_or_slow_neo_launch(self):
        target = {"height": 1, "planned_height": 1, "angle": 45., "velocity_angle": 42., "lateral_velocity": .12}
        neo = {"runway_blocks": 2, "visited_runway_supports": [0, 1, 2], "native_launch_forward_velocity": .20}
        self.assertTrue(meets_native_entry({"controlled_entry": target, "neo_runway": neo}))
        self.assertFalse(meets_native_entry({"controlled_entry": {**target, "velocity_angle": 8.}, "neo_runway": neo}))
        self.assertFalse(meets_native_entry({"controlled_entry": target,
                                            "neo_runway": {**neo, "native_launch_forward_velocity": .12}}))


if __name__ == "__main__":
    unittest.main()
