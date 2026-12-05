import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from multicourse_policy import geometry
from v3_campaign_neo_entries import FAMILIES, PAIR_PLAN, construct, meets_entry_profile


class NeoEntryTests(unittest.TestCase):
    def test_left_and_right_variants_share_ancestry_without_duplicate_geometry(self):
        for index, (_, _, runway, _) in enumerate(PAIR_PLAN):
            for attempt in range(12):
                pair = [construct(index, family, attempt) for family in FAMILIES]
                if all(item is not None for item in pair):
                    break
            with self.subTest(index=index):
                self.assertTrue(all(item is not None for item in pair))
                left, right = pair
                self.assertEqual(left[2], right[2])
                self.assertNotEqual(geometry(json.dumps(left[0])), geometry(json.dumps(right[0])))
                self.assertEqual(left[-1]["jump"], right[-1]["jump"])
                for family, (_, _, _, length, feature) in zip(FAMILIES, pair, strict=True):
                    self.assertEqual(feature["family"], family)
                    self.assertGreaterEqual(feature["jump"], 2)
                    self.assertLess(feature["jump"], length)
                    self.assertEqual(len(feature["takeoff_pad"]), runway + 1)

    def test_opposed_fast_profile_requires_a_certified_runway_and_launch(self):
        evidence = {"native_yaw_toward_flank_degrees": -91., "native_lateral_velocity": -.18,
                    "runway_blocks": 2, "visited_runway_supports": [0, 1, 2],
                    "native_approach_ticks": 15, "native_launch_forward_velocity": .205}
        self.assertTrue(meets_entry_profile(0, evidence))
        self.assertFalse(meets_entry_profile(0, {**evidence, "native_lateral_velocity": .18}))
        self.assertFalse(meets_entry_profile(0, {**evidence, "visited_runway_supports": [0, 1]}))
        self.assertFalse(meets_entry_profile(0, {**evidence, "native_launch_forward_velocity": .12}))


if __name__ == "__main__":
    unittest.main()
