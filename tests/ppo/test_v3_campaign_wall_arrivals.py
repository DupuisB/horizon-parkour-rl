from collections import Counter
from math import isclose
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from v3_campaign_wall_arrivals import ANGLE_QUOTAS, ELEVATIONS, SLOT_PLAN, arrival_evidence, blueprint


class WallArrivalTests(unittest.TestCase):
    def test_bank_stratifies_actual_approach_offsets_and_has_one_interior_wall(self):
        counts = Counter()
        for index, (profile, height, _) in enumerate(SLOT_PLAN):
            for attempt in range(12):
                sampled = blueprint(index, attempt)
                if sampled is not None:
                    break
            with self.subTest(index=index, profile=profile, height=height):
                self.assertIsNotNone(sampled)
                _, pads, _, length, challenge = sampled
                wall = challenge["jump"] - 1
                self.assertGreaterEqual(wall, 1)
                self.assertLess(wall, length - 1)
                self.assertNotIn("sequence", challenge)
                self.assertEqual(challenge["takeoff"], list(pads[wall][-1]))
                trace = {"frames": [{"velocity": [0., 0., 0.], "yaw": 0.}]}
                jumps = [{"landing_tick": 0} for _ in range(length)]
                evidence = arrival_evidence(pads, challenge, trace, jumps)
                angle = evidence["entry_angle_degrees"]
                self.assertEqual(evidence["entry_elevation_blocks"], height)
                if profile == "right_angle":
                    self.assertTrue(isclose(angle, 90.))
                elif profile == "diagonal":
                    self.assertTrue(isclose(angle, 45.))
                else:
                    self.assertTrue(18. <= angle < 34.)
                counts[profile, height] += 1
        self.assertEqual(counts, {(profile, height): amount for profile, amount in ANGLE_QUOTAS.items()
                                  for height in ELEVATIONS})

    def test_arrival_evidence_uses_ordered_landing_before_wall(self):
        _, pads, _, length, challenge = blueprint(0, 0)
        previous_jump = challenge["jump"] - 2
        tick = previous_jump + 1
        sx, sz = challenge["side_axis"]
        fx, fz = challenge["forward_axis"]
        frames = [{"velocity": [0., 0., 0.], "yaw": 0.} for _ in range(length + 1)]
        frames[tick] = {"velocity": [.18 * sx + .10 * fx, 0., .18 * sz + .10 * fz], "yaw": 0.}
        jumps = [{"landing_tick": index + 1} for index in range(length)]
        evidence = arrival_evidence(pads, challenge, {"frames": frames}, jumps)
        self.assertEqual(evidence["native_arrival_tick"], tick)
        self.assertAlmostEqual(evidence["native_lateral_velocity"], .18)
        self.assertAlmostEqual(evidence["native_forward_velocity"], .10)


if __name__ == "__main__":
    unittest.main()
