import json
import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import Resources, _native
from horizon_parkour.research.route_policy import RoutePolicyBatch


BASE_WIDTH = 44
LOCAL_WIDTH = 27
COURSE = Path("fixtures/courses/six-jump-guided.json")


def probes(blocks, feet, yaw, target):
    geometry = _native.ClearanceGeometry(blocks)
    data = geometry.encode(
        np.asarray(feet, "<f8").tobytes(),
        np.asarray(yaw, "<f4").tobytes(),
        np.asarray(target, "<f8").tobytes(),
    )
    return np.frombuffer(data, np.uint8).reshape(-1, _native.CLEARANCE_3D_WIDTH)


class ClearanceGeometryTest(unittest.TestCase):
    def test_body_ceiling_and_edges_at_negative_coordinates(self):
        floor, wall, ceiling = (-11, 65, -21), (-11, 66, -20), (-11, 68, -21)
        feet = (-10.5, 66., -20.5)
        grounded, lifted = probes([floor, wall, ceiling], [feet, (-10.5, 66.4, -20.5)],
                                  [0, 0], [feet, feet])
        body, standing_head, jump_headroom = grounded[:LOCAL_WIDTH].reshape(3, 9)
        np.testing.assert_array_equal(body, [0, 1, 0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(standing_head, 0)
        self.assertEqual(jump_headroom[0], 1)
        np.testing.assert_array_equal(lifted[[0, 9, 18]], [0, 1, 1])

        tangent = (-10.3, 66., -20.5)
        overlapping = (-10.2999, 66., -20.5)
        rows = probes([(-10, 66, -21)], [tangent, overlapping], [0, 0], [feet, feet])
        np.testing.assert_array_equal(rows[:, 0], [0, 1])

    def test_target_corridor_reads_two_depths_and_their_flanks(self):
        feet, target = (.5, 64., .5), (.5, 64., 9.5)
        blocks = [(1, 64, 2), (-1, 66, 4), (0, 64, 6)]
        row = probes(blocks, feet, 90., target)[0]
        np.testing.assert_array_equal(row[:LOCAL_WIDTH], 0)
        expected = np.zeros((2, 3, 3), dtype=np.uint8)
        expected[0, 0, 1] = 1
        expected[1, 2, 2] = 1
        np.testing.assert_array_equal(row[LOCAL_WIDTH:], expected.ravel())

        elevated = probes([(0, 66, 2)], feet, -90., (.5, 68.5, 9.5))[0]
        self.assertEqual(elevated[LOCAL_WIDTH], 1)

    def test_quarter_turns_and_reflection_preserve_probe_meaning(self):
        blocks = [(-11, 65, -21), (-11, 66, -20), (-11, 68, -21), (-10, 66, -19), (-12, 68, -17)]
        feet, target, yaw = (-10.5, 66., -20.5), (-10.5, 66., -12.5), 33.75
        baseline = probes(blocks, feet, yaw, target)[0]
        self.assertGreater(baseline[:LOCAL_WIDTH].sum(), 0)
        self.assertGreater(baseline[LOCAL_WIDTH:].sum(), 0)
        for quarter_turn in range(1, 4):
            blocks = [(-z - 1, y, x) for x, y, z in blocks]
            feet = (-feet[2], feet[1], feet[0])
            target = (-target[2], target[1], target[0])
            rotated = probes(blocks, feet, yaw + 90 * quarter_turn, target)[0]
            np.testing.assert_array_equal(rotated, baseline)

        mirrored = probes([(-x - 1, y, z) for x, y, z in blocks],
                          (-feet[0], feet[1], feet[2]), -(yaw + 270),
                          (-target[0], target[1], target[2]))[0]
        local = mirrored[:LOCAL_WIDTH].reshape(3, 9)[:, [0, 1, 4, 3, 2, 5, 8, 7, 6]].ravel()
        corridor = mirrored[LOCAL_WIDTH:].reshape(2, 3, 3)[:, :, [0, 2, 1]].ravel()
        np.testing.assert_array_equal(np.concatenate((local, corridor)), baseline)

    def test_missing_poses_and_invalid_buffer_lengths(self):
        rows = probes([(0, 64, 0)], [[np.nan, 64., .5], [.5, 64., .5]],
                      [0., 0.], [[.5, 64., 1.5], [np.nan, 64., 1.5]])
        np.testing.assert_array_equal(rows[0], 0)
        self.assertEqual(rows[1, 0], 1)
        np.testing.assert_array_equal(rows[1, LOCAL_WIDTH:], 0)
        with self.assertRaisesRegex(ValueError, "buffer lengths"):
            _native.ClearanceGeometry([]).encode(b"", b"\0", b"")


class ClearanceRouteBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def test_legacy_prefix_and_active_native_turns(self):
        course = json.loads(COURSE.read_bytes())
        for x, y, z in [(0, 64, -1), (0, 66, 0)]:
            course["blocks"].append({"position": {"x": x, "y": y, "z": z}, "id": "minecraft:stone"})
        definition = json.dumps(course)
        kwargs = dict(resources=self.resources, variable_holds=False, hop_ticks=80, fall_below_y=60.)
        legacy = RoutePolicyBatch(definition, 2, layout="clearance", **kwargs)
        extended = RoutePolicyBatch(definition, 2, layout="clearance_3d", **kwargs)
        self.addCleanup(legacy.close)
        self.addCleanup(extended.close)
        mask = np.array([True, False])
        old, _ = legacy.reset(seed=19, mask=mask)
        new, _ = extended.reset(seed=19, mask=mask)
        np.testing.assert_array_equal(old, new[:, :BASE_WIDTH])
        np.testing.assert_array_equal(new[1, BASE_WIDTH:], 0)
        np.testing.assert_array_equal(new[0, BASE_WIDTH:BASE_WIDTH + 9], [0, 0, 0, 1, 0, 0, 0, 1, 0])
        self.assertEqual(new[0, BASE_WIDTH + 18], 1)

        old, _ = legacy.reset(seed=19)
        new, _ = extended.reset(seed=19)
        np.testing.assert_array_equal(old, new[:, :BASE_WIDTH])
        self.assertEqual(extended.single_observation_space.shape, (89,))
        self.assertTrue(extended.observation_space.contains(new))
        initial_other_slot = new[1].copy()
        packet = np.array([[0, 0, 0, 0, 0, 6, 0], [0, 0, 0, 0, 0, 3, 0]])
        for _ in range(6):
            old, old_reward, old_done, old_truncated, _ = legacy.step(packet, active=mask)
            new, new_reward, new_done, new_truncated, info = extended.step(packet, active=mask)
            np.testing.assert_array_equal(old, new[:, :BASE_WIDTH])
            np.testing.assert_array_equal(old_reward, new_reward)
            np.testing.assert_array_equal(old_done, new_done)
            np.testing.assert_array_equal(old_truncated, new_truncated)
            np.testing.assert_array_equal(new[1], initial_other_slot)
        self.assertEqual(info["yaw"][0], 90.)
        np.testing.assert_array_equal(new[0, BASE_WIDTH:BASE_WIDTH + 9], [0, 0, 0, 0, 1, 0, 0, 0, 1])
        self.assertEqual(new[0, BASE_WIDTH + 18], 1)

        packet[0, [2, 5]] = [1, 3]
        old, *_, old_info = legacy.step(packet, active=mask)
        new, *_, new_info = extended.step(packet, active=mask)
        self.assertTrue(new_info["jumped"][0])
        self.assertFalse(new_info["supported"][0])
        np.testing.assert_array_equal(new_info["jumped"], old_info["jumped"])
        np.testing.assert_array_equal(old, new[:, :BASE_WIDTH])
        np.testing.assert_array_equal(new[0, BASE_WIDTH - 8:BASE_WIDTH], 0)
        self.assertEqual(new[0, BASE_WIDTH + 18], 1)


if __name__ == "__main__":
    unittest.main()
