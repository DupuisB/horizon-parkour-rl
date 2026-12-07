import json
import os
import unittest

import numpy as np

from horizon_parkour import Resources, _native
from horizon_parkour.research.route_policy import FLANK_LAYOUT, RUNWAY_LAYOUT, RoutePolicyBatch


def profile(blocks, feet=(.5, 64., .5), yaw=0, target=(.5, 64., 7.5), *, flanks=False):
    buffers = (np.asarray([feet], "<f8").tobytes(), np.asarray([yaw], "<f4").tobytes(),
               np.asarray([target], "<f8").tobytes())
    geometry = _native.ClearanceGeometry(list(blocks))
    data = geometry.encode_flanks(*buffers) if flanks else geometry.encode_runway(*buffers)
    return np.frombuffer(data, "<f4")


class RunwayProfileTest(unittest.TestCase):
    def test_ceiling_between_far_samples_and_lateral_walls(self):
        floor = {(x, 63, z) for x in (-1, 0, 1) for z in range(4)}
        roof = {(0, 66, 2)}
        wall = {(1, y, 0) for y in (64, 65)}
        clear = profile(floor)
        overhead = profile(floor | roof)
        slalom = profile(floor | wall)
        self.assertEqual(clear[3], 1.)
        self.assertEqual(overhead[3], 1.)
        self.assertAlmostEqual(float(overhead[4 * 8 + 3]), .16, places=6)
        self.assertGreater(float(slalom[6]), 0.)
        self.assertAlmostEqual(float(slalom[6]), .2 / .95, places=6)
        self.assertEqual(slalom[7], 1.)
        self.assertEqual(slalom[5 * 8 + 6], 1.)

    def test_bare_beam_and_wide_runway_share_center_but_have_different_margins(self):
        beam = {(0, 63, z) for z in range(4)}
        wide = {(x, 63, z) for x in (-1, 0, 1) for z in range(4)}
        narrow = profile(beam)
        roomy = profile(wide)
        np.testing.assert_array_equal(narrow[:48].reshape(-1, 8)[:, 0], roomy[:48].reshape(-1, 8)[:, 0])
        np.testing.assert_array_equal(narrow[:48].reshape(-1, 8)[:, 3:], roomy[:48].reshape(-1, 8)[:, 3:])
        self.assertTrue(np.all(narrow[50:52] < roomy[50:52]))
        late = profile(beam, feet=(.5, 64., 3.6))
        self.assertTrue(np.all(late[48:50] < narrow[48:50]))
        airborne = profile(beam, feet=(.5, 64.42, 3.6))
        np.testing.assert_array_equal(airborne[:48].reshape(-1, 8)[:, :3], 0)
        np.testing.assert_array_equal(airborne[48:52], 0)

    def test_lip_observes_the_rear_runway_and_lower_landing(self):
        floor = {(0, 63, z) for z in range(4)}
        short = {(0, 63, 3)}
        landing = {(0, 62, 7), (1, 62, 7)}
        feet, target = (.5, 64., 3.8), (.5, 63., 7.5)
        long_row = profile(floor | landing, feet=feet, target=target)
        short_row = profile(short | landing, feet=feet, target=target)
        np.testing.assert_array_equal(long_row[:52], short_row[:52])
        self.assertEqual(long_row[52:82].reshape(5, 6)[-1, 0], 1.)
        self.assertEqual(short_row[52:82].reshape(5, 6)[-1, 0], 0.)
        np.testing.assert_array_equal(long_row[82:].reshape(4, 3)[2], [1., 1., 0.])

    def test_quarter_turn_and_mirror_swap_the_expected_channels(self):
        blocks = {(0, 63, z) for z in range(4)} | {(-1, 63, 1), (1, 65, 2), (0, 66, 3)}
        feet, target, yaw = (.37, 64., .82), (1.4, 64., 7.5), 13.3
        baseline = profile(blocks, feet, yaw, target)
        rotated = profile([(-z - 1, y, x) for x, y, z in blocks],
                          (-feet[2], feet[1], feet[0]), yaw + 90, (-target[2], target[1], target[0]))
        np.testing.assert_allclose(rotated, baseline, atol=1e-6, rtol=0)
        mirror = profile([(-x - 1, y, z) for x, y, z in blocks],
                         (-feet[0], feet[1], feet[2]), -yaw, (-target[0], target[1], target[2]))
        expected = np.concatenate((mirror[:48].reshape(6, 8)[:, [0, 2, 1, 3, 5, 4, 7, 6]].ravel(),
                                   mirror[[48, 49, 51, 50]],
                                   mirror[52:82].reshape(5, 6)[:, [0, 2, 1, 3, 5, 4]].ravel(),
                                   mirror[82:].reshape(4, 3)[:, [0, 2, 1]].ravel()))
        np.testing.assert_allclose(expected, baseline, atol=1e-6, rtol=0)

    def test_batch_appends_profile_and_keeps_inactive_slots_zero(self):
        with open("fixtures/courses/six-jump-guided.json", encoding="utf-8") as file:
            raw = json.dumps(json.load(file))
        resources = Resources(os.environ["HORIZON_RESOURCES"])
        args = {"resources": resources, "variable_holds": False, "hop_ticks": 80, "fall_below_y": 60.}
        batches = [RoutePolicyBatch(raw, 2, layout=layout, **args)
                   for layout in ("clearance_3d_route", RUNWAY_LAYOUT, FLANK_LAYOUT)]
        for batch in batches:
            self.addCleanup(batch.close)
        active = np.array([True, False])
        old, new, flanks = [batch.reset(seed=7, mask=active)[0] for batch in batches]
        np.testing.assert_array_equal(old, new[:, :103])
        np.testing.assert_array_equal(new, flanks[:, :197])
        np.testing.assert_array_equal(new[1, 103:], 0)
        np.testing.assert_array_equal(flanks[1, 197:], 0)
        self.assertEqual(new.shape, (2, 197))
        self.assertEqual(flanks.shape, (2, 269))
        self.assertTrue(batches[1].single_observation_space.contains(new[0]))
        self.assertTrue(batches[2].single_observation_space.contains(flanks[0]))

    def test_flanks_distinguish_room_beyond_the_runway_probes(self):
        blocks = {(0, 63, 0), (2, 63, 1), (2, 64, 1), (2, 66, 2)}
        feet, target = (.5, 64., .5), (.5, 64., 7.5)
        np.testing.assert_array_equal(profile(blocks), profile({(0, 63, 0)}))
        rows = profile(blocks, flanks=True).reshape(6, 3, 4)
        np.testing.assert_array_equal(rows[2, 0], [0, 0, 1, 0])
        np.testing.assert_array_equal(rows[2, 1], [1, 1, 0, 1])
        self.assertAlmostEqual(float(rows[3, 2, 2]), .16, places=6)
        reflected = profile([(-x - 1, y, z) for x, y, z in blocks],
                            (-feet[0], feet[1], feet[2]), 0., (-target[0], target[1], target[2]), flanks=True)
        np.testing.assert_array_equal(reflected.reshape(6, 3, 4)[:, :, [1, 0, 3, 2]], rows)


if __name__ == "__main__":
    unittest.main()
