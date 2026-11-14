import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import ParkourBatch, ParkourEnv, Resources

FLAT = Path("fixtures/courses/flat-platform.json").read_text()
DIAGONAL = Path("fixtures/courses/diagonal-jump.json").read_text()
NEUTRAL = [0, 0, 0, 0, 0, 3]


class HeldControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, definition=FLAT, version=7):
        batch = ParkourBatch([definition], resources=self.resources, action_version=version,
                             track_position=True, track_movement=True, max_ticks=100)
        self.addCleanup(batch.close)
        batch.reset()
        return batch

    def test_categories_match_native_direction_and_turn(self):
        held = self.batch(DIAGONAL)
        old = self.batch(DIAGONAL, 4)
        self.assertEqual(held.single_action_space.nvec.tolist(), [3, 3, 2, 2, 2, 7])
        for long in range(3):
            for side in range(3):
                for turn, angle in enumerate([-15, -6, -2, 0, 2, 6, 15]):
                    with self.subTest(long=long, side=side, turn=turn):
                        held.reset()
                        old.reset()
                        obs, *_, info = held.step([[long, side, 0, 0, 0, turn]])
                        *_, reference = old.step([[long, side, 0, 0, turn]])
                        for key in ("position", "velocity", "yaw"):
                            np.testing.assert_array_equal(info[key], reference[key])
                        yaw = -45 + angle
                        self.assertEqual(info["yaw"][0], yaw)
                        sin, cos = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
                        np.testing.assert_allclose(obs[0, 5:7], [sin, cos], atol=1e-7)
                        x, y, z = info["velocity"][0]
                        np.testing.assert_allclose(obs[0, :3], [x * cos + z * sin, y, -x * sin + z * cos],
                                                   atol=1e-7)
        env = ParkourEnv(FLAT, resources=self.resources, action_version=7)
        self.addCleanup(env.close)
        env.reset()
        for _ in range(12):
            state, *_ = env.step([0, 0, 0, 0, 0, 6])
        np.testing.assert_allclose(state[5:7], [0, -1], atol=1e-7)

    def test_sprint_sneak_and_no_double_tap(self):
        batch = self.batch()
        obs, *_ = batch.step([NEUTRAL])
        self.assertFalse(obs[0, 4])

        def step(forward, sprint, sneak):
            obs, *_, info = batch.step([[forward, 0, 0, sprint, sneak, 3]])
            self.assertEqual(obs[0, 12:14].tolist(), [sprint, sneak])
            self.assertEqual(info["sprint_requested"].item(), bool(sprint))
            self.assertEqual(info["crouch_requested"].item(), bool(sneak))
            return bool(obs[0, 4]), bool(obs[0, 7])

        self.assertEqual(step(1, 0, 0), (False, False))
        self.assertEqual(step(0, 0, 0), (False, False))
        self.assertEqual(step(1, 0, 0), (False, False))
        self.assertEqual(step(1, 1, 0), (True, False))
        self.assertEqual(step(1, 1, 1), (True, True))
        self.assertEqual(step(1, 0, 1), (False, True))
        self.assertEqual(step(1, 1, 0), (False, False))
        self.assertEqual(step(1, 1, 0), (True, False))
        self.assertEqual(step(2, 1, 0), (False, False))
        obs, info = batch.reset()
        np.testing.assert_array_equal(obs[0, 9:14], 0)
        self.assertFalse(info["sprint_requested"].item())
        self.assertFalse(info["crouching"].item())

    def test_native_level_jump_release_and_reset(self):
        held = self.batch()
        old = ParkourBatch([FLAT], resources=self.resources, action_version=6,
                           controls=(0, False, True, False),
                           track_position=True, track_movement=True, max_ticks=100)
        self.addCleanup(old.close)
        old.reset()
        previous = held.reset()[0]
        jump_ticks = []
        delays = []
        supported = []
        for tick in range(1, 32):
            jump = int(2 <= tick <= 28 and tick != 8)
            obs, *_, info = held.step([[0, 0, jump, 0, 0, 3]])
            legacy, *_, reference = old.step([[0, 0, jump, 1, 0, 3]])
            for key in ("position", "velocity", "jumped", "landed_on"):
                np.testing.assert_array_equal(info[key], reference[key])
            self.assertEqual(info["tick"].item(), tick)
            self.assertEqual(info["jump_held"].item(), bool(jump))
            self.assertEqual(obs[0, 10], legacy[0, 425])
            self.assertEqual(obs[0, 9], reference["supported"].item())
            self.assertEqual(info["supported"].item(), reference["supported"].item())
            delays.append(obs[0, 10])
            supported.append(info["supported"].item())
            if info["jumped"].item():
                self.assertTrue(previous[0, 8])
                jump_ticks.append(tick)
            self.assertFalse(obs[0, 8] and not obs[0, 3])
            previous = obs
        self.assertGreaterEqual(len(jump_ticks), 3)
        self.assertEqual(jump_ticks[0], 3)
        np.testing.assert_allclose(delays[2:8], [1, .9, .8, .7, .6, 0])
        self.assertEqual({*supported}, {False, True})
        reset, info = held.reset()
        np.testing.assert_array_equal(reset[0, 8:14], 0)
        self.assertEqual(info["tick"].item(), 0)
        self.assertFalse(info["jumped"].item())
        held.step([NEUTRAL])
        ready, *_ = held.step([NEUTRAL])
        self.assertTrue(ready[0, 8])
        *_, takeoff = held.step([[0, 0, 1, 0, 0, 3]])
        self.assertTrue(takeoff["jumped"].item())
