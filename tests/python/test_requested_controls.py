import os
from pathlib import Path
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from horizon_parkour import OBSERVATION_WIDTH, ParkourBatch, ParkourEnv, Resources


COURSE = Path("fixtures/courses/flat-platform.json").read_text()


class RequestedControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, version=5, slots=1):
        batch = ParkourBatch([COURSE] * slots, resources=self.resources, action_version=version,
                             track_position=True, track_movement=True, max_ticks=100)
        self.addCleanup(batch.close)
        return batch

    def settle(self, batch):
        batch.reset()
        for _ in range(5):
            obs, *_ = batch.step([batch.neutral_action])
            if obs[0, 3]:
                return
        self.fail("spawn did not establish ground contact")

    def test_reset_neutral_action_and_masked_state(self):
        env = ParkourEnv(COURSE, resources=self.resources, action_version=5)
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True, skip_close_check=True)
        self.assertEqual(env.action_space.nvec.tolist(), [3, 3, 2, 2, 2, 7])
        self.assertEqual(env.neutral_action.tolist(), [0, 0, 0, 0, 0, 3])
        observation, info = env.reset(seed=42)
        self.assertTrue(info["sprint_requested"])
        self.assertFalse(info["crouch_requested"])
        self.assertFalse(info["jump_held"])
        self.assertFalse(observation[4])  # Stationary actual sprint is off.
        np.testing.assert_array_equal(observation[OBSERVATION_WIDTH:], [0, 0, 0])
        self.assertEqual(env.step(env.neutral_action)[0][5:7].tolist(), [0.0, 1.0])

        batch = self.batch(slots=2)
        batch.reset()
        actions = [[0, 0, 1, 1, 1, 3], [0, 0, 1, 1, 1, 3]]
        obs, *_, info = batch.step(actions, active=np.array([True, False]))
        np.testing.assert_array_equal(obs[:, OBSERVATION_WIDTH:], [[1, 1, 1], [0, 0, 0]])
        self.assertEqual(info["tick"].tolist(), [1, 0])
        obs, _ = batch.reset(seed=43, mask=np.array([False, True]))
        np.testing.assert_array_equal(obs[:, OBSERVATION_WIDTH:], [[1, 1, 1], [0, 0, 0]])
        obs, _ = batch.reset(mask=np.array([True, False]))
        np.testing.assert_array_equal(obs[:, OBSERVATION_WIDTH:], [[0, 0, 0], [0, 0, 0]])

    def test_sprint_request_survives_native_cancellation_and_off_is_explicit(self):
        batch = self.batch()
        batch.reset()

        def step(move, disabled=0):
            obs, *_, info = batch.step([[move, 0, 0, disabled, 0, 3]])
            self.assertEqual(info["sprint_requested"].item(), not disabled)
            return bool(obs[0, 4])

        self.assertTrue(step(1))
        self.assertFalse(step(0))  # Releasing forward cancels actual sprint.
        self.assertFalse(step(2))  # Backward also cannot sprint.
        self.assertTrue(step(1))
        self.assertFalse(step(1, 1))  # Same movement, explicitly leave sprint.
        self.assertFalse(step(0, 1))
        self.assertFalse(step(1, 1))  # No double-tap sprint with explicit off.
        self.assertTrue(step(1))

    def test_held_jump_compared_to_legacy_and_first_grounded_tick_can_jump(self):
        legacy, requested = self.batch(4), self.batch()
        for batch in (legacy, requested):
            self.settle(batch)
        old_jumps, new_jumps = [], []
        for tick in range(30):
            *_, old_info = legacy.step([[0, 0, 1, 0, 3]])
            *_, new_info = requested.step([[0, 0, 1, 0, 0, 3]])
            self.assertTrue(new_info["jump_held"].item())
            if old_info["jumped"].item():
                old_jumps.append(tick)
            if new_info["jumped"].item():
                new_jumps.append(tick)
            if len(old_jumps) == 1:
                for key in ("position", "velocity", "yaw", "landed_on"):
                    np.testing.assert_array_equal(old_info[key], new_info[key])
        self.assertGreater(len(old_jumps), 1)
        self.assertEqual(new_jumps, [0])

        self.settle(requested)
        *_, info = requested.step([[0, 0, 1, 0, 0, 3]])
        self.assertTrue(info["jumped"].item())
        # Release in the air, then press on the first native grounded tick.
        for _ in range(30):
            obs, *_, info = requested.step([requested.neutral_action])
            self.assertFalse(info["jumped"].item())
            if obs[0, 3]:
                break
        else:
            self.fail("jump did not return to the floor")
        *_, info = requested.step([[0, 0, 1, 0, 0, 3]])
        self.assertTrue(info["jumped"].item())

    def test_airborne_press_does_not_queue_a_jump_on_landing(self):
        batch = self.batch()
        self.settle(batch)
        *_, info = batch.step([[0, 0, 1, 0, 0, 3]])
        self.assertTrue(info["jumped"].item())
        batch.step([batch.neutral_action])
        for _ in range(20):
            obs, *_, info = batch.step([[0, 0, 1, 0, 0, 3]])
            self.assertFalse(info["jumped"].item())
        self.assertTrue(obs[0, 3])
