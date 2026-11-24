import os
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from horizon_parkour import ParkourBatch, ParkourEnv, PhysicsError, Resources, _native

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"max_ticks": 40, "fall_below_y": 60.0}
NEUTRAL = [0, 0, 0, 0, 0, 3]


def actions_at(i):
    return np.array([
        [int(i >= 2), 0, int(i == 8), int(i >= 5), 0, 3],
        [1 if 3 <= i < 6 else 2 if i == 6 else 0,
         1 if 3 <= i < 6 else 2 if i == 6 else 0,
         int(4 <= i < 7), int(3 <= i < 7), 0, 3],
        [int(i >= 2), 0, 0, int(i >= 5), 0, 3],
        NEUTRAL,
    ], dtype=np.int64)


class InterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.courses = [
            (ROOT / "fixtures/courses" / name).read_text()
            for name in ("two-platform-gap.json", "flat-platform.json",
                         "two-platform-gap.json", "flat-platform.json")
        ]

    def make_batch(self):
        batch = ParkourBatch(self.courses, resources=self.resources, **CONFIG)
        self.addCleanup(batch.close)
        return batch

    def test_gymnasium_and_single_gap_episode(self):
        env = ParkourEnv(self.courses[0], resources=self.resources, **CONFIG)
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True, skip_close_check=True)
        with self.assertRaises(gym.error.ResetNeeded):
            fresh = ParkourEnv(self.courses[0], resources=self.resources)
            self.addCleanup(fresh.close)
            fresh.step(NEUTRAL)
        traces = []
        for seed in (123, 123):
            obs, info = env.reset(seed=seed)
            self.assertEqual((info["status"], info["tick"]), ("running", 0))
            rows = [obs.copy()]
            for i in range(40):
                obs, reward, terminated, truncated, info = env.step(actions_at(i)[0])
                rows.append(obs.copy())
                if terminated or truncated:
                    break
            self.assertEqual((info["status"], info["tick"], reward, terminated, truncated),
                             ("success", 20, 1.0, True, False))
            traces.append(rows)
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(NEUTRAL)
        for left, right in zip(*traces):
            np.testing.assert_array_equal(left, right)

    def test_mixed_batch_outcomes_and_explicit_resets(self):
        batch = self.make_batch()
        obs, info = batch.reset(seed=123)
        self.assertTrue(batch.observation_space.contains(obs))
        active = np.ones(4, dtype=bool)
        for i in range(40):
            obs, rewards, terminated, truncated, info = batch.step(actions_at(i), active=active)
            np.testing.assert_array_equal(info["stepped"], active)
            active &= ~(terminated | truncated)
            if not active.any():
                break
        self.assertEqual(info["status"][[0, 2, 3]].tolist(), ["success", "fell", "truncated"])
        with self.assertRaisesRegex(gym.error.ResetNeeded, "slot 0"):
            batch.step(actions_at(0))
        reset_obs, info = batch.reset(mask=[True, False, False, True], seed=123)
        np.testing.assert_array_equal(reset_obs[[1, 2]], obs[[1, 2]])
        np.testing.assert_array_equal(info["tick"][[0, 3]], [0, 0])
        _, _, _, _, info = batch.step(actions_at(0), active=[True, False, False, True])
        np.testing.assert_array_equal(info["tick"][[0, 3]], [1, 1])

    def test_invalid_input_is_atomic_and_output_does_not_alias(self):
        batch = self.make_batch()
        before, _ = batch.reset(seed=123)
        bad_value = actions_at(0)
        bad_value[3, 3] = 2
        for actions in (bad_value, actions_at(0)[:-1], actions_at(0).astype(float), actions_at(0).astype(bool)):
            with self.assertRaises(ValueError):
                batch.step(actions)
        with self.assertRaises(ValueError):
            batch.step(actions_at(0), active=[1, 0, 1, 0])
        with self.assertRaises(ValueError):
            batch.reset(seed=-1)
        with self.assertRaises(ValueError):
            batch.reset(mask=[True])
        obs, _, _, _, info = batch.step(actions_at(0), active=[False] * 4)
        np.testing.assert_array_equal(obs, before)
        np.testing.assert_array_equal(info["tick"], [0] * 4)
        obs.fill(1.0)
        info["tick"].fill(99)
        obs, _, _, _, info = batch.step(actions_at(0))
        np.testing.assert_array_equal(info["tick"], [1] * 4)
        self.assertTrue(batch.observation_space.contains(obs))

    def test_native_resource_and_course_errors(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "missing Horizon movement table"):
                Resources(path)
        with self.assertRaisesRegex(ValueError, "course at slot 1"):
            ParkourBatch([self.courses[0], "{}"], resources=self.resources)
        with self.assertRaisesRegex(ValueError, "max ticks"):
            ParkourBatch(self.courses, resources=self.resources, max_ticks=0)

    def test_python_failure_recovery_uses_prefix_without_retry(self):
        batch = self.make_batch()
        batch.reset(seed=123)
        native = batch._native

        class Fault:
            def step(self, actions):
                prefix = native.step([actions[0], None, None, None])
                raise _native.NativeBatchError("Horizon tick failed", 2, prefix)

        batch._native = Fault()
        with self.assertRaises(PhysicsError) as failure:
            batch.step(actions_at(0), active=[True, False, True, True])
        error = failure.exception
        self.assertEqual(error.slot, 2)
        self.assertEqual(str(error), "Horizon tick failed")
        _, _, _, _, info = error.completed
        np.testing.assert_array_equal(info["stepped"], [True, False, False, False])
        np.testing.assert_array_equal(info["tick"], [1, 0, 0, 0])
        self.assertEqual(info["status"][2], "physics_error")
        batch._native = native
        with self.assertRaisesRegex(gym.error.ResetNeeded, "physics_error"):
            batch.step(actions_at(0))
        batch.reset(mask=[False, False, True, False])
        _, _, _, _, info = batch.step(actions_at(0))
        np.testing.assert_array_equal(info["tick"], [2, 1, 1, 1])
