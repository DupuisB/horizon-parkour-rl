import json
import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import Resources
from horizon_parkour.ppo import ParkourVecEnv, make_batch
from horizon_parkour.reward import Runway

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/courses"
GAMMA = 0.99
SCALE = 0.1


class RewardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.course = (FIXTURES / "two-platform-gap.json").read_text()
        cls.runway = Runway.from_course(cls.course)

    def batch(self, scale, max_ticks=40, slots=1):
        batch = make_batch(["gap"] * slots, {"gap": self.course}, {
            "action_version": 1, "episode": {"max_ticks": max_ticks, "fall_below_y": 60.0},
            "ppo": {"gamma": GAMMA}, "approach_reward_scale": scale,
        }, self.resources, track_position=True)
        self.addCleanup(batch.close)
        return batch

    def test_runway_geometry_uses_course_coordinates(self):
        self.assertEqual(self.runway.length, 1.5)
        np.testing.assert_array_equal(self.runway.direction, [0.0, 1.0])
        course = json.loads(self.course)
        course["spawn"]["position"] = [-0.5, 64.0, -0.5]
        for p in [b["position"] for b in course["blocks"]] + list(course["goal"].values()):
            p["x"], p["z"] = -1 - p["z"], -1 - p["x"]
        course["goal"]["min"], course["goal"]["max"] = course["goal"]["max"], course["goal"]["min"]
        rotated = Runway.from_course(json.dumps(course))
        np.testing.assert_array_equal(rotated.direction, [-1.0, 0.0])
        self.assertEqual(rotated.length, 1.5)
        np.testing.assert_allclose(rotated.progress(np.array([[0, 64, 0], [-1.25, 64, 0], [-4, 64, 0]])),
                                   [0, 0.5, 1])

    def test_forward_backward_and_stationary(self):
        batch = self.batch(SCALE, max_ticks=25, slots=2)
        _, info = batch.reset()
        previous = self.runway.progress(info["position"])
        shaping = []
        for tick in range(25):
            longitudinal = (1, 2, 1, 2, 1)[tick // 5]
            _, rewards, terminal, timeout, info = batch.step([[longitudinal, 0, 0, 0], [0, 0, 0, 0]])
            self.assertFalse(terminal.any())
            np.testing.assert_array_equal(info["original_reward"], [0.0, 0.0])
            progress = self.runway.progress(info["position"])
            potential = np.where(timeout, 0.0, progress)
            np.testing.assert_allclose(rewards, SCALE * (GAMMA * potential - previous), atol=1e-15)
            if 1 <= tick <= 4:
                self.assertGreater(rewards[0], 0)
            if 7 <= tick <= 8:
                self.assertLess(rewards[0], 0)
            self.assertEqual(rewards[1], 0.0)
            previous = progress
            shaping.append(rewards[0])
        self.assertTrue(timeout.all())
        self.assertLess(shaping[-1], 0.0)
        self.assertAlmostEqual(np.dot(shaping, GAMMA ** np.arange(25)), 0.0, places=14)
        self.assertLessEqual(sum(shaping), 0.0)

    def test_native_outcomes_and_disabled_rewards(self):
        batches = [self.batch(scale, slots=3) for scale in (0.0, SCALE)]
        previous = np.zeros(3)
        active = np.ones(3, dtype=bool)
        final = [None] * 3
        discounted_delta = np.zeros(3)
        for batch in batches:
            batch.reset(seed=12)
        for tick in range(40):
            actions = [[int(tick >= 2), 0, int(tick == 8), int(tick >= 5)],
                       [1, 0, 0, 1], [0, 0, 0, 0]]
            obs, raw, terminal, timeout, info = batches[0].step(actions, active=active)
            shaped_obs, reward, term, trunc, shaped_info = batches[1].step(actions, active=active)
            np.testing.assert_array_equal(obs, shaped_obs)
            np.testing.assert_array_equal(info["position"], shaped_info["position"])
            np.testing.assert_array_equal(terminal, term)
            np.testing.assert_array_equal(timeout, trunc)
            np.testing.assert_array_equal(info["status"], shaped_info["status"])
            self.assertNotIn("original_reward", info)
            np.testing.assert_array_equal(raw, shaped_info["original_reward"])
            self.assertTrue(np.isfinite(reward).all())
            self.assertLessEqual(np.abs(reward - raw).max(), SCALE + 1e-15)
            done = active & (term | trunc)
            np.testing.assert_allclose(reward[done], raw[done] - previous[done], atol=1e-15)
            np.testing.assert_array_equal(reward[~active], 0.0)
            discounted_delta += GAMMA ** tick * (reward - raw)
            for slot in np.flatnonzero(done):
                final[slot] = (info["status"][slot], raw[slot])
            previous = SCALE * self.runway.progress(info["position"])
            active &= ~done
        self.assertEqual(final, [("success", 1.0), ("fell", -1.0), ("truncated", 0.0)])
        np.testing.assert_allclose(discounted_delta, 0.0, atol=1e-15)

    def test_vecenv_preserves_timeout_bootstrap_interface_and_logs_both_returns(self):
        env = ParkourVecEnv(self.batch(SCALE, max_ticks=4))
        initial = env.reset()
        total = 0
        for _ in range(4):
            obs, reward, done, infos = env.step(np.array([[1, 0, 0, 0]]))
            total += reward[0]
        self.assertTrue(done[0])
        np.testing.assert_array_equal(obs, initial)
        self.assertEqual(infos[0]["terminal_observation"][15], 0)
        self.assertTrue(infos[0]["TimeLimit.truncated"])
        self.assertAlmostEqual(infos[0]["episode"]["r"], total)
        self.assertEqual(infos[0]["episode"]["original_r"], 0)
        self.assertEqual(env.metrics.report()["mean_return"], 0)
        self.assertAlmostEqual(env.metrics.report()["mean_shaped_return"], total)
        self.assertLess(total, 0)
