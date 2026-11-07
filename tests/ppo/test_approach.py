import os
from pathlib import Path
import unittest

import gymnasium as gym
import numpy as np

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.approach import TASK
from horizon_parkour.ppo import ParkourVecEnv, make_batch

ROOT = Path(__file__).resolve().parents[2]
WALK = (1, 0, 0, 0)
BACK = (2, 0, 0, 0)
IDLE = (0, 0, 0, 0)
EPISODE = {"max_ticks": 40, "fall_below_y": 60.0}


class ApproachTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.course = (ROOT / "fixtures/courses/two-platform-gap.json").read_text()

    def batch(self, *, approach=True, slots=1, episode=None):
        config = {"action_version": 1, "episode": episode or EPISODE}
        if approach:
            config["task"] = TASK
        batch = make_batch(["gap"] * slots, {"gap": self.course}, config, self.resources, track_position=True)
        self.addCleanup(batch.close)
        return batch

    def test_walk_completes_idle_times_out_and_masked_reset_replays(self):
        batch = self.batch(slots=2)
        self.assertEqual(batch.single_observation_space.shape, (421,))
        np.testing.assert_array_equal(batch.single_action_space.nvec, [3, 3, 2, 2])

        def replay(walk_only):
            mask = np.array([True, not walk_only])
            obs, info = batch.reset(seed=7, mask=mask)
            self.assertFalse(info["approach_milestones"][mask].any())
            rows = [(obs[0].tobytes(), info["position"][0].tobytes())]
            total = np.zeros(2)
            for _ in range(40):
                obs, reward, terminated, truncated, info = batch.step([WALK, IDLE], active=mask)
                total += reward
                if mask[0]:
                    rows.append((obs[0].tobytes(), info["position"][0].tobytes(), reward[0]))
                mask &= ~(terminated | truncated)
                if not mask.any():
                    break
            np.testing.assert_allclose(total, [1.3, 0.0])
            np.testing.assert_array_equal(info["status"], ["success", "truncated"])
            self.assertTrue(info["approach_milestones"][0].all())
            self.assertFalse(info["approach_milestones"][1].any())
            self.assertEqual(obs[0, 3], 1)
            with self.assertRaises(gym.error.ResetNeeded):
                batch.step([WALK, IDLE])
            return rows

        self.assertEqual(replay(False), replay(True))

    def test_repeated_crossings_pay_once_and_backward_motion_cannot_farm(self):
        batch = self.batch()
        batch.reset()
        positions = []
        payouts = []
        actions = [WALK] * 5 + ([BACK] * 6 + [WALK] * 6) * 2
        for action in actions:
            _, reward, term, trunc, info = batch.step([action])
            self.assertFalse((term | trunc)[0])
            positions.append(info["position"][0, 2])
            payouts.append(reward[0])
        threshold_z = 0.5 + 0.25 * 1.5
        self.assertGreater(sum(a < threshold_z <= b for a, b in zip(positions, positions[1:])), 1)
        self.assertTrue(all(reward == 0 for reward, action in zip(payouts, actions) if action == BACK))
        self.assertEqual(sum(reward > 0 for reward in payouts), 1)
        self.assertAlmostEqual(sum(payouts), 0.1)

    def test_airborne_edge_entry_cannot_complete(self):
        batch = self.batch()
        batch.reset()
        airborne_edge = False
        for tick in range(40):
            obs, reward, term, trunc, info = batch.step([(1, 0, int(tick == 2), 1)])
            x, y, z = info["position"][0]
            if 1.625 <= z < 2 and obs[0, 3] == 0:
                airborne_edge = True
                self.assertEqual(reward[0], 0)
                self.assertFalse(term[0])
            if (term | trunc)[0]:
                break
        self.assertTrue(airborne_edge)
        self.assertNotEqual(info["status"][0], "success")
        self.assertNotEqual(reward[0], -1)
        geometry = batch.runways[0]
        self.assertTrue(geometry.contains([0.5, 64, 1.7], True))
        self.assertFalse(geometry.contains([0.5, 63.99, 1.7], True))
        self.assertFalse(geometry.contains([0.5, 64, 1.7], False))
        self.assertFalse(geometry.contains([0.5, 64, 5.5], True))

    def test_original_sparse_rewards_and_landing_criterion(self):
        default = self.batch(approach=False, slots=3)
        direct = ParkourBatch([self.course] * 3, resources=self.resources, track_position=True, **EPISODE)
        self.addCleanup(direct.close)
        approach = self.batch(slots=3)
        active = np.ones(3, dtype=bool)
        active_approach = active.copy()
        for batch in (default, direct, approach):
            batch.reset(seed=12)
        final = [None] * 3
        approach_final = [None] * 3
        for tick in range(40):
            jump = (1, 0, int(tick == 3), 1)
            actions = [jump, (1, 0, 0, 1), IDLE]
            actual = default.step(actions, active=active)
            expected = direct.step(actions, active=active)
            diagnostic = approach.step(actions, active=active_approach)
            for left, right in zip(actual[:4], expected[:4]):
                np.testing.assert_array_equal(left, right)
            for key in actual[-1]:
                np.testing.assert_array_equal(actual[-1][key], expected[-1][key])
            common = active & active_approach
            np.testing.assert_array_equal(actual[0][common], diagnostic[0][common])
            for result, enabled, endings in ((actual, active, final), (diagnostic, active_approach, approach_final)):
                done = enabled & (result[2] | result[3])
                for slot in np.flatnonzero(done):
                    endings[slot] = (result[-1]["status"][slot], result[1][slot])
                enabled &= ~done
        self.assertEqual(final, [("success", 1.0), ("fell", -1.0), ("truncated", 0.0)])
        self.assertEqual(approach_final, [("missed_approach", 0.0), ("success", 1.1), ("truncated", 0.0)])

    def test_success_on_limit_tick_reaches_ppo_as_terminal(self):
        batch = self.batch()
        batch.reset()
        tick = 0
        done = False
        while not done:
            _, _, term, trunc, _ = batch.step([WALK])
            done = (term | trunc)[0]
            tick += 1
        env = ParkourVecEnv(self.batch(episode={**EPISODE, "max_ticks": tick}))
        initial = env.reset()
        total = 0
        for _ in range(tick):
            obs, reward, done, info = env.step(np.array([WALK]))
            total += float(reward[0])
        self.assertTrue(done[0])
        self.assertEqual(info[0]["status"], "success")
        self.assertFalse(info[0]["TimeLimit.truncated"])
        self.assertEqual(info[0]["terminal_observation"][15], 0)
        np.testing.assert_array_equal(obs, initial)
        self.assertAlmostEqual(total, 1.3)
        self.assertAlmostEqual(env.metrics.report()["mean_return"], total)
