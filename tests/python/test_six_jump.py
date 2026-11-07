import json
import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.six_jump import Attempt, Rewards, SixJumpBatch, rank


COURSE = (Path(__file__).resolve().parents[2] / "fixtures/courses/six-jump.json").read_text()
NOOP = [[0, 0, 0, 0, 0]]
START = [0.5, 64, 0.5]
LANDINGS = [(0, 63, 4), (0, 63, 8), (0, 64, 11), (3, 64, 14), (3, 64, 18), (3, 64, 23)]


def top(block):
    x, y, z = block
    return [x + 0.5, y + 1, z + 0.5]


class RouteRewardTest(unittest.TestCase):
    def test_all_reward_components_and_one_time_landings(self):
        attempt = Attempt(Rewards())
        for tick, block in enumerate(LANDINGS[:-1], 1):
            self.assertEqual(attempt.step(tick, top(block), block, "running")["landing"], 1)
            self.assertEqual(sum(attempt.step(tick, top(block), block, "running").values()), 0)
        parts = attempt.step(20, top(LANDINGS[-1]), LANDINGS[-1], "success")
        self.assertEqual(parts["finish"], 10)
        episode = attempt.summary("success", 20)
        self.assertEqual(episode["route_progress"], 1)
        self.assertEqual(episode["highest_landed"], 6)
        self.assertEqual(episode["first_landed_ticks"], [1, 2, 3, 4, 5, 20])
        self.assertAlmostEqual(episode["reward_components"]["progress"], 0.6)

    def test_progress_high_water_and_turn(self):
        attempt = Attempt(Rewards())
        self.assertGreater(attempt.step(1, [0.5, 64, 2], None, "running")["progress"], 0)
        for tick in range(2, 12):
            position = START if tick % 2 == 0 else [0.5, 65, 2]
            self.assertEqual(sum(attempt.step(tick, position, None, "running").values()), 0)
        attempt.step(12, top(LANDINGS[1]), LANDINGS[1], "running")
        self.assertEqual(attempt.step(13, [0.5, 64, 10], None, "running")["progress"], 0)
        self.assertGreater(attempt.step(14, [0.5, 65, 10], None, "running")["progress"], 0)
        attempt.step(15, top(LANDINGS[2]), LANDINGS[2], "running")
        self.assertEqual(attempt.step(16, [0.5, 65, 13.5], None, "running")["progress"], 0)
        self.assertGreater(attempt.step(17, [2, 65, 13], None, "running")["progress"], 0)
        self.assertEqual(attempt.step(18, [2.3, 64, 13.3], None, "running")["progress"], 0)

    def test_airborne_crossing_skips_and_final_success(self):
        attempt = Attempt(Rewards())
        above = [3.5, 66, 23.5]
        self.assertEqual(sum(attempt.step(1, above, None, "running").values()), 0)
        self.assertEqual(attempt.summary("running", 1)["highest_reached"], 6)
        self.assertEqual(attempt.anchor, 0)
        self.assertEqual(attempt.step(2, top(LANDINGS[2]), LANDINGS[2], "running")["landing"], 1)
        self.assertEqual(attempt.step(3, top(LANDINGS[-1]), LANDINGS[-1], "running")["finish"], 0)
        self.assertEqual(attempt.step(4, top(LANDINGS[-1]), LANDINGS[-1], "success")["finish"], 10)
        episode = attempt.summary("success", 4)
        self.assertEqual(episode["first_landed_ticks"], [None, None, 2, None, None, 4])
        self.assertEqual(episode["reward_components"]["progress"], 0)
        self.assertGreater(rank(episode), rank({**episode, "status": "fell", "reward": 100}))


class NativeSixJumpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def test_ceiling_course_spawn_and_head_collision(self):
        fixture = Path(__file__).resolve().parents[2] / "fixtures/courses/ceiling-two-jump.json"
        batch = SixJumpBatch(fixture.read_text(), 1, course_id="ceiling-two-jump",
                             resources=self.resources, rewards=Rewards(), max_ticks=24, fall_below_y=60)
        self.addCleanup(batch.close)
        obs, info = batch.reset()
        np.testing.assert_array_equal(info["position"][0], START)
        self.assertEqual(obs[0, -1], 5 / 8)
        self.assertEqual(batch.route.finish, 2)
        for _ in range(2):
            batch.step(NOOP)
        _, _, terminated, truncated, info = batch.step([[0, 0, 1, 0, 0]])
        self.assertTrue(info["jumped"][0])
        self.assertLessEqual(info["position"][0, 1], 64.21)
        self.assertFalse(terminated[0] or truncated[0])

    def test_spawn_and_full_course_lifecycle(self):
        batch = SixJumpBatch(COURSE, 2, resources=self.resources, rewards=Rewards(), max_ticks=48,
                             fall_below_y=60, record=True)
        self.addCleanup(batch.close)
        v1 = ParkourBatch([COURSE], resources=self.resources, max_ticks=48, fall_below_y=60)
        self.addCleanup(v1.close)
        obs, reset = batch.reset(seed=42)
        old, _ = v1.reset(seed=42)
        self.assertEqual(obs.shape, (2, 424))
        np.testing.assert_array_equal(obs[0, :421], old[0])
        np.testing.assert_array_equal(obs[0, 421:], [0, 0, 0.5])
        np.testing.assert_array_equal(reset["position"], [START, START])
        np.testing.assert_array_equal(batch.single_action_space.nvec, [3, 3, 2, 2, 6])
        for tick in range(1, 49):
            # Slot 0 sprints, taps jump, coasts, then keeps walking. Slot 1 idles.
            action = [int(3 <= tick <= 8 or tick > 19), 0, int(tick == 8),
                      int(3 <= tick <= 8 or tick > 19), 0]
            obs, reward, term, trunc, info = batch.step([action, NOOP[0]], active=[True, True])
            if tick == 2:
                self.assertTrue(obs[0, 3])
                self.assertIsNone(info["landed_on"][0])
                self.assertEqual(reward[0], 0)
            if tick == 8:
                self.assertTrue(info["jumped"][0])
            if tick == 19:
                self.assertEqual(info["landed_on"][0], LANDINGS[0])
                self.assertEqual(info["reward_components"][0]["landing"], 1)
                self.assertFalse(term[0] or trunc[0])
                self.assertAlmostEqual(obs[0, -1], (8.5 - info["position"][0, 2]) / 8)
            if term[0]:
                summary, frames = info["finished"][0]
                self.assertEqual(summary["status"], "fell")
                self.assertEqual(summary["reward_components"]["fell"], -0.2)
                self.assertEqual(summary["highest_landed"], 1)
                self.assertEqual(len(frames), tick + 1)
                new_obs, new = batch.reset(mask=[True, False])
                np.testing.assert_array_equal(new["position"][0], START)
                self.assertEqual(new["tick"].tolist(), [0, tick])
                self.assertEqual(new_obs[0, -1], 0.5)
                break
        else:
            self.fail("slot 0 did not fall")
        while not trunc[1]:
            _, _, _, trunc, info = batch.step(NOOP * 2, active=[False, True])
        self.assertEqual(info["finished"][1][0]["reward_components"]["timeout"], -0.2)

    def test_native_landing_events_on_all_blocks_and_turning(self):
        # Probe the untouched block geometry with airborne spawns in the generic native API.
        # SixJumpBatch is separately checked to reject every one of these probe definitions.
        for block in LANDINGS:
            course = json.loads(COURSE)
            x, y, z = top(block)
            course["spawn"]["position"] = [x, y + 1.25, z]
            definition = json.dumps(course)
            with self.assertRaisesRegex(ValueError, "original spawn"):
                SixJumpBatch(definition, 1, resources=self.resources, rewards=Rewards())
            batch = ParkourBatch([definition], resources=self.resources, action_version=3,
                                 max_ticks=12, track_position=True, track_movement=True)
            try:
                batch.reset(seed=42)
                for tick in range(1, 13):
                    obs, _, term, trunc, info = batch.step([[0, 0, 0, 0, 3 if tick == 1 else 0]])
                    self.assertEqual(info["yaw"][0], -45)
                    if obs[0, 3]:
                        self.assertEqual(info["landed_on"][0], block)
                        np.testing.assert_array_equal(info["position"][0], top(block))
                        self.assertEqual(term[0], block == LANDINGS[-1])
                        self.assertFalse(trunc[0])
                        self.assertEqual(info["status"][0], "success" if term[0] else "running")
                        break
                    self.assertIsNone(info["landed_on"][0])
                    self.assertFalse(term[0] or trunc[0])
                else:
                    self.fail(f"no collision with {block}")
            finally:
                batch.close()
