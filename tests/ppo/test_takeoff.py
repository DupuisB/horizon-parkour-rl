from pathlib import Path
import subprocess
import tempfile
import unittest

import gymnasium as gym
import numpy as np

from horizon_parkour import ParkourBatch
from horizon_parkour.ppo import make_batch
from horizon_parkour.takeoff import TASK, in_launch_region

ROOT = Path(__file__).resolve().parents[2]
COURSE = "m5a-straight-0000000000000011-n2-g1-1-l0-0-w1-5-d1-5"
EPISODE = {"max_ticks": 40, "fall_below_y": 60.0}
WALK = (1, 0, 0, 0)
IDLE = (0, 0, 0, 0)
SCRIPT = [(int(i >= 2), 0, int(i == 8), int(i >= 5)) for i in range(40)]


class TakeoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "course.json"
            subprocess.run([
                ROOT / "target/debug/parkour-benchmark", "course",
                ROOT / "benchmark/m5b2-v1", COURSE, path,
            ], check=True)
            cls.course = path.read_text()

    def batch(self, *, max_ticks=40):
        config = {"action_version": 1, "episode": {**EPISODE, "max_ticks": max_ticks}, "task": TASK}
        batch = make_batch([COURSE], {COURSE: self.course}, config, None)
        self.addCleanup(batch.close)
        return batch

    def replay(self, batch, actions):
        obs, info = batch.reset(seed=20261107)
        self.assertFalse(info["jumped"][0])
        if "reached_launch_region" in info:
            self.assertFalse(info["reached_launch_region"][0])
        rows = [(obs, np.zeros(1), [False], [False], info)]
        for action in actions:
            rows.append(batch.step([action]))
            if rows[-1][2][0] or rows[-1][3][0]:
                break
        return rows

    def assert_departure(self, rows, tick, *, forward):
        before, after = rows[tick - 1], rows[tick]
        self.assertTrue(before[0][0, 3])
        self.assertFalse(after[0][0, 3])
        self.assertTrue(after[-1]["jumped"][0])
        self.assertGreater(after[-1]["position"][0, 1], before[-1]["position"][0, 1])
        self.assertGreater(after[-1]["velocity"][0, 1], 0)
        self.assertEqual(after[-1]["velocity"][0, 2] > 0, forward)

    def test_known_landing_script_satisfies_takeoff_on_the_frozen_course(self):
        batch = self.batch()
        native = ParkourBatch([self.course], track_position=True, track_movement=True, **EPISODE)
        self.addCleanup(native.close)
        rows = self.replay(batch, SCRIPT)
        full = self.replay(native, SCRIPT)
        self.assertEqual(len(rows) - 1, 9)
        self.assertEqual(rows[-1][-1]["status"][0], "success")
        self.assertEqual(full[-1][-1]["status"][0], "success")
        self.assertEqual(len(full) - 1, 20)
        self.assert_departure(rows, 9, forward=True)
        for result, reference in zip(rows, full):
            np.testing.assert_array_equal(result[0], reference[0])
            for key in ("position", "velocity", "jumped"):
                np.testing.assert_array_equal(result[-1][key], reference[-1][key])

    def test_different_forward_jump_succeeds_once_even_on_time_limit(self):
        batch = self.batch(max_ticks=14)
        actions = [WALK] * 13 + [(1, 0, 1, 0)] * 8
        first = self.replay(batch, actions)
        self.assert_departure(first, 14, forward=True)
        self.assertTrue(first[-1][2][0])
        self.assertFalse(first[-1][3][0])
        self.assertEqual(first[-1][-1]["status"][0], "success")
        self.assertEqual([row[1][0] for row in first if row[1][0]], [0.1, 1.0])
        with self.assertRaises(gym.error.ResetNeeded):
            batch.step([(1, 0, 1, 0)])
        _, reward, *_ = batch.step([(1, 0, 1, 0)], active=np.array([False]))
        self.assertEqual(reward[0], 0.0)
        second = self.replay(batch, actions)
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            for left, right in zip(a[:4], b[:4]):
                np.testing.assert_array_equal(left, right)
            for key in a[-1]:
                np.testing.assert_array_equal(a[-1][key], b[-1][key])

    def test_jump_near_spawn_is_real_but_earns_zero(self):
        batch = self.batch()
        rows = self.replay(batch, [WALK] * 2 + [(1, 0, 1, 0)] + [IDLE] * 37)
        self.assert_departure(rows, 3, forward=True)
        self.assertFalse(rows[-1][-1]["reached_launch_region"][0])
        self.assertEqual(rows[-1][-1]["status"][0], "truncated")
        self.assertFalse(any(row[1][0] for row in rows))

    def test_walk_off_is_airborne_but_earns_only_approach_reward(self):
        rows = self.replay(self.batch(), [WALK] * 40)
        self.assertTrue(any(a[0][0, 3] and not b[0][0, 3] for a, b in zip(rows, rows[1:])))
        self.assertFalse(any(row[-1]["jumped"][0] for row in rows))
        self.assertEqual(rows[-1][-1]["status"][0], "fell")
        self.assertEqual(rows[-1][1][0], 0.0)
        self.assertEqual(sum(row[1][0] for row in rows), 0.1)

    def test_backward_jump_from_inside_launch_region_fails(self):
        batch = self.batch()
        rows = self.replay(batch, [WALK] * 11 + [(2, 0, 0, 0)] * 5
                           + [(2, 0, 1, 0)] + [(2, 0, 0, 0)] * 23)
        self.assertTrue(in_launch_region(batch.runways[0], rows[16][-1]["position"][0], True))
        self.assert_departure(rows, 17, forward=False)
        self.assertEqual(rows[17][1][0], 0.0)
        self.assertEqual(rows[17][-1]["status"][0], "running")
        self.assertEqual(rows[-1][-1]["status"][0], "fell")

    def test_standing_in_launch_region_earns_only_approach_reward(self):
        batch = self.batch()
        rows = self.replay(batch, [WALK] * 9 + [IDLE] * 31)
        obs, _, _, truncated, info = rows[-1]
        self.assertTrue(truncated[0])
        self.assertTrue(in_launch_region(batch.runways[0], info["position"][0], obs[0, 3]))
        np.testing.assert_array_equal(info["velocity"][0, [0, 2]], [0, 0])
        self.assertEqual([row[1][0] for row in rows if row[1][0]], [0.1])
