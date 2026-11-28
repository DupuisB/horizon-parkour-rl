"""Check duration credit and exact native prefix restoration."""

import json
from pathlib import Path
import unittest

from gymnasium import spaces
import numpy as np
import torch

from horizon_parkour import ParkourBatch
from horizon_parkour.staged import ArrivalArchive, StagedBatch
from horizon_parkour.staged_ppo import NativeTickBuffer


COURSE = (Path(__file__).resolve().parents[2] / "fixtures/courses/six-jump-guided.json").read_text()
WAIT = [0, 0, 0, 0, 0, 3, 0]


class DurationCreditTest(unittest.TestCase):
    def test_rewards_and_bootstrap_respect_duration_and_terminals(self):
        buffer = NativeTickBuffer(3, spaces.Box(-1, 1, (1,)), spaces.Discrete(1),
                                  gamma=0.9, gae_lambda=0.8, n_envs=1)
        buffer.durations[:, 0] = [4, 2, 8]
        buffer.rewards[:, 0] = [0, 0.9, 0]
        buffer.values[:, 0] = [0.3, 0.4, 0.25]
        buffer.episode_starts[:, 0] = [1, 0, 1]
        buffer.compute_returns_and_advantage(torch.tensor([0.5]), np.array([False]))
        expected = [-0.3 + 0.9**4 * 0.4 + (0.9 * 0.8)**4 * (0.9 - 0.4),
                    0.9 - 0.4, 0.9**8 * 0.5 - 0.25]
        np.testing.assert_allclose(buffer.advantages[:, 0], expected, atol=1e-7)


class NativeStagedTest(unittest.TestCase):
    def batch(self, *, hop_ticks=80, variable_holds=True, **kwargs):
        env = StagedBatch(COURSE, 2, variable_holds=variable_holds, hop_ticks=hop_ticks,
                          fall_below_y=59, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_hold_turns_once_and_ends_at_deadline_without_penalty(self):
        env = self.batch(hop_ticks=5)
        env.reset(seed=2)
        _, reward, terminal, timeout, info = env.step([
            [0, 0, 0, 0, 0, 6, 2], [0, 0, 0, 0, 0, 0, 0],
        ])
        np.testing.assert_array_equal(info["duration"], [5, 1])
        np.testing.assert_array_equal(info["yaw"], [15, -15])
        np.testing.assert_array_equal(reward, [0, 0])
        np.testing.assert_array_equal(terminal, [False, False])
        np.testing.assert_array_equal(timeout, [True, False])
        self.assertEqual(env.native_ticks, 6)

    def test_first_native_landing_interrupts_hold_and_restores_exact_state(self):
        archive = ArrivalArchive()
        mask = [True, False]
        env = self.batch(archive=archive, practice_probability=1, record=True)
        env.reset(seed=2)
        for tick in range(1, 9):
            forward = int(3 <= tick <= 8)
            _, reward, *_ = env.step([[forward, 0, int(tick == 8), forward, 0, 3, 0], WAIT], active=mask)
            self.assertEqual(reward[0], 0)
        long_wait = [0, 0, 0, 0, 0, 3, 2]
        env.step([long_wait, WAIT], active=mask)
        _, reward, terminal, _, info = env.step([long_wait, WAIT], active=mask)
        self.assertEqual(info["landed_on"][0], (0, 63, 4))
        self.assertEqual(info["duration"][0], 3)
        self.assertAlmostEqual(reward[0], 0.995**2)
        self.assertTrue(terminal[0])
        self.assertEqual(info["tick"][0], 19)
        self.assertEqual(env.first_landings, {1: 19})
        env.archive = ArrivalArchive.from_json(json.loads(json.dumps(archive.to_json())))
        env.set_depth(2)
        restored, restarted = env.reset(mask=[False, True])
        self.assertTrue(env.single_observation_space.contains(restored[1]))
        self.assertEqual(restarted["tick"][1], 19)
        self.assertEqual(restarted["landed_on"][1], (0, 63, 4))
        np.testing.assert_array_equal(restarted["position"][1], info["position"][0])
        np.testing.assert_array_equal(restarted["velocity"][1], info["velocity"][0])
        self.assertEqual(env.frames[1][0]["tick"], 0)
        self.assertEqual(env.seeds[1], 2)
        self.assertEqual(env.prefix_ticks, 19)
        self.assertEqual(env.policy_ticks, 19)
        self.assertEqual(env.practice_starts, 1)
        self.assertEqual(env.start_stage[1], 1)
        _, reward, terminated, _, _ = env.step([WAIT, WAIT], active=[False, True])
        self.assertEqual(reward[1], 0)
        self.assertFalse(terminated[1])

    def test_seed_per_slot_respects_mask_and_rejects_ambiguous_reset(self):
        native = ParkourBatch([COURSE, COURSE])
        self.addCleanup(native.close)
        native.reset(seeds=[1, 2])
        native.step([[0, 0, 0, 0, 0, 3]] * 2)
        _, info = native.reset(seeds=[3, 4], mask=[False, True])
        np.testing.assert_array_equal(info["tick"], [1, 0])
        with self.assertRaises(ValueError):
            native.reset(seed=5, seeds=[3, 4])
