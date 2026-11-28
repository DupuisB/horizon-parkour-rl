"""Check duration credit and exact native prefix restoration."""

import json
from pathlib import Path
import unittest

from gymnasium import spaces
import numpy as np
import torch

from horizon_parkour import ParkourBatch
from horizon_parkour.staged import ArrivalArchive, StagedBatch, ego_landing_features
from horizon_parkour.staged_ppo import NativeTickBuffer, RecordDurations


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
        _, reward, terminated, _, info_practice = env.step([WAIT, WAIT], active=[False, True])
        self.assertEqual(reward[1], 0)
        self.assertFalse(terminated[1])
        self.assertEqual(info_practice["finished"], {})

        # Verify stage-1 finished summary & frame status when depth < stage_count.
        env.set_depth(1)
        env.reset(seed=2, mask=[True, False])
        for tick in range(1, 9):
            forward = int(3 <= tick <= 8)
            env.step([[forward, 0, int(tick == 8), forward, 0, 3, 0], WAIT], active=[True, False])
        env.step([long_wait, WAIT], active=[True, False])
        _, _, term_stage, _, info_stage = env.step([long_wait, WAIT], active=[True, False])
        self.assertTrue(term_stage[0])
        self.assertEqual(info_stage["status"][0], "success")
        episode, frames = info_stage["finished"][0]
        self.assertEqual(episode["status"], "truncated")
        self.assertEqual(frames[-1]["status"], "truncated")
        self.assertEqual(len(frames), episode["ticks"] + 1)
        self.assertTrue(episode["from_spawn"])
        self.assertEqual(episode["highest_landed"], 1)
        self.assertEqual(episode["first_landed_ticks"][0], 19)
        self.assertTrue(np.isfinite(episode["closest_to_next"]))
        self.assertAlmostEqual(episode["route_progress"], 1 / env.stage_count)

    def test_seed_per_slot_respects_mask_and_rejects_ambiguous_reset(self):
        native = ParkourBatch([COURSE, COURSE])
        self.addCleanup(native.close)
        native.reset(seeds=[1, 2])
        native.step([[0, 0, 0, 0, 0, 3]] * 2)
        _, info = native.reset(seeds=[3, 4], mask=[False, True])
        np.testing.assert_array_equal(info["tick"], [1, 0])
        with self.assertRaises(ValueError):
            native.reset(seed=5, seeds=[3, 4])

    def test_ego_landing_features_rotate_with_yaw(self):
        feet = np.array([[0.5, 65.0, 11.5], [0.5, 65.0, 11.5]])
        low = np.array([[3.0, 65.0, 14.0], [3.0, 65.0, 14.0]])
        high = np.array([[4.0, 65.0, 15.0], [4.0, 65.0, 15.0]])
        features = ego_landing_features(feet, np.array([0.0, -45.0]), low, high)
        # Facing +Z (yaw=0): target at (+3, +3) is equally forward and left.
        self.assertAlmostEqual(features[0, 0], features[0, 2], places=6)
        # Facing +45 deg toward (+X, +Z) (yaw=-45): ego_left is 0 and ego_forward > 0.
        self.assertAlmostEqual(features[1, 0], 0.0, places=6)
        self.assertGreater(features[1, 2], 0.0)
        self.assertAlmostEqual(features[1, 6], -features[1, 7], places=6)

    def test_progress_shaping_and_crouch_penalty(self):
        env = self.batch(progress_weight=0.15, crouch_penalty=0.02)
        env.reset(seed=2)
        _, reward_move, *_ = env.step([[1, 0, 0, 1, 0, 3, 0], WAIT])
        self.assertGreater(reward_move[0], 0.0)
        env.reset(seed=2)
        _, reward_crouch, *_ = env.step([[0, 0, 0, 0, 1, 3, 2], WAIT])
        self.assertAlmostEqual(reward_crouch[0], -0.02 * 8, places=6)

    def test_adaptive_entropy_scales_with_discovery_and_success_rate(self):
        class StubBatch:
            depth = 2
            first_landings = {}

        class StubMetrics:
            def __init__(self, sr):
                self.sr = sr

            def report(self):
                return {"success_rate": self.sr}

        class StubEnv:
            def __init__(self, sr):
                self.batch = StubBatch()
                self.metrics = StubMetrics(sr)

        class StubModel:
            ent_coef = 0.0
            env = None

            def get_env(self):
                return self.env

        callback = RecordDurations(adaptive_entropy=True)
        callback.model = StubModel()
        callback.model.env = StubEnv(0.8)
        callback._on_rollout_end()
        self.assertEqual(callback.model.ent_coef, 0.015)
        StubBatch.first_landings = {2: 100}
        callback.model.env = StubEnv(0.25)
        callback._on_rollout_end()
        self.assertEqual(callback.model.ent_coef, 0.006)
        callback.model.env = StubEnv(0.55)
        callback._on_rollout_end()
        self.assertEqual(callback.model.ent_coef, 0.002)
