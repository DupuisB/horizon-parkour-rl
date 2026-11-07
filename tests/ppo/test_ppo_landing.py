"""Native-task compatibility and end-to-end behavior of the archived M6a5 model."""

import os
from pathlib import Path
import runpy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.save_util import load_from_zip_file

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.ppo import ParkourVecEnv, evaluate_policy, make_batch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/m6a5-evidence"
EVIDENCE = ROOT / "experiments/m6a6-evidence/frozen/evaluation.json"


class LandingPPOTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trainer = runpy.run_path(str(ROOT / "scripts/train-ppo.py"))
        cls.config = cls.trainer["read_json"](ROOT / "experiments/m6a6.json")
        cls.takeoff_config = cls.trainer["read_json"](SOURCE / "config.json")
        cls.courses = cls.trainer["load_courses"](cls.config, ROOT / "target/debug/parkour-benchmark")
        cls.course_id, = cls.courses
        cls.definition = cls.courses[cls.course_id]
        cls.resource_dir = Path(os.environ["HORIZON_RESOURCES"])
        cls.resources = Resources(cls.resource_dir)
        cls.step = cls.takeoff_config["total_timesteps"]
        cls.source = cls.trainer["checkpoint"](SOURCE, cls.step)
        cls.seed = cls.config["eval_seed"]

    def batch(self, slots, **overrides):
        native = ParkourBatch(
            [self.definition] * slots, resources=self.resources, track_position=True, track_movement=True,
            **{**self.config["episode"], **overrides},
        )
        self.addCleanup(native.close)
        return native

    def test_checkpoint_binds_native_env_with_identical_policy_and_adam_state(self):
        metadata = self.trainer["read_json"](SOURCE / "provenance.json")
        metadata["resource_sha256"] = self.trainer["resource_hashes"](self.resource_dir)
        source, step = self.trainer["landing_finetune_source"](SOURCE, self.config, metadata)
        self.assertEqual((source, step), (self.source, self.step))
        with self.assertRaisesRegex(ValueError, "change only the task"):
            self.trainer["landing_finetune_source"](SOURCE, {**self.config, "seed": 0}, metadata)
        ids = [self.course_id] * self.config["slots_per_course"]
        takeoff = make_batch(ids, self.courses, self.takeoff_config, self.resources)
        self.addCleanup(takeoff.close)
        with self.assertRaisesRegex(ValueError, "unwrapped native batch"):
            self.trainer["load_landing_checkpoint"](source, ParkourVecEnv(takeoff), step, self.seed)

        native = make_batch(ids, self.courses, self.config, self.resources)
        self.addCleanup(native.close)
        env = ParkourVecEnv(native)
        self.assertEqual(env.observation_space, takeoff.single_observation_space)
        self.assertEqual(env.observation_space.shape, (421,))
        self.assertEqual(env.action_space, takeoff.single_action_space)
        self.assertEqual(env.action_space.nvec.tolist(), [3, 3, 2, 2])
        model = self.trainer["load_landing_checkpoint"](source, env, step, self.seed)
        saved, params, _ = load_from_zip_file(source, device="cpu")
        self.assertIs(model.get_env(), env)
        self.assertIsNone(model.get_vec_normalize_env())
        self.assertIsNone(model._last_obs)
        self.assertEqual(model._n_updates, saved["_n_updates"])
        self.assertEqual(model.num_timesteps, step)
        self.assertEqual(model.policy.net_arch, {"pi": [64, 64], "vf": [64, 64]})
        self.assertIs(model.policy.activation_fn, torch.nn.Tanh)
        for name, value in self.config["ppo"].items():
            actual = getattr(model, name)
            self.assertEqual(actual(1.0) if callable(actual) else actual, value)
        torch.testing.assert_close(model.policy.state_dict(), params["policy"], rtol=0, atol=0)
        optimizer = model.policy.optimizer.state_dict()
        self.assertTrue(optimizer["state"])
        torch.testing.assert_close(optimizer, params["policy.optimizer"], rtol=0, atol=0)

        obs = env.reset()
        old, _ = takeoff.reset(seed=self.seed)
        np.testing.assert_array_equal(obs, old)
        tensor = torch.as_tensor(obs)
        torch.testing.assert_close(
            preprocess_obs(tensor, model.observation_space, normalize_images=model.policy.normalize_images), tensor,
            rtol=0, atol=0,
        )
        for tick in range(1, 16):
            actions, _ = model.predict(obs, deterministic=True)
            obs, rewards, done, infos = env.step(actions)
            old, _, old_done, _, _ = takeoff.step(actions)
            np.testing.assert_array_equal(obs, old)
            self.assertFalse(done.any())
            self.assertFalse(rewards.any())
            self.assertEqual(infos[0]["tick"], tick)
            self.assertEqual(old_done.all(), tick == 15)

        # Collect one real native rollout with gradient updates disabled.
        steps = model.n_steps * env.num_envs
        with patch.object(model, "train") as optimize:
            report = model.learn_window(steps, env)
        optimize.assert_called_once()
        self.assertEqual(model.num_timesteps, step + steps)
        self.assertEqual([sum(counts) for counts in report["action_counts"]], [steps] * 4)

    def test_frozen_rollout_uses_policy_after_takeoff_and_reproduces_outcomes(self):
        batch = self.batch(64)
        model = self.trainer["TimedPPO"].load(self.source, device="cpu")
        archived = self.trainer["read_json"](EVIDENCE)["controllers"]
        evaluator = runpy.run_path(str(ROOT / "scripts/evaluate-landing.py"))
        for mode in ("greedy", "sampled"):
            rows, predictions = [], []
            original_predict = model.predict

            def record_prediction(*args, **kwargs):
                actions, state = original_predict(*args, **kwargs)
                predictions.append(actions.copy())
                return actions, state

            with patch.object(model, "predict", side_effect=record_prediction) as predict, patch.object(
                batch, "reset", wraps=batch.reset,
            ) as reset:
                metrics = evaluate_policy(model, batch, [self.course_id] * 64, self.seed, mode == "greedy", trace_rows=rows)
            reset.assert_called_once()
            self.assertGreater(predict.call_count, 15)
            for call, previous, current, actions in zip(predict.call_args_list, rows[:-1], rows[1:], predictions, strict=True):
                active = current[1]
                old_obs = previous[0] if len(previous) == 2 else previous[2]
                np.testing.assert_array_equal(call.args[0], old_obs[active])
                np.testing.assert_array_equal(actions, current[0][active])
                self.assertEqual(call.kwargs, {"deterministic": mode == "greedy"})
            self.assertEqual(predict.call_count, len(rows) - 1)
            episodes = evaluator["describe"](rows, self.definition)
            report = evaluator["summarize"](episodes, metrics, batch.single_action_space.nvec)
            self.assertEqual(report, archived[mode])
            self.assertEqual(report["valid_takeoff_rate"], 1)
            self.assertGreater(report["first_flight_actions"]["component_counts"][1][1], 0)

    def test_native_vector_success_fall_and_timeout_keep_terminal_observations(self):
        env = ParkourVecEnv(self.batch(3))
        direct = self.batch(3)
        env.seed(self.seed)
        initial = env.reset()
        direct.reset(seed=self.seed)
        active = np.ones(3, dtype=bool)
        final = {}
        for i in range(40):
            actions = np.array([
                [int(i >= 2), 0, int(i == 8), int(i >= 5)],
                [2, 0, 0, 0],
                [0, 0, 0, 0],
            ])
            obs, rewards, done, infos = env.step(actions)
            raw, native_rewards, terminated, truncated, native_info = direct.step(actions, active=active)
            np.testing.assert_array_equal(rewards[active], native_rewards[active])
            np.testing.assert_array_equal(done[active], (terminated | truncated)[active])
            for slot in np.flatnonzero(active & done):
                info = infos[slot]
                np.testing.assert_array_equal(info["terminal_observation"], raw[slot])
                np.testing.assert_array_equal(obs[slot], initial[slot])
                self.assertEqual(info["TimeLimit.truncated"], truncated[slot])
                self.assertEqual(info["status"], native_info["status"][slot])
                final[slot] = (info["status"], info["episode"]["r"], info["tick"])
            active &= ~done
        self.assertEqual(final[0], ("success", 1, 20))
        self.assertEqual(final[1][:2], ("fell", -1))
        self.assertEqual(final[2], ("truncated", 0, 40))
