"""Bounded implementation checks only; these do not compare learning quality."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from horizon_parkour.experimental_rewards import (
    GAMMA, GOAL_POTENTIAL, GUIDED_POTENTIAL, ORDERED_LANDING, SCORED_DEADLINE, SPARSE,
)
from horizon_parkour.full_map import AUTONOMOUS_TASK, GUIDED_TASK, POLICY_VERSION, FullMapBatch
from horizon_parkour.ppo import ParkourVecEnv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import overnight_train as worker
import rl_config
from resume_ppo import make_model

PROFILES = ((GUIDED_TASK, SPARSE), (GUIDED_TASK, GUIDED_POTENTIAL),
            (GUIDED_TASK, ORDERED_LANDING), (AUTONOMOUS_TASK, SPARSE),
            (AUTONOMOUS_TASK, GOAL_POTENTIAL))
NEUTRAL = [0, 0, 0, 0, 0, 3]


class StopSegment(BaseCallback):
    def _on_step(self):
        return self.num_timesteps < 2


class ExperimentalPPOTest(TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def batch(self, task, reward, *, position=None, cap=2, cutoff=59, slots=1):
        course = json.loads((ROOT / "fixtures/courses/flat-platform.json").read_text())
        course["route"] = {"version": 1, "targets": [{"x": 0, "y": 63, "z": 1}]}
        if position is not None:
            course["spawn"]["position"] = position
        experimental = reward != "native_sparse_v1"
        batch = FullMapBatch(json.dumps(course), slots, task=task, reward_version=reward,
                             termination_version=SCORED_DEADLINE if experimental else None,
                             max_ticks=cap, fall_below_y=cutoff)
        self.addCleanup(batch.close)
        return batch

    def config(self, steps=2, slots=1):
        return {"seed": 42, "policy_version": POLICY_VERSION,
                "ppo": {"n_steps": steps, "batch_size": steps * slots, "n_epochs": 1,
                        "gamma": GAMMA, "policy_kwargs": {"net_arch": [128, 128]}}}

    def test_fixed_critic_deadline_success_fall_and_last_tick_success(self):
        for task, reward in (*PROFILES, (AUTONOMOUS_TASK, "native_sparse_v1")):
            for case, position, cap, cutoff, status in (
                ("deadline", None, 2, 59, "truncated"),
                ("success", [1.5, 65, 2.5], 12, 59, "success"),
                ("fall", [1.5, 65, -.5], 12, 64, "fell"),
                ("success on deadline", [1.5, 65, 2.5], None, 59, "success"),
            ):
                with self.subTest(task=task, reward=reward, case=case):
                    probe = self.batch(task, reward, position=position, cap=cap or 12, cutoff=cutoff)
                    probe.reset()
                    for steps in range(1, 13):
                        terminal, paid, term, trunc, info = probe.step([NEUTRAL])
                        if term[0] or trunc[0]:
                            break
                    self.assertEqual(info["status"][0], status)
                    if cap is None:
                        # The second run shortens the cap to the observed success tick.
                        # Its native pose is identical, but its remaining-time channel is zero.
                        terminal["player"][:, 14] = 0
                    batch = self.batch(task, reward, position=position, cap=cap or steps, cutoff=cutoff)
                    env = ParkourVecEnv(batch)
                    model = make_model(self.config(steps), env)
                    _, callback = model._setup_learn(steps)
                    captured = []
                    real_step = env.step_wait

                    def capture():
                        result = real_step()
                        if result[2][0]:
                            # SB3 can add timeout value in place after env.step returns.
                            captured.append((result[0], result[1].copy(), result[2], result[3]))
                        return result

                    def forward(obs):
                        return torch.tensor([NEUTRAL]), torch.zeros(1), torch.zeros(1)

                    def value(obs):
                        return torch.where(obs["player"][:, 14] == 1, 7.0, 2.0)

                    with (patch.object(env, "step_wait", side_effect=capture),
                          patch.object(model.policy, "forward", side_effect=forward),
                          patch.object(model.policy, "predict_values", side_effect=value)):
                        model.collect_rollouts(env, callback, model.rollout_buffer, steps)
                    reset, rewards, done, (final,) = captured[0]
                    bootstrap = reward == "native_sparse_v1" and status == "truncated"
                    self.assertTrue(done[0])
                    self.assertEqual(final["status"], status)
                    self.assertEqual(final["TimeLimit.truncated"], bootstrap)
                    self.assertEqual(final.get("termination_version"), None if reward == "native_sparse_v1" else SCORED_DEADLINE)
                    for key in terminal:
                        np.testing.assert_array_equal(final["terminal_observation"][key], terminal[key][0])
                    self.assertEqual(reset["player"][0, 14], 1)
                    self.assertAlmostEqual(rewards[0], paid[0], places=6)
                    target = paid[0] + (GAMMA * 2 if bootstrap else 0)
                    self.assertAlmostEqual(model.rollout_buffer.rewards[steps - 1, 0], target, places=5)
                    self.assertAlmostEqual(model.rollout_buffer.returns[steps - 1, 0], target, places=5)

    def test_segment_stop_retains_nonterminal_potential_and_has_no_deadline_cost(self):
        for task, reward in PROFILES:
            batch = self.batch(task, reward, cap=12)
            env = ParkourVecEnv(batch)
            model = make_model(self.config(4), env)
            with patch.object(model.policy, "forward", return_value=(torch.tensor([NEUTRAL]),
                                                                      torch.zeros(1), torch.zeros(1))):
                model.learn(total_timesteps=4, callback=StopSegment())
            self.assertEqual(model.num_timesteps, 2)
            self.assertEqual(model._n_updates, 0)
            self.assertEqual(env.metrics.outcomes.total(), 0)
            self.assertEqual(batch.attempts[0].components["deadline"], 0)
            if reward == GUIDED_POTENTIAL:
                self.assertGreater(batch.attempts[0].potential, 0)
            self.assertEqual(batch.attempts[0].next_target, 0)

    def test_each_profile_updates_gradients_and_restores_checkpoint_and_adam(self):
        for task, reward in PROFILES:
            with self.subTest(task=task, reward=reward):
                batch = self.batch(task, reward, slots=2)
                env = ParkourVecEnv(batch)
                config = self.config(slots=2)
                metadata = {rl_config.IDENTITY: "a" * 64, "action_version": 7, "observation_version": 6,
                            "reward_version": reward, "termination_version": SCORED_DEADLINE}
                model = worker.restore(config, env, metadata, None)
                variables = {name: tensor.detach().clone() for name, tensor in model.policy.named_parameters()}
                model.learn(total_timesteps=4)
                for prefix in ("features_extractor.block_mlp", "features_extractor.query",
                               "features_extractor.attention", "features_extractor.local", "features_extractor.state"):
                    selected = [(name, tensor) for name, tensor in model.policy.named_parameters() if name.startswith(prefix)]
                    self.assertTrue(selected, prefix)
                    self.assertTrue(all(tensor.grad is not None and torch.isfinite(tensor.grad).all()
                                        for _, tensor in selected), prefix)
                    self.assertTrue(any(not torch.equal(variables[name], tensor) for name, tensor in selected), prefix)
                self.assertTrue(all(torch.isfinite(tensor).all() for tensor in model.policy.parameters()))
                self.assertTrue(all(int(state["step"].item()) == 1 for state in model.policy.optimizer.state.values()))
                model.parkour_trained_ticks = 4
                with TemporaryDirectory() as scratch:
                    root = Path(scratch).resolve()
                    relative = "checkpoints/ticks-000000000004.zip"
                    path = root / relative
                    path.parent.mkdir()
                    model.save(path)
                    row = {"checkpoint": relative, "sha256": worker.digest(path), "trained_ticks": 4, "model_ticks": 4}
                    resume = (root, row, False, metadata[rl_config.IDENTITY])
                    restored = worker.restore(config, env, metadata, resume)
                    obs = env.reset()
                    np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0],
                                                  model.predict(obs, deterministic=True)[0])
                    for parameter, saved in zip(model.policy.parameters(), restored.policy.parameters()):
                        torch.testing.assert_close(parameter, saved, rtol=0, atol=0)
                        for key, original in model.policy.optimizer.state[parameter].items():
                            torch.testing.assert_close(original, restored.policy.optimizer.state[saved][key], rtol=0, atol=0)
                    for wrong in ({"termination_version": "scored_deadline_v2"}, {"reward_version": "native_sparse_v1"}):
                        with self.assertRaisesRegex(ValueError, "semantics mismatch"):
                            worker.restore(config, env, {**metadata, **wrong}, resume)
                    with self.assertRaisesRegex(ValueError, "resolved config identity mismatch"):
                        worker.restore(config, env, metadata, (root, row, False, "b" * 64))

    def test_termination_and_reward_transfer_rejected_before_checkpoint_deserialization(self):
        parent = {"task": {"version": AUTONOMOUS_TASK}, "reward": {"version": SPARSE},
                  "termination": {"version": SCORED_DEADLINE}, "training": {"seed": 42}}
        for group, version in (("termination", "scored_deadline_v2"), ("reward", GOAL_POTENTIAL)):
            child = deepcopy(parent)
            child[group]["version"] = version
            with (patch.object(worker, "resume_record", return_value=(Path.cwd(), {}, {"physics_manifest": {}})),
                  patch.object(rl_config, "parent_payload", return_value=parent),
                  patch.object(worker.TimedPPO, "load") as loader):
                with self.assertRaisesRegex(ValueError, "resume resolved config compatibility mismatch"):
                    worker.prepare_resume({"resume": {}}, {}, child)
                loader.assert_not_called()
        before = {"physics_manifest": {}, "termination_version": "scored_deadline_v2"}
        with (patch.object(worker, "resume_record", return_value=(Path.cwd(), {}, before)),
              patch.object(rl_config, "parent_payload", return_value=parent),
              patch.object(worker.TimedPPO, "load") as loader):
            with self.assertRaisesRegex(ValueError, "resume provenance mismatch: termination_version"):
                worker.prepare_resume({"resume": {}}, {"termination_version": SCORED_DEADLINE}, parent)
            loader.assert_not_called()
