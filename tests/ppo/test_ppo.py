import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime, evaluate_policy

ROOT = Path(__file__).resolve().parents[2]


class PPOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_runtime()
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.course = (ROOT / "fixtures/courses/two-platform-gap.json").read_text()

    def batch(self, **kwargs):
        batch = ParkourBatch([self.course] * 2, resources=self.resources, **kwargs)
        self.addCleanup(batch.close)
        return batch

    def test_vector_interface_returns_terminal_observation_and_resets(self):
        env = ParkourVecEnv(self.batch(max_ticks=2))
        env.seed(12)
        initial = env.reset()
        self.assertEqual(initial.shape, (2, 421))
        actions = np.zeros((2, 4), dtype=np.int64)
        _, _, done, _ = env.step(actions)
        self.assertFalse(done.any())
        reset, rewards, done, infos = env.step(actions)
        np.testing.assert_array_equal(reset, initial)
        np.testing.assert_array_equal(rewards, [0, 0])
        self.assertTrue(done.all())
        for info in infos:
            self.assertTrue(info["TimeLimit.truncated"])
            self.assertEqual(info["status"], "truncated")
            self.assertEqual(info["terminal_observation"][15], 0.0)
            self.assertEqual(info["episode"], {"r": 0.0, "l": 2})

    def test_ppo_training_checkpoint_and_seeded_evaluation(self):
        env = ParkourVecEnv(self.batch(action_version=2, max_ticks=4))
        model = TimedPPO(
            "MlpPolicy", env, seed=41, device="cpu", n_steps=8, batch_size=8, n_epochs=1,
            policy_kwargs={"net_arch": [8]},
        )
        initial = env.reset()
        actions, _ = model.predict(initial, deterministic=True)
        self.assertEqual(actions.shape, (2, 5))
        self.assertTrue(all(env.action_space.contains(action) for action in actions))
        self.assertTrue(np.isfinite(initial).all())

        before = [p.detach().clone() for p in model.policy.parameters()]
        report = model.learn_window(16, env)
        self.assertEqual(model.num_timesteps, 16)
        self.assertGreater(report["episodes"], 0)
        self.assertEqual([sum(counts) for counts in report["action_counts"]], [16] * 5)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.policy.parameters())))

        evaluation = self.batch(action_version=2, max_ticks=4)
        ids = ["gap", "gap"]
        rng = torch.get_rng_state()
        expected = [evaluate_policy(model, evaluation, ids, 99, mode) for mode in (False, True)]
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "agent.zip"
            model.save(checkpoint)
            loaded = TimedPPO.load(checkpoint, env=env, device="cpu", seed=42)
        self.assertEqual(loaded.num_timesteps, 16)
        self.assertTrue(loaded.policy.optimizer.state)
        for mode, result in zip((False, True), expected):
            self.assertEqual(evaluate_policy(loaded, evaluation, ids, 99, mode), result)
        loaded.learn_window(16, env)
        self.assertEqual(loaded.num_timesteps, 32)
