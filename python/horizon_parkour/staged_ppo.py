"""Stable-Baselines3 PPO with Bellman and GAE discounts in Horizon ticks."""

import numpy as np
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback

from .ppo import TimedPPO


class NativeTickBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.durations = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)

    def compute_returns_and_advantage(self, last_values, dones):
        if np.any(self.durations <= 0):
            raise RuntimeError("every rollout decision needs a positive native duration")
        discounts = np.power(self.gamma, self.durations, dtype=np.float32)
        traces = np.power(self.gamma * self.gae_lambda, self.durations, dtype=np.float32)
        continuation = 1.0 - dones.astype(np.float32)
        next_values = last_values.detach().cpu().numpy().flatten()
        gae = np.zeros(self.n_envs, dtype=np.float32)
        for step in reversed(range(self.buffer_size)):
            delta = self.rewards[step] + discounts[step] * continuation * next_values - self.values[step]
            gae = delta + traces[step] * continuation * gae
            self.advantages[step] = gae
            continuation = 1.0 - self.episode_starts[step]
            next_values = self.values[step]
        self.returns = self.advantages + self.values


class RecordDurations(BaseCallback):
    def _on_step(self):
        # SB3 calls this after VecEnv.step and before storing the same decision.
        buffer = self.model.rollout_buffer
        buffer.durations[buffer.pos] = self.training_env.batch.last_durations
        return True


def make_model(env, seed):
    return TimedPPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=32,
                    batch_size=128, n_epochs=4, gamma=0.995, gae_lambda=0.95,
                    learning_rate=0.0003, ent_coef=0.015, policy_kwargs={"net_arch": [64, 64]},
                    rollout_buffer_class=NativeTickBuffer)
