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
    def __init__(self, *, adaptive_entropy=False, explore_ent_coef=0.015,
                 mid_ent_coef=0.006, sharpen_ent_coef=0.002):
        super().__init__()
        self.adaptive_entropy = adaptive_entropy
        self.explore_ent_coef = explore_ent_coef
        self.mid_ent_coef = mid_ent_coef
        self.sharpen_ent_coef = sharpen_ent_coef

    def _on_step(self):
        # SB3 calls this after VecEnv.step and before storing the same decision.
        buffer = self.model.rollout_buffer
        buffer.durations[buffer.pos] = self.training_env.batch.last_durations
        return True

    def _on_rollout_end(self):
        if not self.adaptive_entropy:
            return
        batch = self.training_env.batch
        if batch.depth not in batch.first_landings:
            self.model.ent_coef = self.explore_ent_coef
            return
        success_rate = self.training_env.metrics.report().get("success_rate") or 0.0
        if success_rate >= 0.5:
            self.model.ent_coef = self.sharpen_ent_coef
        elif success_rate >= 0.15:
            self.model.ent_coef = self.mid_ent_coef
        else:
            self.model.ent_coef = self.explore_ent_coef


def make_model(env, seed):
    return TimedPPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=64,
                    batch_size=256, n_epochs=4, gamma=0.995, gae_lambda=0.95,
                    learning_rate=0.0003, ent_coef=0.015, policy_kwargs={"net_arch": [128, 128]},
                    rollout_buffer_class=NativeTickBuffer)
