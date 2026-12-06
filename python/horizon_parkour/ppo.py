"""Single-threaded Stable-Baselines3 PPO over the public Horizon batch API."""

from collections import Counter
from time import perf_counter

import numpy as np
from gymnasium.spaces import Discrete
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
import torch

from .experimental_rewards import SCORED_DEADLINE


def observation_rows(observations, rows):
    if isinstance(observations, dict):
        return {key: values[rows] for key, values in observations.items()}
    return observations[rows]


def configure_runtime():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class Metrics:
    def __init__(self, sizes):
        self.actions = [np.zeros(size, dtype=np.int64) for size in sizes]
        self.outcomes = Counter()
        self.returns = 0.0
        self.ticks = 0

    def record_actions(self, actions):
        for counts, column in zip(self.actions, actions.T):
            counts += np.bincount(column, minlength=counts.size)

    def record_episodes(self, statuses, returns, ticks):
        self.outcomes.update(statuses.tolist())
        self.returns += float(np.sum(returns))
        self.ticks += int(np.sum(ticks))

    def report(self):
        episodes = self.outcomes.total()
        return {
            "episodes": episodes,
            "outcomes": dict(self.outcomes),
            "success_rate": self.outcomes["success"] / episodes if episodes else None,
            "mean_return": self.returns / episodes if episodes else None,
            "mean_length": self.ticks / episodes if episodes else None,
            "action_counts": [counts.tolist() for counts in self.actions],
        }


class ParkourVecEnv(VecEnv):
    """SB3 auto-reset and terminal bookkeeping for fixed, synchronous slots."""

    render_mode = None

    def __init__(self, batch, *, num_envs=None, action_vocabulary=None):
        self.batch = batch
        self.action_vocabulary = action_vocabulary
        action_space = batch.single_action_space
        if action_vocabulary is not None:
            self.action_vocabulary = np.asarray(action_vocabulary)
            if (self.action_vocabulary.ndim != 2 or not len(self.action_vocabulary)
                    or not all(action_space.contains(packet) for packet in self.action_vocabulary)):
                raise ValueError("expected a vocabulary of native action packets")
            action_space = Discrete(len(self.action_vocabulary))
        super().__init__(batch.num_envs if num_envs is None else num_envs,
                         batch.single_observation_space, action_space)
        self.actions = None
        self.returns = np.zeros(self.num_envs)
        self.start_window()

    def start_window(self):
        self.metrics = Metrics(self.batch.single_action_space.nvec)
        self.step_seconds = 0.0
        self.reset_seconds = 0.0

    def reset(self):
        if any(self._options):
            raise ValueError("Horizon does not accept reset options")
        self.actions = None
        start = perf_counter()
        observations, info = self._reset_batch(seed=self._seeds[0])
        self.reset_seconds += perf_counter() - start
        self.reset_infos = [{"status": str(status), "tick": 0} for status in info["status"]]
        self.returns.fill(0)
        self._reset_seeds()
        self._reset_options()
        return observations

    def step_async(self, actions):
        if self.action_vocabulary is None:
            self.actions = actions
        else:
            indices = np.asarray(actions).reshape(-1)
            if (len(indices) != self.num_envs or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or np.any(indices >= len(self.action_vocabulary))):
                raise ValueError("expected one valid vocabulary index per slot")
            self.actions = self.action_vocabulary[indices]

    def _reset_batch(self, **kwargs):
        return self.batch.reset(**kwargs)

    def _step_batch(self, actions):
        return self.batch.step(actions)

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError("call step_async before step_wait")
        actions, self.actions = self.actions, None
        start = perf_counter()
        obs, rewards, terminated, truncated, info = self._step_batch(actions)
        self.step_seconds += perf_counter() - start
        done = terminated | truncated
        self.metrics.record_actions(actions)
        self.returns += rewards
        self.metrics.record_episodes(info["status"][done], self.returns[done], info["tick"][done])
        scored = getattr(self.batch, "termination_version", None) == SCORED_DEADLINE
        infos = [{"status": str(status), "tick": int(tick),
                  "TimeLimit.truncated": bool(timeout) and not scored,
                  **({"termination_version": SCORED_DEADLINE} if scored else {})}
                 for status, tick, timeout in zip(info["status"], info["tick"], truncated)]
        if done.any():
            for i in np.flatnonzero(done):
                terminal = observation_rows(obs, i)
                if isinstance(terminal, dict):
                    terminal = {key: value.copy() for key, value in terminal.items()}
                else:
                    terminal = terminal.copy()
                infos[i]["terminal_observation"] = terminal
                infos[i]["episode"] = {"r": float(self.returns[i]), "l": int(info["tick"][i])}
                self.reset_infos[i] = {"status": "running", "tick": 0}
            start = perf_counter()
            obs, _ = self._reset_batch(mask=done)
            self.reset_seconds += perf_counter() - start
            self.returns[done] = 0
        return obs, rewards.astype(np.float32), done, infos

    def close(self):
        self.batch.close()

    def get_attr(self, attr_name, indices=None):
        value = getattr(self, attr_name)
        return [value for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("Horizon vector slots have a fixed configuration")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("Horizon vector slots have no individual Gymnasium methods")


class TimedPPO(PPO):
    optimization_seconds = 0.0

    def train(self):
        start = perf_counter()
        super().train()
        self.optimization_seconds += perf_counter() - start

    def learn_window(self, steps, env, *, callback=None):
        env.start_window()
        self.optimization_seconds = 0.0
        policy_seconds = 0.0
        inference_start = 0.0

        def before_forward(*_):
            nonlocal inference_start
            inference_start = perf_counter()

        def after_forward(*_):
            nonlocal policy_seconds
            policy_seconds += perf_counter() - inference_start

        before = self.policy.register_forward_pre_hook(before_forward)
        after = self.policy.register_forward_hook(after_forward)
        start = perf_counter()
        initial_tick = self.num_timesteps
        try:
            self.learn(steps, reset_num_timesteps=False, callback=callback)
        finally:
            before.remove()
            after.remove()
        elapsed = perf_counter() - start
        steps = self.num_timesteps - initial_tick
        return {
            **env.metrics.report(),
            "timesteps": steps,
            "seconds": elapsed,
            "training_ticks_per_second": steps / elapsed,
            "environment_ticks_per_second": steps / env.step_seconds if env.step_seconds else 0.0,
            "environment_step_seconds": env.step_seconds,
            "environment_reset_seconds": env.reset_seconds,
            "policy_forward_seconds": policy_seconds,
            "optimization_seconds": self.optimization_seconds,
            "last_update": {
                key.removeprefix("train/"): float(value) if np.isfinite(value) else None
                for key, value in self.logger.name_to_value.items() if key.startswith("train/")
            },
        }
