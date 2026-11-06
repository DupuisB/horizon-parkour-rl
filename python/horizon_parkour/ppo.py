"""Single-threaded Stable-Baselines3 PPO over the public Horizon batch API."""

from collections import Counter
from hashlib import sha256
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
import torch

from . import ParkourBatch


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

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.num_envs, batch.single_observation_space, batch.single_action_space)
        self.actions = None
        self.returns = np.zeros(self.num_envs)
        self.start_window()

    def start_window(self):
        self.metrics = Metrics(self.action_space.nvec)
        self.step_seconds = 0.0
        self.reset_seconds = 0.0

    def reset(self):
        if any(self._options):
            raise ValueError("Horizon does not accept reset options")
        self.actions = None
        start = perf_counter()
        observations, info = self.batch.reset(seed=self._seeds[0])
        self.reset_seconds += perf_counter() - start
        self.reset_infos = [{"status": str(status), "tick": 0} for status in info["status"]]
        self.returns.fill(0)
        self._reset_seeds()
        self._reset_options()
        return observations

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError("call step_async before step_wait")
        actions, self.actions = self.actions, None
        start = perf_counter()
        obs, rewards, terminated, truncated, info = self.batch.step(actions)
        self.step_seconds += perf_counter() - start
        done = terminated | truncated
        self.metrics.record_actions(actions)
        self.returns += rewards
        self.metrics.record_episodes(info["status"][done], self.returns[done], info["tick"][done])
        infos = [{"status": str(status), "tick": int(tick), "TimeLimit.truncated": bool(timeout)}
                 for status, tick, timeout in zip(info["status"], info["tick"], truncated)]
        if done.any():
            for i in np.flatnonzero(done):
                infos[i]["terminal_observation"] = obs[i].copy()
                infos[i]["episode"] = {"r": float(self.returns[i]), "l": int(info["tick"][i])}
                self.reset_infos[i] = {"status": "running", "tick": 0}
            start = perf_counter()
            obs, _ = self.batch.reset(mask=done)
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

    def learn_window(self, steps, env):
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
        try:
            self.learn(steps, reset_num_timesteps=False)
        finally:
            before.remove()
            after.remove()
        elapsed = perf_counter() - start
        return {
            **env.metrics.report(),
            "timesteps": steps,
            "seconds": elapsed,
            "training_ticks_per_second": steps / elapsed,
            "environment_ticks_per_second": steps / env.step_seconds,
            "environment_step_seconds": env.step_seconds,
            "environment_reset_seconds": env.reset_seconds,
            "policy_forward_seconds": policy_seconds,
            "optimization_seconds": self.optimization_seconds,
            "last_update": {
                key.removeprefix("train/"): float(value) if np.isfinite(value) else None
                for key, value in self.logger.name_to_value.items() if key.startswith("train/")
            },
        }


def make_batch(ids, courses, config, resources):
    return ParkourBatch(
        [courses[course_id] for course_id in ids], resources=resources,
        action_version=config["action_version"], **config["episode"],
    )


def evaluate(batch, ids, predict, seed):
    """Run one episode per slot. predict receives observations of the active slots."""
    obs, _ = batch.reset(seed=seed)
    sizes = batch.single_action_space.nvec
    active = np.ones(batch.num_envs, dtype=bool)
    metrics = Metrics(sizes)
    by_course = {course_id: Metrics(sizes) for course_id in dict.fromkeys(ids)}
    masks = {course_id: np.asarray(ids) == course_id for course_id in by_course}
    returns = np.zeros(batch.num_envs)
    actions = np.zeros((batch.num_envs, sizes.size), dtype=np.int64)
    trace = sha256(obs.astype("<f4", copy=False).tobytes())
    while active.any():
        actions[active] = predict(obs[active])
        metrics.record_actions(actions[active])
        for course_id, mask in masks.items():
            by_course[course_id].record_actions(actions[active & mask])
        obs, reward, terminated, truncated, info = batch.step(actions, active=active)
        returns += reward
        done = active & (terminated | truncated)
        metrics.record_episodes(info["status"][done], returns[done], info["tick"][done])
        for course_id, mask in masks.items():
            finished = done & mask
            by_course[course_id].record_episodes(
                info["status"][finished], returns[finished], info["tick"][finished],
            )
        trace.update(active.tobytes())
        trace.update(actions.astype(np.uint8).tobytes())
        trace.update(obs.astype("<f4", copy=False).tobytes())
        trace.update(reward.astype("<f8", copy=False).tobytes())
        trace.update("\0".join(info["status"]).encode())
        active &= ~done
    return {
        **metrics.report(),
        "per_course": {course_id: values.report() for course_id, values in by_course.items()},
        "trace_sha256": trace.hexdigest(),
    }


def evaluate_policy(model, batch, ids, seed, deterministic):
    # Periodic evaluation must leave PPO's training random stream intact.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return evaluate(batch, ids, lambda obs: model.predict(obs, deterministic=deterministic)[0], seed)
