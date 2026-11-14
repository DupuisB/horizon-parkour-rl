"""Single-threaded Stable-Baselines3 PPO over the public Horizon batch API."""

from collections import Counter
from hashlib import sha256
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
import torch

from . import ParkourBatch
from .approach import TASK, ApproachTaskBatch
from .reward import ApproachRewardBatch
from .takeoff import TASK as TAKEOFF_TASK, TakeoffTaskBatch
from .experimental_rewards import SCORED_DEADLINE

LANDING_TASK = "parkour_landing_v1"


def observation_rows(observations, rows):
    if isinstance(observations, dict):
        return {key: values[rows] for key, values in observations.items()}
    return observations[rows]


def configure_runtime():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class Metrics:
    def __init__(self, sizes, *, shaped=False):
        self.actions = [np.zeros(size, dtype=np.int64) for size in sizes]
        self.outcomes = Counter()
        self.returns = 0.0
        self.ticks = 0
        self.shaped_returns = 0.0 if shaped else None

    def record_actions(self, actions):
        for counts, column in zip(self.actions, actions.T):
            counts += np.bincount(column, minlength=counts.size)

    def record_episodes(self, statuses, returns, ticks, shaped_returns):
        self.outcomes.update(statuses.tolist())
        self.returns += float(np.sum(returns))
        self.ticks += int(np.sum(ticks))
        if self.shaped_returns is not None:
            self.shaped_returns += float(np.sum(shaped_returns))

    def report(self):
        episodes = self.outcomes.total()
        result = {
            "episodes": episodes,
            "outcomes": dict(self.outcomes),
            "success_rate": self.outcomes["success"] / episodes if episodes else None,
            "mean_return": self.returns / episodes if episodes else None,
            "mean_length": self.ticks / episodes if episodes else None,
            "action_counts": [counts.tolist() for counts in self.actions],
        }
        if self.shaped_returns is not None:
            result["mean_shaped_return"] = self.shaped_returns / episodes if episodes else None
        return result


class ParkourVecEnv(VecEnv):
    """SB3 auto-reset and terminal bookkeeping for fixed, synchronous slots."""

    render_mode = None

    def __init__(self, batch, *, num_envs=None):
        self.batch = batch
        super().__init__(batch.num_envs if num_envs is None else num_envs,
                         batch.single_observation_space, batch.single_action_space)
        self.actions = None
        self.returns = np.zeros(self.num_envs)
        self.shaped = isinstance(batch, ApproachRewardBatch)
        self.shaped_returns = np.zeros(self.num_envs) if self.shaped else self.returns
        self.start_window()

    def start_window(self):
        self.metrics = Metrics(self.action_space.nvec, shaped=self.shaped)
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
        self.shaped_returns.fill(0)
        self._reset_seeds()
        self._reset_options()
        return observations

    def step_async(self, actions):
        self.actions = actions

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
        self.returns += info.get("original_reward", rewards)
        if self.shaped:
            self.shaped_returns += rewards
        self.metrics.record_episodes(
            info["status"][done], self.returns[done], info["tick"][done], self.shaped_returns[done],
        )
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
                infos[i]["episode"] = {"r": float(self.shaped_returns[i]), "l": int(info["tick"][i])}
                if self.shaped:
                    infos[i]["episode"]["original_r"] = float(self.returns[i])
                self.reset_infos[i] = {"status": "running", "tick": 0}
            start = perf_counter()
            obs, _ = self._reset_batch(mask=done)
            self.reset_seconds += perf_counter() - start
            self.returns[done] = 0
            self.shaped_returns[done] = 0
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


def make_batch(ids, courses, config, resources, *, track_position=False):
    definitions = [courses[course_id] for course_id in ids]
    kwargs = dict(resources=resources, action_version=config["action_version"], **config["episode"])
    scale = config.get("approach_reward_scale", 0.0)
    task = config.get("task", LANDING_TASK)
    if task == TASK:
        if scale != 0 or kwargs["action_version"] != 1:
            raise ValueError("grounded approach requires v1 actions and its own reward")
        return ApproachTaskBatch(definitions, **kwargs)
    if task == TAKEOFF_TASK:
        if scale != 0 or kwargs["action_version"] != 1:
            raise ValueError("forward takeoff requires v1 actions and its own reward")
        return TakeoffTaskBatch(definitions, **kwargs)
    if task != LANDING_TASK:
        raise ValueError(f"unknown PPO task: {task}")
    if scale != 0:
        return ApproachRewardBatch(definitions, scale=scale, gamma=config["ppo"]["gamma"], **kwargs)
    return ParkourBatch(definitions, track_position=track_position, **kwargs)


def evaluate(batch, ids, predict, seed, *, trace_rows=None):
    """Run one episode per slot. predict receives observations of the active slots."""
    obs, info = batch.reset(seed=seed)
    if trace_rows is not None:
        trace_rows.append((obs, info))
    sizes = batch.single_action_space.nvec
    active = np.ones(batch.num_envs, dtype=bool)
    shaped = isinstance(batch, ApproachRewardBatch)
    metrics = Metrics(sizes, shaped=shaped)
    by_course = {course_id: Metrics(sizes, shaped=shaped) for course_id in dict.fromkeys(ids)}
    masks = {course_id: np.asarray(ids) == course_id for course_id in by_course}
    returns = np.zeros(batch.num_envs)
    shaped_returns = np.zeros(batch.num_envs) if shaped else returns
    actions = np.zeros((batch.num_envs, sizes.size), dtype=np.int64)
    trace = sha256(obs.astype("<f4", copy=False).tobytes())
    while active.any():
        actions[active] = predict(obs[active])
        metrics.record_actions(actions[active])
        for course_id, mask in masks.items():
            by_course[course_id].record_actions(actions[active & mask])
        obs, reward, terminated, truncated, info = batch.step(actions, active=active)
        if trace_rows is not None:
            trace_rows.append((actions.copy(), active.copy(), obs, reward, info))
        original = info.get("original_reward", reward)
        returns += original
        if shaped:
            shaped_returns += reward
        done = active & (terminated | truncated)
        metrics.record_episodes(info["status"][done], returns[done], info["tick"][done], shaped_returns[done])
        for course_id, mask in masks.items():
            finished = done & mask
            by_course[course_id].record_episodes(
                info["status"][finished], returns[finished], info["tick"][finished],
                shaped_returns[finished],
            )
        trace.update(active.tobytes())
        trace.update(actions.astype(np.uint8).tobytes())
        trace.update(obs.astype("<f4", copy=False).tobytes())
        trace.update(original.astype("<f8", copy=False).tobytes())
        trace.update("\0".join(info["status"]).encode())
        active &= ~done
    return {
        **metrics.report(),
        "per_course": {course_id: values.report() for course_id, values in by_course.items()},
        "trace_sha256": trace.hexdigest(),
    }


def evaluate_policy(model, batch, ids, seed, deterministic, *, world_seed=None, trace_rows=None):
    # Periodic evaluation must leave PPO's training random stream intact.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return evaluate(
            batch, ids, lambda obs: model.predict(obs, deterministic=deterministic)[0],
            seed if world_seed is None else world_seed, trace_rows=trace_rows,
        )
