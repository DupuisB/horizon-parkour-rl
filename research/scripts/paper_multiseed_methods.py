"""Matched full-map policies and the observation-only benchmark controllers."""

from contextlib import nullcontext
from typing import Any, cast

from gymnasium import spaces
import numpy as np
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import obs_as_tensor
import torch

from horizon_parkour import ACTION_SIZES
from horizon_parkour.experimental_rewards import GAMMA
from horizon_parkour.map_policy import FullMapExtractorV2, FullMapPolicyV2


SLOTS = 8
ROLLOUT_STEPS = 128
ROLLOUT_TICKS = SLOTS * ROLLOUT_STEPS
BATCH_SIZE = 256
LEARNING_RATE = 0.0003
ENTROPY = 0.015
PPO_KWARGS: dict[str, Any] = {
    "n_steps": ROLLOUT_STEPS, "learning_rate": LEARNING_RATE, "ent_coef": ENTROPY, "gae_lambda": 0.95,
    "batch_size": BATCH_SIZE, "n_epochs": 4, "clip_range": 0.2,
}
A2C_STEPS = 5
A2C_RECIPES: dict[str, dict[str, Any]] = {
    "adam-entropy": {"n_steps": A2C_STEPS, "learning_rate": LEARNING_RATE, "ent_coef": ENTROPY,
                     "gae_lambda": 0.95, "normalize_advantage": True, "use_rms_prop": False},
    "adam": {"n_steps": A2C_STEPS, "learning_rate": LEARNING_RATE, "ent_coef": 0.0,
             "gae_lambda": 0.95, "normalize_advantage": True, "use_rms_prop": False},
    "rmsprop": {"n_steps": A2C_STEPS, "learning_rate": 7e-4, "ent_coef": 0.0, "gae_lambda": 1.0,
                "normalize_advantage": False, "use_rms_prop": True, "rms_prop_eps": 1e-5},
}
YAW_DEGREES = np.array([-15, -6, -2, 0, 2, 6, 15])
STATIC_KEYS = ("blocks", "valid_blocks")
# Course-independent keyboard prior, shared by all three learned methods and both reward arms.
ACTION_PRIOR = (
    (0.20, 0.60, 0.20), (0.70, 0.15, 0.15), (0.55, 0.45), (0.25, 0.75),
    (0.92, 0.08), (0.03, 0.09, 0.18, 0.40, 0.18, 0.09, 0.03),
)


class FixedCourseRolloutBuffer(DictRolloutBuffer):
    """Store immutable geometry once and expand the original v6 tensors when sampling."""

    def __init__(self, buffer_size, observation_space, action_space, **kwargs):
        dynamic_space = spaces.Dict({key: field for key, field in observation_space.spaces.items()
                                    if key not in STATIC_KEYS})
        self.geometry: dict[str, torch.Tensor] = {}
        super().__init__(buffer_size, dynamic_space, action_space, **kwargs)

    def add(self, obs, action, reward, episode_start, value, log_prob):
        if not self.geometry:
            for key in STATIC_KEYS:
                if not np.all(obs[key] == obs[key][0]):
                    raise ValueError("fixed-course rollout slots must share one course map")
                self.geometry[key] = self.to_torch(obs[key][0])
        super().add(obs, action, reward, episode_start, value, log_prob)

    def _get_samples(self, batch_inds, env=None):
        sample = super()._get_samples(batch_inds, env)
        sample.observations.update({key: row.expand(len(batch_inds), *row.shape) for key, row in self.geometry.items()})
        return sample


def policy_kwargs():
    return {"net_arch": [128, 128], "features_extractor_class": FullMapExtractorV2}


def initialize_action_bias(policy):
    with torch.no_grad():
        prior = torch.as_tensor([prob for head in ACTION_PRIOR for prob in head], dtype=policy.action_net.bias.dtype)
        policy.action_net.bias.copy_(prior.log())


def make_sb3(method, env, seed, *, a2c_recipe=None, rollout_buffer_class=FixedCourseRolloutBuffer) -> PPO | A2C:
    if method == "ppo":
        algorithm, extra = PPO, PPO_KWARGS
    elif method == "a2c" and a2c_recipe in A2C_RECIPES:
        algorithm, extra = A2C, A2C_RECIPES[a2c_recipe]
    else:
        raise ValueError(f"unknown benchmark learner or A2C recipe: {method}, {a2c_recipe}")
    model = algorithm(
        FullMapPolicyV2, env, seed=seed, device="cpu", policy_kwargs=policy_kwargs(),
        gamma=GAMMA, vf_coef=0.5, max_grad_norm=0.5, rollout_buffer_class=rollout_buffer_class, **extra,
    )
    initialize_action_bias(cast(ActorCriticPolicy, model.policy))
    return model


def scripted_actions(obs):
    """Aim at the visible objective and jump when the projected next step leaves support."""
    player = obs["player"]
    hint = obs["route_hint"]
    # Exact X/Z center of the current target (Guided) or finish (Autonomous).
    target = np.where(hint[:, :1] > 0, hint[:, 2:], obs["finish"])
    dx = (target[:, 6] + target[:, 7]) / 2
    dz = (target[:, 9] + target[:, 10]) / 2
    yaw = np.degrees(np.arctan2(player[:, 5], player[:, 6]))
    desired = np.degrees(np.arctan2(-dx, dz))
    error = (desired - yaw + 180) % 360 - 180
    # Estimate short lookahead from heading and velocity, then test the public local grid.
    radians = np.radians(desired)
    lookahead = np.clip(player[:, 2] * 1.5, 0.25, 0.50)
    x = np.floor(player[:, 15] - np.sin(radians) * lookahead).astype(int) + 4
    z = np.floor(player[:, 17] + np.cos(radians) * lookahead).astype(int) + 4
    support_ahead = obs["local"][np.arange(len(player)), 2, z, x].astype(bool)
    aligned = np.abs(error) <= 22.5
    grounded = player[:, 3].astype(bool)
    vx = player[:, 0] * player[:, 6] - player[:, 2] * player[:, 5]
    vz = player[:, 0] * player[:, 5] + player[:, 2] * player[:, 6]
    # Release forward when already on a plausible landing trajectory to avoid overshooting.
    inside_landing = ((target[:, 6] <= 2 * vx) & (2 * vx <= target[:, 7])
                      & (target[:, 9] <= 2 * vz) & (2 * vz <= target[:, 10]))
    forward = np.where(grounded, aligned, ~inside_landing & (np.abs(error) < 60))
    jump = grounded & aligned & player[:, 8].astype(bool) & ~support_ahead
    turn = np.abs(error[:, None] - YAW_DEGREES).argmin(axis=1)
    zeros = np.zeros(len(player), dtype=np.int64)
    return np.column_stack((forward, zeros, jump, forward, zeros, turn)).astype(np.int64)


def random_actions(count, rng, greedy):
    # Uniform heads have tied modes. Use the first action in each head for the greedy attempt.
    if greedy:
        return np.zeros((count, len(ACTION_SIZES)), dtype=np.int64)
    return rng.integers(0, ACTION_SIZES, size=(count, len(ACTION_SIZES)), dtype=np.int64)


def reward_to_go(rewards):
    values = np.empty(len(rewards), dtype=np.float32)
    following = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        following = float(rewards[i]) + GAMMA * following
        values[i] = following
    return values


def policy_actions(policy, obs, greedy):
    """Equivalent to SB3 predict for vectorized MultiDiscrete, without copying v6 map padding."""
    policy.set_training_mode(False)
    with torch.no_grad():
        distribution = policy.get_distribution(obs_as_tensor(obs, policy.device))
        return distribution.get_actions(deterministic=greedy).cpu().numpy()


class Reinforce:
    """Episodic Monte Carlo policy gradient using the released SB3 actor and heads."""

    def __init__(self, batch, seed):
        torch.manual_seed(seed)
        self.batch = batch
        self.policy: ActorCriticPolicy = FullMapPolicyV2(
            batch.single_observation_space, batch.single_action_space,
            lambda _: LEARNING_RATE, **policy_kwargs(),
        )
        initialize_action_bias(self.policy)
        self.num_timesteps = 0
        self.baseline = 0.0
        self.second_moment = 1.0
        self.episode_count = 0
        self.discarded_ticks = 0

    def save(self, path):
        torch.save({"policy": self.policy.state_dict(), "optimizer": self.policy.optimizer.state_dict(),
                    "baseline": self.baseline, "second_moment": self.second_moment,
                    "num_timesteps": self.num_timesteps}, path)

    def learn_to(self, target_tick, seed):
        batch = self.batch
        # Preserve each slot's seeded world across optimizer updates and checkpoints.
        seed = seed if self.num_timesteps == 0 else None
        while self.num_timesteps < target_tick:
            collecting = np.ones(batch.num_envs, dtype=bool)
            obs, _ = batch.reset(seed=seed)
            seed = None
            paths: list[list] = [[] for _ in range(batch.num_envs)]
            episodes = []
            stored_ticks = 0
            static = {key: obs[key][0] for key in STATIC_KEYS}
            while collecting.any() and self.num_timesteps < target_tick:
                slots = np.flatnonzero(collecting)[:target_tick - self.num_timesteps]
                active = np.zeros_like(collecting)
                active[slots] = True
                rows = {key: value[slots] for key, value in obs.items()}
                actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
                actions[slots] = policy_actions(self.policy, rows, False)
                following, rewards, term, trunc, _ = batch.step(actions, active=active)
                stored_ticks += len(slots)
                self.num_timesteps += len(slots)
                for index, slot in enumerate(slots):
                    observations = {key: value[index] for key, value in rows.items() if key not in STATIC_KEYS}
                    paths[slot].append((observations, actions[slot], rewards[slot]))
                done = term | trunc
                for slot in np.flatnonzero(active & done):
                    episodes.append(paths[slot])
                    paths[slot] = []
                reset = active & done
                if stored_ticks >= ROLLOUT_TICKS:
                    collecting &= ~reset
                elif reset.any() and self.num_timesteps < target_tick:
                    following, _ = batch.reset(mask=reset)
                obs = following
            self.discarded_ticks += sum(map(len, paths))
            if episodes:
                self.update(episodes, static)

    def update(self, episodes, static):
        """One optimizer step over complete current-policy episodes, with no bootstrap."""
        self.policy.set_training_mode(True)
        self.policy.optimizer.zero_grad()
        rows = [row for episode in episodes for row in episode]
        returns = np.concatenate([reward_to_go([row[2] for row in path]) for path in episodes])
        discount = np.concatenate([GAMMA ** np.arange(len(path), dtype=np.float32) for path in episodes])
        std = max((max(0.0, self.second_moment - self.baseline**2))**0.5, 0.1)
        weights = (returns - self.baseline) / std * discount
        for start in range(0, len(rows), BATCH_SIZE):
            stop = start + BATCH_SIZE
            observations, actions, _ = zip(*rows[start:stop])
            obs = {key: np.stack([row[key] for row in observations]) for key in observations[0]}
            for key, value in static.items():
                obs[key] = np.repeat(value[None, ...], len(actions), axis=0)
            dist = self.policy.get_distribution(obs_as_tensor(obs, self.policy.device))
            log_prob = dist.log_prob(torch.as_tensor(np.stack(actions)))
            entropy = dist.entropy()
            assert entropy is not None
            loss = -(log_prob * torch.as_tensor(weights[start:stop])).sum() / len(episodes)
            loss -= ENTROPY * entropy.sum() / len(rows)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        self.policy.optimizer.step()
        # The current batch only updates moments for the next optimizer step.
        self.baseline = 0.9 * self.baseline + 0.1 * float(returns.mean())
        self.second_moment = 0.9 * self.second_moment + 0.1 * float(np.square(returns).mean())
        self.episode_count += len(episodes)


def evaluation_actions(method, model, rng, greedy):
    if method == "random":
        return lambda obs: random_actions(len(obs["player"]), rng, greedy)
    if method == "scripted":
        return scripted_actions
    return lambda obs: policy_actions(cast(ActorCriticPolicy, model.policy), obs, greedy)


def evaluation_rng(method):
    return nullcontext() if method in ("random", "scripted") else torch.random.fork_rng(devices=[])
