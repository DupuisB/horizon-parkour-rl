"""Shared Guided and Autonomous observation v6 over native held controls."""

import json

import gymnasium as gym
import numpy as np

from . import ACTION_SIZES, ACTION_VERSION, ParkourBatch
from . import experimental_rewards as experimental

OBSERVATION_VERSION = 6
GUIDED_TASK = "guided_parkour_v1"
AUTONOMOUS_TASK = "autonomous_parkour_v1"
REWARD_VERSIONS = experimental.VERSIONS
POLICY_VERSION = "sb3_ppo_full_map_v2"
MAX_BLOCKS = 8192
LOCAL_SHAPE = (7, 9, 9)
PLAYER_WIDTH = 18
FINISH_WIDTH = 11
ROUTE_HINT_WIDTH = 2 + FINISH_WIDTH
NEAR_SCALE = 16.0
WIDE_LOG_SCALE = np.log(2.0**32)


def goal_bounds(course):
    goal = course["goal"]
    low = tuple(goal["min"][axis] + (axis == "y") for axis in "xyz")
    high = tuple(goal["max"][axis] + 1 for axis in "xyz")
    return low, high


def rank(episode):
    """Rank native completions first, followed by valid landings and approach."""
    success = episode["status"] == "success"
    return (success, episode["highest_landed"],
            episode["route_progress"], episode["highest_reached"] or 0,
            -episode["closest_to_next"], -episode["ticks"] if success else 0)


def schemas(config):
    if (config.get("action_version"), config.get("observation_version")) != (ACTION_VERSION, OBSERVATION_VERSION):
        raise ValueError("full-map tasks require action v7 and observation v6")
    return ACTION_VERSION, OBSERVATION_VERSION


def observation_space():
    i32 = np.iinfo(np.int32)
    landing_high = np.array([1] * 6 + [np.inf] * 5, dtype=np.float64)
    return gym.spaces.Dict({
        "player": gym.spaces.Box(-1, 1, (PLAYER_WIDTH,), np.float32),
        "player_cell": gym.spaces.Box(i32.min, i32.max, (3,), np.int32),
        "local": gym.spaces.Box(0, 1, LOCAL_SHAPE, np.uint8),
        "finish": gym.spaces.Box(-landing_high, landing_high, dtype=np.float64),
        "blocks": gym.spaces.Box(
            np.broadcast_to(np.array([-30_000_000, -64, -30_000_000, 0], np.int32), (MAX_BLOCKS, 4)),
            np.broadcast_to(np.array([29_999_999, 319, 29_999_999, 2], np.int32), (MAX_BLOCKS, 4)),
            dtype=np.int32,
        ),
        "valid_blocks": gym.spaces.Box(0, 1, (MAX_BLOCKS,), np.uint8),
        "route_hint": gym.spaces.Box(
            np.array([0, 0, *(-landing_high)], np.float64),
            np.array([1, 1, *landing_high], np.float64),
            dtype=np.float64,
        ),
    })


def cell(position):
    return tuple(position[axis] for axis in "xyz")


def replay_frame(slot, obs, info, action=None, parts=None):
    return {
        "tick": int(info["tick"][slot]),
        "status": str(info["status"][slot]),
        "position": info["position"][slot].tolist(),
        "velocity": info["velocity"][slot].tolist(),
        "yaw": float(info["yaw"][slot]),
        "grounded": bool(obs[slot, 3]),
        "jumped": bool(info["jumped"][slot]),
        "action": None if action is None else action[:4],
        "heading": None if action is None else action[-1],
        "crouch": None if action is None else bool(action[4]),
        "landed_on": info["landed_on"][slot],
        "reward_components": parts,
    }


def landing_features(feet, low, high):
    """Near and wide center vectors followed by exact relative top-face bounds."""
    center = (low + high) * 0.5 - feet
    near = np.clip(center / NEAR_SCALE, -1.0, 1.0)
    wide = np.clip(np.sign(center) * np.log1p(np.abs(center)) / WIDE_LOG_SCALE, -1.0, 1.0)
    lower, upper = low - feet, high - feet
    return np.column_stack((near, wide, lower[:, 0], upper[:, 0],
                            lower[:, 1], lower[:, 2], upper[:, 2]))


class FullMapBatch(ParkourBatch):
    """Synchronous slots on one course with full-map observations and fixed run settings."""

    def __init__(self, definition, slots, *, task, reward_version,
                 termination_version=experimental.SCORED_DEADLINE, record=False,
                 force_forward=False, **kwargs):
        experimental.validate_contract(task, reward_version, termination_version)
        self.reward_version = reward_version
        self.termination_version = termination_version
        reward_overrides = kwargs.pop("reward_overrides", None)
        course = json.loads(definition)
        entries = course.get("blocks") if isinstance(course, dict) else None
        if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_BLOCKS:
            raise ValueError(f"full-map observations require 1 to {MAX_BLOCKS} blocks")
        course_id = course.get("id")
        if not isinstance(course_id, str):
            raise ValueError("expected an course v1 ID")
        self.course_id = course_id
        self.record = record
        self.force_forward = force_forward
        # Native construction validates the entire course before building observation arrays.
        super().__init__([definition] * slots, track_position=True, track_movement=True, **kwargs)
        if force_forward:
            self.single_action_space = gym.spaces.MultiDiscrete((1, *ACTION_SIZES[1:]))
            self.action_space = gym.vector.utils.batch_space(self.single_action_space, slots)
        self.reward_system = experimental.RewardSystem.from_course(
            course, task, reward_version, termination_version, coefficients=reward_overrides,
        )
        self.targets = self.reward_system.targets
        self.platform_count = len(self.targets)
        self.attempts = [experimental.RewardState(self.reward_system) for _ in range(slots)]
        self.bounds = np.asarray(goal_bounds(course), dtype=np.float64)
        if self.targets:
            cells = np.asarray(self.targets, dtype=np.float64)
            lows = cells + [0, 1, 0]
            highs = cells + 1
            self.objective_lows = np.vstack((lows, self.bounds[0]))
            self.objective_highs = np.vstack((highs, self.bounds[1]))
        blocks = np.zeros((MAX_BLOCKS, 4), np.int32)
        materials = {"minecraft:stone": 1, "minecraft:cobblestone": 2}
        rows = sorted((*cell(block["position"]), materials[block["id"]]) for block in entries)
        blocks[:len(rows)] = rows
        mask = np.arange(MAX_BLOCKS) < len(rows)
        # Cache the canonical geometry once. Returned arrays have independent writable storage
        # for callers and for SB3's NumPy-to-Torch conversion.
        self._blocks = blocks
        self._valid_blocks = mask.astype(np.uint8)
        self._blocks.flags.writeable = False
        self._valid_blocks.flags.writeable = False
        self.single_observation_space = observation_space()
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, slots)

    def _observe(self, obs, info):
        positions = info["position"]
        valid = np.isfinite(positions).all(axis=1)
        feet = positions[valid]
        i32 = np.iinfo(np.int32)
        player_cell = np.zeros((self.num_envs, 3), np.int32)
        player_cell[valid] = np.clip(np.floor(feet), i32.min, i32.max).astype(np.int32)
        finish = np.zeros((self.num_envs, FINISH_WIDTH), np.float64)
        finish[valid] = landing_features(feet, *self.bounds)
        hint = np.zeros((self.num_envs, ROUTE_HINT_WIDTH), np.float64)
        if self.targets:
            indices = np.flatnonzero(valid)
            next_targets = np.array([self.attempts[slot].next_target for slot in indices], dtype=np.intp)
            success = info["status"][indices] == "success"
            hint[indices, 1] = (next_targets + success) / (len(self.targets) + 1)
            active_slots = indices[~success]
            target = next_targets[~success]
            hint[active_slots, 0] = 1
            hint[active_slots, 2:] = landing_features(
                positions[active_slots], self.objective_lows[target], self.objective_highs[target],
            )
        return {
            "player": obs[:, :PLAYER_WIDTH],
            "player_cell": player_cell,
            "local": obs[:, PLAYER_WIDTH:].reshape(self.num_envs, *LOCAL_SHAPE).astype(np.uint8),
            "finish": finish,
            "blocks": np.broadcast_to(self._blocks, (self.num_envs, MAX_BLOCKS, 4)).copy(),
            "valid_blocks": np.broadcast_to(self._valid_blocks, (self.num_envs, MAX_BLOCKS)).copy(),
            "route_hint": hint,
        }

    def reset(self, *, seed=None, mask=None):
        mask = self._mask(mask)
        obs, info = super().reset(seed=seed, mask=mask)
        for slot in np.flatnonzero(mask):
            self.attempts[slot] = experimental.RewardState(self.reward_system)
            if self.record:
                self.attempts[slot].frames.append(replay_frame(slot, obs, info))
        return self._observe(obs, info), info

    def step(self, actions, *, active=None):
        if self.force_forward:
            actions = np.asarray(actions)
            if not self.action_space.contains(actions):
                raise ValueError("expected actions in the forward-only batch action space")
            # The policy's only longitudinal choice (0) decodes to native forward (1).
            actions = actions.copy()
            actions[:, 0] = 1
        obs, rewards, terminated, truncated, info = super().step(actions, active=active)
        finished = {}
        components = {}
        for slot in np.flatnonzero(info["stepped"]):
            attempt = self.attempts[slot]
            status = str(info["status"][slot])
            tick = int(info["tick"][slot])
            parts = attempt.step(
                tick, info["position"][slot], info["landed_on"][slot], status,
                crouched=bool(actions[slot][4] == 1),
            )
            components[slot] = parts
            rewards[slot] = sum(parts.values())
            if self.record:
                attempt.frames.append(replay_frame(slot, obs, info, list(map(int, actions[slot])), parts))
            if terminated[slot] or truncated[slot]:
                finished[slot] = (attempt.summary(status, tick), attempt.frames)
        info["reward_components"] = components
        info["finished"] = finished
        return self._observe(obs, info), rewards, terminated, truncated, info
