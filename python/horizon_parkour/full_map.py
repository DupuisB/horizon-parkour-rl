"""Shared Guided and Autonomous observation v6 over native held controls."""

import json
from math import dist

import gymnasium as gym
import numpy as np

from . import _native
from .custom_course import goal_bounds
from .six_jump import RecordedBatch
from . import experimental_rewards as experimental

ACTION_VERSION = 7
OBSERVATION_VERSION = 6
GUIDED_TASK = "guided_parkour_v1"
AUTONOMOUS_TASK = "autonomous_parkour_v1"
REWARD_VERSION = "native_sparse_v1"
REWARD_VERSIONS = (REWARD_VERSION, *experimental.VERSIONS)
POLICY_VERSION = "sb3_ppo_full_map_v2"
MAX_BLOCKS = 8192
LOCAL_SHAPE = (7, 9, 9)
PLAYER_WIDTH = 18
FINISH_WIDTH = 11
ROUTE_HINT_WIDTH = 2 + FINISH_WIDTH
NEAR_SCALE = 16.0
WIDE_LOG_SCALE = np.log(2.0**32)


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


def landing_features(feet, low, high):
    """Near and wide center vectors followed by exact relative top-face bounds."""
    center = (low + high) * 0.5 - feet
    near = np.clip(center / NEAR_SCALE, -1.0, 1.0)
    wide = np.clip(np.sign(center) * np.log1p(np.abs(center)) / WIDE_LOG_SCALE, -1.0, 1.0)
    lower, upper = low - feet, high - feet
    return np.column_stack((near, wide, lower[:, 0], upper[:, 0],
                            lower[:, 1], lower[:, 2], upper[:, 2]))


class FullMapAttempt:
    def __init__(self):
        self.frames = []
        self.next_target = 0
        self.reward = 0.0
        self.closest = float("inf")

    def summary(self, status, ticks):
        success = int(status == "success")
        return {
            "status": status, "ticks": ticks, "reward": self.reward,
            "reward_components": {"native": self.reward}, "closest_to_next": self.closest,
            "route_progress": float(success), "goal_landings": success,
            "first_reached_ticks": [], "first_landed_ticks": [],
            "highest_reached": 0, "highest_landed": 0,
        }


class FullMapBatch(RecordedBatch):
    """Synchronous slots on one course with independently versioned rewards."""

    platform_count = 0

    def __init__(self, definition, slots, *, task, record=False,
                 reward_version=REWARD_VERSION, termination_version=None, **kwargs):
        if task not in (GUIDED_TASK, AUTONOMOUS_TASK):
            raise ValueError("unknown full-map task")
        if reward_version == REWARD_VERSION:
            if termination_version is not None:
                raise ValueError("historical native sparse reward requires historical timeout semantics")
        else:
            experimental.validate_contract(task, reward_version, termination_version)
        self.reward_version = reward_version
        self.termination_version = termination_version
        self.reward_system = None
        course = json.loads(definition)
        entries = course.get("blocks") if isinstance(course, dict) else None
        if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_BLOCKS:
            raise ValueError(f"full-map observations require 1 to {MAX_BLOCKS} blocks")
        course_id = course.get("id")
        if not isinstance(course_id, str):
            raise ValueError("expected an M1 course ID")
        # Native construction validates the entire course before building observation arrays.
        super().__init__(definition, slots, action_version=ACTION_VERSION, rewards=None,
                         record=record, course_id=course_id, **kwargs)
        route = course.get("route") if task == GUIDED_TASK else None
        if task == GUIDED_TASK and not route:
            raise ValueError("Guided Parkour requires authored intermediate targets in course.route")
        self.targets = () if route is None else tuple(cell(target) for target in route["targets"])
        if reward_version != REWARD_VERSION:
            self.reward_system = experimental.RewardSystem.from_course(
                course, task, reward_version, termination_version,
            )
            self.platform_count = len(self.targets)
            self.attempts = [self._attempt() for _ in range(slots)]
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

    def _attempt(self):
        if self.reward_system is not None:
            return experimental.RewardState(self.reward_system)
        return FullMapAttempt()

    def _score(self, attempt, tick, info, obs, slot, status, action):
        if self.reward_system is not None:
            return attempt.step(tick, info["position"][slot], info["landed_on"][slot], status)
        if status in ("invalid_player_state", "physics_error"):
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        reward = float(status == "success") - float(status == "fell")
        attempt.reward += reward
        position = info["position"][slot]
        attempt.closest = min(attempt.closest, dist(position, np.clip(position, *self.bounds)))
        if (attempt.next_target < len(self.targets)
                and status != "fell"
                and info["landed_on"][slot] == self.targets[attempt.next_target]):
            attempt.next_target += 1
        return {"native": reward}

    def _observe_route(self, obs, info):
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
