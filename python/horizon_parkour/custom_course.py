"""Full-course PPO for validated M1 geometry with no inferred route."""

from dataclasses import dataclass
import json
from math import dist, isfinite

import numpy as np

from .six_jump import RecordedBatch

REWARD_VERSION = "m1_goal_distance_v3"
TIME_REWARD_VERSION = "m1_goal_distance_v2"
LEGACY_REWARD_VERSION = "m1_goal_distance_v1"
OBSERVATION_VERSION = 3


def goal_bounds(course):
    goal = course["goal"]
    return (tuple(goal["min"][axis] + (axis == "y") for axis in "xyz"),
            tuple(goal["max"][axis] + 1 for axis in "xyz"))


@dataclass(frozen=True)
class GoalRewards:
    finish: float = 10.0
    progress: float = 0.1
    fell: float = -0.2
    timeout: float = -0.2
    tick: float = 0.0  # Legacy default; new managed runs explicitly use -0.0001.

    away: float = 0.0  # Legacy default; new custom runs explicitly use -0.01/block.

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("rewards must be finite")
        if self.finish <= 0 or not 0 <= self.progress <= self.finish / 10:
            raise ValueError("require a positive finish reward and progress in [0, 10% of finish]")
        if self.fell > 0 or self.timeout > 0 or self.tick > 0 or self.away > 0:
            raise ValueError("fall, timeout, tick and away rewards must be nonpositive")


class GoalAttempt:
    def __init__(self, rewards, spawn, bounds):
        self.rewards = rewards
        self.bounds = bounds
        self.initial_distance = self.distance(spawn)
        self.closest = self.initial_distance
        self.previous_distance = self.initial_distance
        self.progress = 0.0
        self.components = dict.fromkeys(vars(rewards), 0.0)
        self.frames = []

    def distance(self, position):
        low, high = self.bounds
        nearest = [max(a, min(b, value)) for a, b, value in zip(low, high, position)]
        return dist(position, nearest)

    def step(self, tick, position, grounded, status):
        if status in {"invalid_player_state", "physics_error"}:
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        parts = dict.fromkeys(self.components, 0.0)
        parts["tick"] = self.rewards.tick
        distance = self.distance(position)
        parts["away"] = self.rewards.away * max(0.0, distance - self.previous_distance)
        self.previous_distance = distance
        if status == "success":
            self.progress = 1.0
            self.closest = 0.0
            parts["finish"] = self.rewards.finish
        elif grounded and status != "fell" and self.initial_distance > 0:
            self.closest = min(self.closest, self.distance(position))
            progress = min(0.99, 1 - self.closest / self.initial_distance)
            parts["progress"] = (progress - self.progress) * self.rewards.progress
            self.progress = progress
        if status == "fell":
            parts["fell"] = self.rewards.fell
        elif status == "truncated":
            parts["timeout"] = self.rewards.timeout
        for key, value in parts.items():
            self.components[key] += value
        return parts

    def summary(self, status, ticks):
        return {
            "status": status, "ticks": ticks, "reward": sum(self.components.values()),
            "reward_components": self.components.copy(), "route_progress": self.progress,
            "closest_to_next": self.closest,
            # Existing archive fields. Custom courses have no ordered platforms.
            "first_reached_ticks": [], "first_landed_ticks": [],
            "highest_reached": 0, "highest_landed": 0,
        }


class GoalBatch(RecordedBatch):
    platform_count = 0

    def __init__(self, definition, slots, *, rewards, record=False, **kwargs):
        course = json.loads(definition)
        self.spawn = course["spawn"]["position"]
        self.bounds = goal_bounds(course)
        low, high = map(np.asarray, self.bounds)
        self.target = (low + high) / 2
        super().__init__(definition, slots, rewards=rewards, record=record,
                         course_id=course["id"], **kwargs)

    def _attempt(self):
        return GoalAttempt(self.rewards, self.spawn, self.bounds)

    def _score(self, attempt, tick, info, obs, slot, status):
        return attempt.step(tick, info["position"][slot], obs[slot, 3], status)

    def _observe_route(self, obs, info):
        return self._with_target(obs, info, self.target)
