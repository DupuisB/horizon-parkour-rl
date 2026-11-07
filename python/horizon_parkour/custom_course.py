"""Full-course PPO for validated M1 geometry with no inferred route."""

from dataclasses import dataclass
import json
from math import dist, isfinite

import numpy as np

from .six_jump import RecordedBatch

REWARD_VERSION = "m1_goal_distance_v4"
AWAY_REWARD_VERSION = "m1_goal_distance_v3"
TIME_REWARD_VERSION = "m1_goal_distance_v2"
LEGACY_REWARD_VERSION = "m1_goal_distance_v1"
REWARD_VERSIONS = {REWARD_VERSION, AWAY_REWARD_VERSION, TIME_REWARD_VERSION, LEGACY_REWARD_VERSION}
ACTION_VERSION = 5
OBSERVATION_VERSION = 4


def schemas(config):
    requested = config["reward_version"] == REWARD_VERSION
    action = config.get("action_version", 3)
    observation = OBSERVATION_VERSION if requested else 3
    if action not in ((ACTION_VERSION,) if requested else (3, 4)):
        raise ValueError("incompatible custom course action and reward versions")
    if config.get("observation_version", observation) != observation:
        raise ValueError("incompatible custom course observation version")
    return action, observation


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
    tick: float = 0.0  # Historical configurations can omit these fields.
    away: float = 0.0

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("rewards must be finite")
        if self.finish <= 0 or not 0 <= self.progress <= self.finish / 10:
            raise ValueError("require a positive finish reward and progress in [0, 10% of finish]")
        if self.fell > 0 or self.timeout > 0 or self.tick > 0 or self.away > 0:
            raise ValueError("fall, timeout, tick and away rewards must be nonpositive")


@dataclass(frozen=True)
class ControlRewards(GoalRewards):
    tick: float = -0.0001
    sprint_transition: float = -0.002
    crouch_transition: float = -0.002
    jump: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.away != 0 or self.jump != 0:
            raise ValueError("reward v4 requires zero away and jump rewards")
        if self.sprint_transition > 0 or self.crouch_transition > 0:
            raise ValueError("control transition rewards must be nonpositive")


class GoalAttempt:
    def __init__(self, rewards, spawn, bounds, *, sprint_on=False):
        self.rewards = rewards
        self.bounds = bounds
        self.initial_distance = self.distance(spawn)
        self.closest = self.initial_distance
        self.previous_distance = self.initial_distance
        self.progress = 0.0
        self.components = dict.fromkeys(vars(rewards), 0.0)
        self.frames = []
        self.previous_jump, self.previous_sprint, self.previous_crouch = False, sprint_on, False
        self.controls = dict.fromkeys((
            "jump_presses", "native_jumps", "jump_held_ticks",
            "sprint_on_ticks", "sprint_off_ticks", "sprint_active_ticks", "sprint_transitions",
            "crouch_held_ticks", "crouch_transitions",
        ), 0)

    def distance(self, position):
        low, high = self.bounds
        nearest = [max(a, min(b, value)) for a, b, value in zip(low, high, position)]
        return dist(position, nearest)

    def step(self, tick, position, grounded, status, *, jump=False, sprint=False, crouch=False,
             jumped=False, sprinting=False):
        if status in {"invalid_player_state", "physics_error"}:
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        parts = dict.fromkeys(self.components, 0.0)
        parts["tick"] = self.rewards.tick
        distance = self.distance(position)
        if self.rewards.away:
            parts["away"] = self.rewards.away * max(0.0, distance - self.previous_distance)
            self.previous_distance = distance
        sprint_changed = sprint != self.previous_sprint
        crouch_changed = crouch != self.previous_crouch
        if isinstance(self.rewards, ControlRewards):
            parts["sprint_transition"] = self.rewards.sprint_transition if sprint_changed else 0.0
            parts["crouch_transition"] = self.rewards.crouch_transition if crouch_changed else 0.0
        self.controls["jump_presses"] += int(jump and not self.previous_jump)
        self.controls["native_jumps"] += int(jumped)
        self.controls["jump_held_ticks"] += int(jump)
        self.controls["sprint_on_ticks" if sprint else "sprint_off_ticks"] += 1
        self.controls["sprint_active_ticks"] += int(sprinting)
        self.controls["sprint_transitions"] += int(sprint_changed)
        self.controls["crouch_held_ticks"] += int(crouch)
        self.controls["crouch_transitions"] += int(crouch_changed)
        self.previous_jump, self.previous_sprint, self.previous_crouch = jump, sprint, crouch
        if status == "success":
            self.progress = 1.0
            self.closest = 0.0
            parts["finish"] = self.rewards.finish
        elif grounded and status != "fell" and self.initial_distance > 0:
            self.closest = min(self.closest, distance)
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
            "goal_landings": int(status == "success"), "controls": self.controls.copy(),
            # Existing archive fields. Custom courses have no ordered platforms.
            "first_reached_ticks": [], "first_landed_ticks": [],
            "highest_reached": 0, "highest_landed": 0,
        }


class GoalBatch(RecordedBatch):
    platform_count = 0

    def __init__(self, definition, slots, *, rewards=None, record=False, action_version=ACTION_VERSION, **kwargs):
        requested = action_version == ACTION_VERSION
        if rewards is None:
            rewards = ControlRewards() if requested else GoalRewards()
        if requested != isinstance(rewards, ControlRewards):
            raise ValueError("incompatible custom course action and reward versions")
        course = json.loads(definition)
        self.spawn = course["spawn"]["position"]
        self.bounds = goal_bounds(course)
        low, high = map(np.asarray, self.bounds)
        self.target = (low + high) / 2
        super().__init__(definition, slots, rewards=rewards, record=record,
                         course_id=course["id"], action_version=action_version, **kwargs)

    def _attempt(self):
        return GoalAttempt(self.rewards, self.spawn, self.bounds, sprint_on=self.action_version == ACTION_VERSION)

    def _score(self, attempt, tick, info, obs, slot, status, action):
        requested = self.action_version == ACTION_VERSION
        return attempt.step(
            tick, info["position"][slot], obs[slot, 3], status,
            jump=bool(info["jump_held"][slot]) if requested else bool(action[2]),
            sprint=bool(info["sprint_requested"][slot]) if requested else bool(action[3]),
            crouch=requested and bool(info["crouch_requested"][slot]),
            jumped=info["jumped"][slot], sprinting=obs[slot, 4],
        )

    def _observe_route(self, obs, info):
        return self._with_target(obs, info, self.target)
