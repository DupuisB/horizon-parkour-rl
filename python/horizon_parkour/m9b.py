"""Opt-in full-course research environment with explicit experimental factors."""

from dataclasses import dataclass
import json

import numpy as np

from . import ACTION_SIZES_V6, CONTROL_STATE_START, OBSERVATION_WIDTH
from .custom_course import ControlRewards, GoalAttempt, goal_bounds
from .six_jump import RecordedBatch

ACTION_VERSION = 6
OBSERVATION_VERSION = 5
REWARD_VERSION = "m1_goal_experiment_v5"
JUMP_GATES = ("level", "edge", "buffered")


@dataclass(frozen=True)
class Factors:
    jump_gate: str = "buffered"
    sprint_at_reset: bool = True
    force_sprint_off: bool = True
    double_tap: bool = False
    crouch_available: bool = True
    observation_history: bool = True
    finite_horizon: bool = True

    def native_controls(self):
        return (JUMP_GATES.index(self.jump_gate), self.sprint_at_reset,
                self.force_sprint_off, self.double_tap)


@dataclass(frozen=True)
class ExperimentalRewards(ControlRewards):
    # Progress is opt-in for the historical high-water shaping ablation.
    progress: float = 0.0
    tick: float = 0.0
    sprint_transition: float = 0.0
    crouch_transition: float = 0.0


class ExperimentalAttempt(GoalAttempt):
    def __init__(self, rewards, spawn, bounds, *, sprint_on):
        super().__init__(rewards, spawn, bounds, sprint_on=sprint_on)
        self.grounded_distance = self.initial_distance
        self.intermediate_contacts = {}
        self.controls.update(eligible_held_jump_ticks=0, missed_takeoff_ticks=0, crouching_ticks=0)
        self.jump_ready = False

    def proximity(self, distance):
        return max(0.0, 1 - distance / self.initial_distance) if self.initial_distance else 0.0

    def summary(self, status, ticks):
        complete = status == "success"
        return {
            **super().summary(status, ticks),
            "route_progress": float(complete),
            "native_complete": complete,
            "grounded_goal_proximity": self.proximity(self.grounded_distance),
            "highest_grounded_goal_proximity": self.proximity(self.closest),
            "grounded_goal_distance": self.grounded_distance,
            "qualifying_intermediate_landings": sum(self.intermediate_contacts.values()),
            "intermediate_supports": sorted(self.intermediate_contacts),
        }


class ExperimentalGoalBatch(RecordedBatch):
    """Action v6, managed observation v5 and finite-horizon rewards by default."""

    def __init__(self, definition, slots, *, rewards=ExperimentalRewards(), factors=Factors(),
                 record=False, **kwargs):
        course = json.loads(definition)
        self.spawn = course["spawn"]["position"]
        self.bounds = goal_bounds(course)
        self.target = np.mean(self.bounds, axis=0)
        self.goal_y = course["goal"]["min"]["y"]
        self.factors = factors
        super().__init__(definition, slots, rewards=rewards, record=record, course_id=course["id"],
                         action_version=ACTION_VERSION, controls=factors.native_controls(),
                         extra_observations=2, **kwargs)

    def _attempt(self):
        return ExperimentalAttempt(self.rewards, self.spawn, self.bounds, sprint_on=self.factors.sprint_at_reset)

    def reset(self, *, seed=None, mask=None):
        mask = self._mask(mask)
        obs, info = super().reset(seed=seed, mask=mask)
        for slot in np.flatnonzero(mask):
            self.attempts[slot].jump_ready = info["jump_ready"][slot]
        return obs, info

    def step(self, actions, *, active=None):
        actions = np.asarray(actions)
        # Validate the original categorical samples before remapping crouch. SB3
        # keeps the original action and log probability in its rollout buffer.
        if not self.factors.crouch_available and actions.shape == (self.num_envs, len(ACTION_SIZES_V6)):
            if np.issubdtype(actions.dtype, np.integer) and np.all((0 <= actions[:, 4]) & (actions[:, 4] < 2)):
                actions = actions.copy()
                actions[:, 4] = 0
        obs, rewards, terminated, truncated, info = super().step(actions, active=active)
        if self.factors.finite_horizon:
            terminated = terminated | truncated
            truncated = np.zeros_like(truncated)
        return obs, rewards, terminated, truncated, info

    def _score(self, attempt, tick, info, obs, slot, status, action):
        position, landed = info["position"][slot], info["landed_on"][slot]
        held, jumped = info["jump_held"][slot], info["jumped"][slot]
        eligible = attempt.jump_ready and held
        attempt.controls["eligible_held_jump_ticks"] += int(eligible)
        attempt.controls["missed_takeoff_ticks"] += int(eligible and not jumped)
        attempt.controls["crouching_ticks"] += int(info["crouching"][slot])
        attempt.jump_ready = info["jump_ready"][slot]
        parts = attempt.step(
            tick, position, obs[slot, 3], status, jump=held, sprint=info["sprint_requested"][slot],
            crouch=info["crouch_requested"][slot], jumped=jumped, sprinting=obs[slot, 4],
        )
        if obs[slot, 3] and status != "fell":
            attempt.grounded_distance = attempt.distance(position)
        if landed is not None and status in {"running", "truncated"}:
            x, y, z = landed
            low, high = self.bounds
            if not (y == self.goal_y and low[0] <= x < high[0] and low[2] <= z < high[2]):
                attempt.intermediate_contacts[landed] = attempt.intermediate_contacts.get(landed, 0) + 1
        return parts

    def _observe_route(self, obs, info):
        obs = self._with_target(obs, info, self.target)
        history = np.zeros((self.num_envs, 2), dtype=np.float32)
        if self.factors.observation_history:
            history[:] = [(a.proximity(a.grounded_distance), a.proximity(a.closest)) for a in self.attempts]
        else:
            obs[:, OBSERVATION_WIDTH:CONTROL_STATE_START] = 0
            obs[:, CONTROL_STATE_START + 1:CONTROL_STATE_START + 3] = 0
        return np.concatenate((obs, history), axis=1)
