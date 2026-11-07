"""Grounded runway approach task for the movement-learning diagnostic."""

from dataclasses import dataclass
import json
from math import floor

import numpy as np

from . import ParkourBatch
from .reward import Runway

TASK = "grounded_runway_approach_v1"
THRESHOLDS = np.array([0.25, 0.50, 0.75])
MILESTONE_REWARD = 0.10
GOAL_REWARD = 1.0


@dataclass(frozen=True)
class GroundedRunway:
    runway: Runway
    feet_y: float
    surface: frozenset

    @classmethod
    def from_course(cls, definition):
        runway = Runway.from_course(definition)
        course = json.loads(definition)
        feet_y = course["spawn"]["position"][1]
        blocks = {tuple(b["position"][axis] for axis in ("x", "y", "z")) for b in course["blocks"]}
        surface = {(x, z) for x, y, z in blocks if y == feet_y - 1 and (x, y + 1, z) not in blocks}
        # Count only the starting platform, even if a different platform has the same height.
        start = tuple(map(floor, runway.spawn))
        connected = {start}
        pending = [start]
        while pending:
            x, z = pending.pop()
            neighbors = {(x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1)}
            new = (neighbors & surface) - connected
            connected.update(new)
            pending.extend(new)
        return cls(runway, feet_y, frozenset(connected))

    def contains(self, position, grounded):
        x, y, z = position
        return bool(grounded and abs(y - self.feet_y) <= 1e-6
                    and (floor(x), floor(z)) in self.surface)

    @property
    def goal_start(self):
        return max(self.runway.length - 1, THRESHOLDS[-1] * self.runway.length)


class ApproachTaskBatch(ParkourBatch):
    """End on a grounded approach, preserving Horizon's observations and physics."""

    def __init__(self, courses, **kwargs):
        if isinstance(courses, str):
            raise TypeError("courses must be an iterable of v1 course JSON strings")
        definitions = list(courses)
        super().__init__(definitions, track_position=True, **kwargs)
        geometry = {definition: GroundedRunway.from_course(definition) for definition in dict.fromkeys(definitions)}
        self.runways = [geometry[definition] for definition in definitions]
        self._earned = np.zeros((self.num_envs, len(THRESHOLDS)), dtype=bool)
        self._reached_goal = np.zeros(self.num_envs, dtype=bool)

    def reset(self, *, seed=None, mask=None):
        selected = self._mask(mask)
        obs, info = super().reset(seed=seed, mask=selected)
        self._earned[selected] = False
        self._reached_goal[selected] = False
        info["approach_milestones"] = self._earned.copy()
        return obs, info

    def _info(self):
        info = super()._info()
        info["status"] = np.where((self._status == 1) & ~self._reached_goal, "missed_approach", info["status"])
        return info

    def _step_result(self, ids, frames):
        obs, rewards, terminated, truncated, info = super()._step_result(ids, frames)
        rewards.fill(0)
        for slot in ids[~terminated[ids]]:
            geometry = self.runways[slot]
            position = info["position"][slot]
            if not geometry.contains(position, obs[slot, 3]):
                continue
            along = geometry.runway.along(position)
            reached = along >= THRESHOLDS * geometry.runway.length
            rewards[slot] = MILESTONE_REWARD * np.count_nonzero(reached & ~self._earned[slot])
            self._earned[slot] |= reached
            if geometry.goal_start <= along < geometry.runway.length:
                self._reached_goal[slot] = True
                self._status[slot] = 1
                info["status"][slot] = "success"
                rewards[slot] += GOAL_REWARD
                terminated[slot] = True
                truncated[slot] = False
        info["approach_milestones"] = self._earned.copy()
        return obs, rewards, terminated, truncated, info
