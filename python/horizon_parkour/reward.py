"""Optional PPO reward based on projected progress from spawn to the runway edge."""

import json
from dataclasses import dataclass
from math import isfinite

import numpy as np

from . import ParkourBatch


@dataclass(frozen=True)
class Runway:
    spawn: np.ndarray
    direction: np.ndarray
    length: float

    @classmethod
    def from_course(cls, definition):
        course = json.loads(definition)
        x, y, z = course["spawn"]["position"]
        spawn = np.array([x, z])
        goal = course["goal"]
        nearest = np.clip(spawn, [goal["min"][a] for a in ("x", "z")],
                          [goal["max"][a] + 1 for a in ("x", "z")])
        direction = nearest - spawn
        norm = np.linalg.norm(direction)
        if norm == 0:
            raise ValueError("approach shaping requires a horizontally separated goal")
        direction /= norm

        # Follow the ray over contiguous, exposed blocks at spawn height.
        blocks = {(p["x"], p["y"], p["z"]) for block in course["blocks"] for p in [block["position"]]}
        surface = {(bx, bz) for bx, by, bz in blocks if by == y - 1 and (bx, by + 1, bz) not in blocks}
        cell = np.floor(spawn).astype(int)
        if tuple(cell) not in surface:
            raise ValueError("approach shaping requires spawn on a level runway")
        step = np.sign(direction).astype(int)
        distance = 0.0
        while tuple(cell) in surface:
            boundary = cell + (step > 0)
            crossings = np.divide(boundary - spawn, direction, out=np.full(2, np.inf), where=step != 0)
            distance = float(crossings.min())
            cell[crossings == distance] += step[crossings == distance]
        if distance <= 0:
            raise ValueError("approach shaping requires positive runway length")
        return cls(spawn, direction, distance)

    def along(self, positions):
        return (positions[..., [0, 2]] - self.spawn) @ self.direction

    def progress(self, positions):
        return np.clip(self.along(positions) / self.length, 0.0, 1.0)


class ApproachRewardBatch(ParkourBatch):
    """Keep native outcomes and add a discounted potential difference to rewards."""

    def __init__(self, courses, *, scale, gamma, **kwargs):
        if not isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("approach reward scale must be in (0, 1]")
        if not isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("approach discount must be in [0, 1]")
        courses = list(courses)
        super().__init__(courses, track_position=True, **kwargs)
        # Train and evaluate repeated slots without re-parsing identical geometry.
        runways = {definition: Runway.from_course(definition) for definition in dict.fromkeys(courses)}
        self.runways = [runways[definition] for definition in courses]
        self.spawn = np.stack([runway.spawn for runway in self.runways])
        self.direction = np.stack([runway.direction for runway in self.runways])
        self.length = np.array([runway.length for runway in self.runways])
        self.scale = scale
        self.gamma = gamma
        self.potential = np.zeros(self.num_envs)

    def reset(self, *, seed=None, mask=None):
        selected = self._mask(mask)
        result = super().reset(seed=seed, mask=selected)
        self.potential[selected] = 0.0  # Native reset places the player at the course spawn.
        return result

    def _step_result(self, ids, frames):
        obs, original, terminated, truncated, info = super()._step_result(ids, frames)
        running = ids[~(terminated[ids] | truncated[ids])]
        displacement = info["position"][running][:, [0, 2]] - self.spawn[running]
        along = np.sum(displacement * self.direction[running], axis=1)
        potential = np.zeros(self.num_envs)
        potential[running] = self.scale * np.clip(along / self.length[running], 0.0, 1.0)
        shaping = np.zeros(self.num_envs)
        shaping[ids] = self.gamma * potential[ids] - self.potential[ids]
        self.potential[ids] = potential[ids]
        info["original_reward"] = original
        return obs, original + shaping, terminated, truncated, info
