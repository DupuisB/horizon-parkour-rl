"""Grounded forward takeoff task for the level runway diagnostic."""

import numpy as np

from . import ParkourBatch
from .approach import GroundedRunway

TASK = "forward_takeoff_v1"
LAUNCH_DEPTH = 2.5  # Blocks measured back from the runway edge.
APPROACH_REWARD = 0.1
TAKEOFF_REWARD = 1.0


def in_launch_region(geometry, position, grounded):
    runway = geometry.runway
    along = runway.along(position)
    return (max(0.0, runway.length - LAUNCH_DEPTH) <= along < runway.length
            and geometry.contains(position, grounded))


class TakeoffTaskBatch(ParkourBatch):
    """End on a forward launch, with movement telemetry outside the policy input."""

    def __init__(self, courses, **kwargs):
        if isinstance(courses, str):
            raise TypeError("courses must be an iterable of v1 course JSON strings")
        definitions = list(courses)
        super().__init__(definitions, track_position=True, track_movement=True, **kwargs)
        geometry = {definition: GroundedRunway.from_course(definition) for definition in dict.fromkeys(definitions)}
        self.runways = [geometry[definition] for definition in definitions]
        self._approached = np.zeros(self.num_envs, dtype=bool)
        self._took_off = np.zeros(self.num_envs, dtype=bool)

    def reset(self, *, seed=None, mask=None):
        selected = self._mask(mask)
        obs, info = super().reset(seed=seed, mask=selected)
        self._approached[selected] = False
        self._took_off[selected] = False
        info["reached_launch_region"] = self._approached.copy()
        return obs, info

    def _info(self):
        info = super()._info()
        info["status"][(self._status == 1) & ~self._took_off] = "missed_takeoff"
        return info

    def _step_result(self, ids, frames):
        before = self._positions[ids]
        grounded = self._observations[ids, 3]
        obs, rewards, terminated, truncated, info = super()._step_result(ids, frames)
        rewards.fill(0)
        for index, slot in enumerate(ids):
            if terminated[slot]:
                continue
            geometry = self.runways[slot]
            position = info["position"][slot]
            if not self._approached[slot] and in_launch_region(geometry, position, obs[slot, 3]):
                self._approached[slot] = True
                rewards[slot] = APPROACH_REWARD
            if not info["jumped"][slot] or obs[slot, 3]:
                continue
            start = before[index]
            velocity = info["velocity"][slot]
            runway = geometry.runway
            if (in_launch_region(geometry, start, grounded[index])
                    and position[1] > start[1] and velocity[1] > 0
                    and runway.along(position) > runway.along(start)
                    and velocity[[0, 2]] @ runway.direction > 0):
                self._took_off[slot] = True
                self._status[slot] = 1
                info["status"][slot] = "success"
                rewards[slot] += TAKEOFF_REWARD
                terminated[slot] = True
                truncated[slot] = False
        info["reached_launch_region"] = self._approached.copy()
        return obs, rewards, terminated, truncated, info
