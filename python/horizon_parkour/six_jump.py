"""Full-course rewards and route observations for the authored six-jump fixture."""

from dataclasses import dataclass
import json
from math import isfinite

import gymnasium as gym
import numpy as np

from . import ParkourBatch

BLOCKS = ((0, 63, 0), (0, 63, 1), (0, 63, 4), (0, 63, 8),
          (0, 64, 11), (3, 64, 14), (3, 64, 18), (3, 64, 23))
SPAWN = (0.5, 64.0, 0.5)
CEILING_PLATFORMS = ((0, 63, 5), (0, 63, 8))
CEILING_BLOCKS = tuple(sorted(((0, 63, 0), *CEILING_PLATFORMS,
                              *((x, 66, z) for x in range(-2, 3) for z in range(-2, 11)))))


class Route:
    def __init__(self, platforms):
        self.platforms = {block: index for index, block in enumerate(platforms, 1)}
        self.finish = len(platforms)
        self.centers = np.array([SPAWN, *((x + 0.5, y + 1, z + 0.5) for x, y, z in platforms)])
        self.horizontal = self.centers[:, [0, 2]]
        self.segments = np.diff(self.horizontal, axis=0)
        self.length_squared = np.sum(self.segments ** 2, axis=1)


SIX_JUMP_ROUTE = Route(BLOCKS[2:])
CEILING_ROUTE = Route(CEILING_PLATFORMS)
FINISH = SIX_JUMP_ROUTE.finish

ACTION_VERSION = 3
OBSERVATION_VERSION = 2
REWARD_VERSION = "six_jump_route_v1"


@dataclass(frozen=True)
class Rewards:
    landing: float = 1.0
    finish: float = 10.0
    progress: float = 0.1
    fell: float = -0.2
    timeout: float = -0.2

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("rewards must be finite")
        if not 0 <= self.progress <= 0.1 * self.landing or not self.landing < self.finish:
            raise ValueError("require 0 <= progress <= 10% of landing, and finish > landing")
        if self.fell > 0 or self.timeout > 0:
            raise ValueError("fall and timeout rewards must be nonpositive")


def validate_course(definition, expected_id):
    course = json.loads(definition)
    blocks = [(tuple(block["position"][axis] for axis in "xyz"), block["id"])
              for block in course["blocks"]]
    expected = BLOCKS if expected_id == "six-jump" else CEILING_BLOCKS
    route = SIX_JUMP_ROUTE if expected_id == "six-jump" else CEILING_ROUTE
    goal = dict(zip("xyz", next(reversed(route.platforms))))
    if (course["id"] != expected_id or sorted(blocks) != [(block, "minecraft:stone") for block in expected]
            or tuple(course["spawn"]["position"]) != SPAWN
            or course["spawn"]["yaw"] != 0 or course["spawn"]["pitch"] != 0
            or course["goal"] != {"min": goal, "max": goal}):
        raise ValueError(f"expected the exact {expected_id} course, original spawn and single-block finish")
    return route


class Attempt:
    def __init__(self, rewards, route=SIX_JUMP_ROUTE):
        self.route = route
        self.rewards = rewards
        self.landed = [None] * self.route.finish
        self.reached = [None] * self.route.finish
        self.anchor = 0
        self.fraction = 0.0
        self.closest = float(np.linalg.norm(self.route.centers[1] - self.route.centers[0]))
        self.components = dict.fromkeys(vars(rewards), 0.0)
        self.frames = []

    def step(self, tick, position, contact, status):
        """Score one native transition. Contact is the native airborne landing block."""
        parts = dict.fromkeys(self.components, 0.0)
        if status in ("invalid_player_state", "physics_error"):
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        index = self.route.platforms.get(contact, 0)
        if status == "success":
            if index != self.route.finish:
                raise RuntimeError("native goal success without finish contact")
        elif index == self.route.finish:
            index = 0  # A fringe contact can be outside the native goal rectangle.

        x, y, z = position
        for (bx, by, bz), platform in self.route.platforms.items():
            if (self.reached[platform - 1] is None and
                    (index == platform or (bx <= x < bx + 1 and bz <= z < bz + 1
                                           and by + 1 <= y <= by + 2.5))):
                self.reached[platform - 1] = tick

        segment = self.anchor
        start, target = self.route.centers[segment:segment + 2]
        horizontal = np.array([x, z]) - self.route.horizontal[segment]
        direction = self.route.segments[segment]
        fraction = float(np.clip(horizontal @ direction / self.route.length_squared[segment], 0, 0.99))
        path_y = start[1] + fraction * (target[1] - start[1])
        if (status != "fell" and path_y - 0.05 <= y <= path_y + 1.5
                and np.linalg.norm(horizontal - fraction * direction) <= 0.7):
            self.closest = min(self.closest, float(np.linalg.norm(position - target)))
        else:
            fraction = 0.0
        if index == segment + 1:
            fraction = 1.0
        if fraction > self.fraction:
            parts["progress"] = (fraction - self.fraction) * self.rewards.progress
            self.fraction = fraction

        if index and self.landed[index - 1] is None:
            self.landed[index - 1] = tick
            component = "finish" if index == self.route.finish else "landing"
            parts[component] = getattr(self.rewards, component)
        if index > segment:
            self.anchor = index
            self.fraction = 0.0
            self.closest = 0.0 if index == self.route.finish else float(np.linalg.norm(self.route.centers[index + 1] - position))
        if status == "fell":
            parts["fell"] = self.rewards.fell
        elif status == "truncated":
            parts["timeout"] = self.rewards.timeout
        for component, value in parts.items():
            self.components[component] += value
        return parts

    def summary(self, status, ticks):
        return {
            "status": status,
            "ticks": ticks,
            "reward": sum(self.components.values()),
            "reward_components": self.components.copy(),
            "first_reached_ticks": self.reached.copy(),
            "first_landed_ticks": self.landed.copy(),
            "highest_reached": max((i for i, tick in enumerate(self.reached, 1) if tick is not None), default=0),
            "highest_landed": self.anchor,
            "route_progress": (self.anchor + self.fraction) / self.route.finish,
            "closest_to_next": self.closest,
        }


def rank(episode):
    """Rank native completions first, followed by valid landings and approach."""
    success = episode["status"] == "success"
    # Undefined experimental reach contributes no tie-breaker; its published value stays null.
    return (success, episode["highest_landed"],
            episode["route_progress"], episode["highest_reached"] or 0,
            -episode["closest_to_next"], -episode["ticks"] if success else 0)


class RecordedBatch(ParkourBatch):
    """Native batches with per-slot scoring and complete M7 episode capture."""

    def __init__(self, definition, slots, *, rewards, record, course_id, extra_observations=0, **kwargs):
        self.course_id = course_id
        super().__init__([definition] * slots, action_version=kwargs.pop("action_version", ACTION_VERSION),
                         track_position=True, track_movement=True, **kwargs)
        self.single_observation_space = gym.spaces.Box(
            -1.0, 1.0, (self.single_observation_space.shape[0] + 3 + extra_observations,), np.float32,
        )
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, slots)
        self.rewards = rewards
        self.record = record
        self.attempts = [self._attempt() for _ in range(slots)]

    def _with_target(self, obs, info, targets):
        offsets = np.clip((targets - info["position"]) / 8, -1, 1)
        offsets = np.nan_to_num(offsets, nan=0.0).astype(np.float32)
        return np.concatenate((obs, offsets), axis=1)

    def _frame(self, slot, obs, info, action=None, parts=None):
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
            **({"crouch": None if action is None else bool(action[4])} if self.action_version >= 5 else {}),
            "landed_on": info["landed_on"][slot],
            "reward_components": parts,
        }

    def reset(self, *, seed=None, mask=None):
        mask = self._mask(mask)
        obs, info = super().reset(seed=seed, mask=mask)
        for slot in np.flatnonzero(mask):
            self.attempts[slot] = self._attempt()
            if self.record:
                self.attempts[slot].frames.append(self._frame(slot, obs, info))
        return self._observe_route(obs, info), info

    def step(self, actions, *, active=None):
        obs, rewards, terminated, truncated, info = super().step(actions, active=active)
        finished = {}
        components = {}
        for slot in np.flatnonzero(info["stepped"]):
            attempt = self.attempts[slot]
            status = str(info["status"][slot])
            tick = int(info["tick"][slot])
            parts = self._score(attempt, tick, info, obs, slot, status, actions[slot])
            components[slot] = parts
            rewards[slot] = sum(parts.values())
            if self.record:
                attempt.frames.append(self._frame(slot, obs, info, list(map(int, actions[slot])), parts))
            if terminated[slot] or truncated[slot]:
                finished[slot] = (attempt.summary(status, tick), attempt.frames)
        info["reward_components"] = components
        info["finished"] = finished
        return self._observe_route(obs, info), rewards, terminated, truncated, info


class SixJumpBatch(RecordedBatch):
    """Synchronous slots running the same complete course from the original spawn."""

    def __init__(self, definition, slots, *, rewards, record=False, course_id="six-jump", **kwargs):
        self.route = validate_course(definition, course_id)
        self.platform_count = self.route.finish
        super().__init__(definition, slots, rewards=rewards, record=record, course_id=course_id, **kwargs)

    def _attempt(self):
        return Attempt(self.rewards, self.route)

    def _score(self, attempt, tick, info, obs, slot, status, action):
        return attempt.step(tick, info["position"][slot], info["landed_on"][slot], status)

    def _observe_route(self, obs, info):
        targets = [min(attempt.anchor + 1, self.route.finish) for attempt in self.attempts]
        return self._with_target(obs, info, self.route.centers[targets])
