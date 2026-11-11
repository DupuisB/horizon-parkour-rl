"""Ordered, native landing rewards for explicitly marked M1 courses."""

import json
from math import dist

import numpy as np

from .six_jump import ACTION_VERSION, OBSERVATION_VERSION, RecordedBatch

REWARD_VERSION = "m1_ordered_route_v1"


def schemas(config):
    if (config.get("action_version") != ACTION_VERSION
            or config.get("observation_version") != OBSERVATION_VERSION):
        raise ValueError("incompatible ordered route action or observation version")
    return ACTION_VERSION, OBSERVATION_VERSION


class OrderedRoute:
    def __init__(self, course):
        # The native Course parser validates the route version, cells and clearance.
        metadata = course.get("route")
        if not metadata:
            raise ValueError("six-jump-route requires explicit intermediate targets in course.route")
        self.blocks = [tuple(target[axis] for axis in "xyz") for target in metadata["targets"]]
        goal = course["goal"]
        centers = [(x + 0.5, y + 1, z + 0.5) for x, y, z in self.blocks]
        centers.append(((goal["min"]["x"] + goal["max"]["x"] + 1) / 2,
                        goal["min"]["y"] + 1,
                        (goal["min"]["z"] + goal["max"]["z"] + 1) / 2))
        self.centers = np.array([course["spawn"]["position"], *centers])
        self.finish = len(centers)
        self.segments = np.diff(self.centers[:, [0, 2]], axis=0)
        self.length_squared = np.sum(self.segments ** 2, axis=1)


class OrderedAttempt:
    def __init__(self, rewards, route):
        self.route = route
        self.rewards = rewards
        self.landed = [None] * route.finish
        self.anchor = 0
        self.fraction = 0.0
        self.closest = dist(*route.centers[:2])
        self.components = dict.fromkeys(vars(rewards), 0.0)
        self.frames = []

    def step(self, tick, position, contact, status):
        if status in ("invalid_player_state", "physics_error"):
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        parts = dict.fromkeys(self.components, 0.0)
        segment = self.anchor
        start, target = self.route.centers[segment:segment + 2]
        aiming_at_goal = segment == self.route.finish - 1
        success = status == "success"
        landing = not aiming_at_goal and contact == self.route.blocks[segment] and status != "fell"
        if landing or (aiming_at_goal and success):
            fraction = 1.0
        elif status != "fell" and self.route.length_squared[segment] > 0:
            horizontal = position[[0, 2]] - start[[0, 2]]
            direction = self.route.segments[segment]
            fraction = float(np.clip(horizontal @ direction / self.route.length_squared[segment], 0, 0.99))
            path_y = start[1] + fraction * (target[1] - start[1])
            if not (path_y - 0.05 <= position[1] <= path_y + 1.5
                    and np.linalg.norm(horizontal - fraction * direction) <= 0.7):
                fraction = 0.0
        else:
            fraction = 0.0
        if fraction > self.fraction:
            parts["progress"] = (fraction - self.fraction) * self.rewards.progress
            self.fraction = fraction
            self.closest = min(self.closest, dist(position, target))

        if landing:
            self.landed[segment] = tick
            parts["landing"] = self.rewards.landing
            self.anchor += 1
            self.fraction = 0.0
            self.closest = dist(position, self.route.centers[self.anchor + 1])
        if success:
            self.landed[-1] = tick
            parts["finish"] = self.rewards.finish
            self.anchor = self.route.finish
            self.fraction = self.closest = 0.0
        elif status == "fell":
            parts["fell"] = self.rewards.fell
        elif status == "truncated":
            parts["timeout"] = self.rewards.timeout
        for key, value in parts.items():
            self.components[key] += value
        return parts

    def summary(self, status, ticks):
        return {
            "status": status,
            "ticks": ticks,
            "reward": sum(self.components.values()),
            "reward_components": self.components.copy(),
            "first_reached_ticks": self.landed.copy(),
            "first_landed_ticks": self.landed.copy(),
            "highest_reached": self.anchor,
            "highest_landed": self.anchor,
            "route_progress": (self.anchor + self.fraction) / self.route.finish,
            "closest_to_next": self.closest,
        }


class RouteBatch(RecordedBatch):
    def __init__(self, definition, slots, *, rewards, record=False, **kwargs):
        course = json.loads(definition)
        self.route = OrderedRoute(course)
        self.platform_count = self.route.finish
        super().__init__(definition, slots, rewards=rewards, record=record,
                         course_id=course["id"], action_version=ACTION_VERSION, **kwargs)

    def _attempt(self):
        return OrderedAttempt(self.rewards, self.route)

    def _score(self, attempt, tick, info, obs, slot, status, action):
        return attempt.step(tick, info["position"][slot], info["landed_on"][slot], status)

    def _observe_route(self, obs, info):
        targets = [min(attempt.anchor + 1, self.route.finish) for attempt in self.attempts]
        return self._with_target(obs, info, self.route.centers[targets])
