"""Immutable Milestone 3 reward and scored-deadline contracts.

Native physics owns status and landing eligibility. Geometry here only measures
distance to closed top rectangles; it cannot manufacture a landing or success.
"""

from dataclasses import dataclass
from math import dist

SPARSE = "experimental_sparse_v1"
GUIDED_POTENTIAL = "guided_potential_v1"
ORDERED_LANDING = "ordered_landing_v1"
ORDERED_LANDING_V2 = "ordered_landing_v2"
GOAL_POTENTIAL = "goal_potential_v1"
VERSIONS = (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING, ORDERED_LANDING_V2, GOAL_POTENTIAL)
SCORED_DEADLINE = "scored_deadline_v1"
GAMMA = 0.995
SCALE = 0.5
STAGED_LIKE_PROGRESS_WEIGHT = 0.15
STAGED_LIKE_CROUCH_PENALTY = 0.02
TERMINALS = ("success", "fell", "truncated")


def rectangle_distance(feet, bounds):
    low, high = bounds
    return dist(feet, tuple(max(a, min(p, b)) for p, a, b in zip(feet, low, high)))


def top_rectangle(cell):
    x, y, z = cell
    return ((x, y + 1, z), (x + 1, y + 1, z + 1))


def validate_contract(task, reward, termination):
    if reward not in VERSIONS:
        raise ValueError(f"unknown experimental reward version: {reward}")
    if termination != SCORED_DEADLINE:
        raise ValueError("experimental rewards require scored_deadline_v1")
    if (task not in ("guided_parkour_v1", "autonomous_parkour_v1")
            or (reward in (GUIDED_POTENTIAL, ORDERED_LANDING, ORDERED_LANDING_V2) and task != "guided_parkour_v1")
            or (reward == GOAL_POTENTIAL and task != "autonomous_parkour_v1")):
        raise ValueError("incompatible experimental reward and task")


@dataclass(frozen=True)
class RewardSystem:
    version: str
    finish: tuple
    spawn: tuple
    targets: tuple
    objectives: tuple
    normalizers: tuple

    @classmethod
    def from_course(cls, course, task, reward, termination):
        validate_contract(task, reward, termination)
        goal = course["goal"]
        low = tuple(goal["min"][axis] + (axis == "y") for axis in "xyz")
        high = tuple(goal["max"][axis] + 1 for axis in "xyz")
        finish = (low, high)
        spawn = tuple(course["spawn"]["position"])
        # Autonomous never reads course.route, even when valid metadata exists.
        targets = ()
        if task == "guided_parkour_v1":
            targets = tuple(tuple(target[axis] for axis in "xyz")
                            for target in course.get("route", {}).get("targets", ()))
            if not targets:
                raise ValueError("Guided experimental profiles require at least one authored target")
        objectives = (*map(top_rectangle, targets), finish)
        anchors = (spawn, *(tuple((a + b) / 2 for a, b in zip(*bounds))
                              for bounds in objectives[:-1]))
        normalizers = tuple(max(1.0, rectangle_distance(anchor, bounds))
                            for anchor, bounds in zip(anchors, objectives))
        return cls(reward, finish, spawn, targets, objectives, normalizers)

    def potential(self, feet, completed, *, terminal=False):
        if terminal or self.version not in (GUIDED_POTENTIAL, GOAL_POTENTIAL):
            return 0.0
        if self.version == GOAL_POTENTIAL:
            return SCALE * max(0.0, min(1.0, 1.0 - rectangle_distance(feet, self.finish)
                                       / self.normalizers[0]))
        q = max(0.0, min(1.0, 1.0 - rectangle_distance(feet, self.objectives[completed])
                         / self.normalizers[completed]))
        return SCALE * (completed + q) / (len(self.targets) + 1)


class RewardState:
    """One episode's ordered progress and transition potential, reset at spawn."""

    def __init__(self, system):
        self.system = system
        self.next_target = 0
        self.potential = system.potential(system.spawn, 0)
        keys = ("finish", "fell", "deadline", "landing", "shaping",
                *(("crouch",) if system.version == ORDERED_LANDING_V2 else ()))
        self.components = dict.fromkeys(keys, 0.0)
        self.reward = 0.0
        self.landed = [None] * len(system.targets)
        self.closest = rectangle_distance(system.spawn, system.objectives[0])
        self.frames = []

    def step(self, tick, feet, contact, status, *, crouched=False):
        if status in ("invalid_player_state", "physics_error"):
            raise RuntimeError(f"Horizon episode failed at tick {tick}: {status}")
        v2 = self.system.version == ORDERED_LANDING_V2
        parts = dict.fromkeys(self.components, 0.0)
        parts["finish"] = (1.0 if v2 else 10.0) if status == "success" else 0.0
        parts["fell"] = 0.0 if v2 else (-0.2 if status == "fell" else 0.0)
        parts["deadline"] = 0.0 if v2 else (-0.2 if status == "truncated" else 0.0)
        targets = self.system.targets
        advanced = False
        if (self.next_target < len(targets) and status != "fell"
                and contact == targets[self.next_target]):
            self.landed[self.next_target] = tick
            self.next_target += 1
            advanced = True
            if self.system.version == ORDERED_LANDING:
                parts["landing"] = min(1.0 / len(targets), max(0.0, 1.0 - self.components["landing"]))
            elif v2:
                parts["landing"] = 1.0
        following = self.system.potential(feet, self.next_target, terminal=status in TERMINALS)
        distance = rectangle_distance(feet, self.system.objectives[self.next_target])
        if self.system.version in (GUIDED_POTENTIAL, GOAL_POTENTIAL):
            parts["shaping"] = GAMMA * following - self.potential
        elif v2 and not advanced and status != "success":
            new_closest = min(self.closest, distance)
            parts["shaping"] = STAGED_LIKE_PROGRESS_WEIGHT * max(0.0, self.closest - new_closest)
        if v2 and crouched:
            parts["crouch"] = -STAGED_LIKE_CROUCH_PENALTY
        self.potential = following
        for key, value in parts.items():
            self.components[key] += value
        self.reward += sum(parts.values())
        # A minimum from the completed objective cannot rank approach to the next one.
        self.closest = distance if advanced else min(self.closest, distance)
        return parts

    def summary(self, status, ticks):
        success = int(status == "success")
        return {
            "status": status, "ticks": ticks, "reward": self.reward,
            "reward_components": self.components.copy(), "closest_to_next": self.closest,
            "route_progress": (self.next_target + success) / (len(self.system.targets) + 1),
            "completed_targets": self.next_target, "goal_landings": success,
            "first_reached_ticks": None, "first_landed_ticks": self.landed.copy(),
            "highest_reached": None, "highest_landed": self.next_target,
        }
