"""Compact goal-conditioned tasks using the unchanged Horizon tick and landing rule."""

from dataclasses import asdict, dataclass
import json

import gymnasium as gym
import numpy as np

from . import ACTION_SIZES, STATE_WIDTH, ParkourBatch, _seed_value
from .experimental_rewards import SCORED_DEADLINE
from .full_map import NEAR_SCALE, WIDE_LOG_SCALE, cell, goal_bounds, replay_frame


HOLDS = (1, 4, 8)
NEUTRAL_YAW = 3


def ego_landing_features(feet, yaw_deg, low, high):
    """Ego-frame (left, y, forward) near/wide vectors and target top-face bounds."""
    yaw = np.deg2rad(yaw_deg)
    s, c = np.sin(yaw), np.cos(yaw)
    center_w = (low + high) * 0.5 - feet
    cx, cy, cz = center_w[:, 0], center_w[:, 1], center_w[:, 2]
    center = np.column_stack((cx * c + cz * s, cy, -cx * s + cz * c))
    near = np.clip(center / NEAR_SCALE, -1.0, 1.0)
    wide = np.clip(np.sign(center) * np.log1p(np.abs(center)) / WIDE_LOG_SCALE, -1.0, 1.0)
    lx, ux = low[:, 0] - feet[:, 0], high[:, 0] - feet[:, 0]
    lz, uz = low[:, 2] - feet[:, 2], high[:, 2] - feet[:, 2]
    corners_x = np.stack((lx, ux, lx, ux), axis=1)
    corners_z = np.stack((lz, lz, uz, uz), axis=1)
    corners_left = corners_x * c[:, None] + corners_z * s[:, None]
    corners_fwd = -corners_x * s[:, None] + corners_z * c[:, None]
    return np.column_stack((
        near,
        wide,
        corners_left.min(axis=1),
        corners_left.max(axis=1),
        low[:, 1] - feet[:, 1],
        corners_fwd.min(axis=1),
        corners_fwd.max(axis=1),
    ))


@dataclass(frozen=True)
class Arrival:
    seed: int
    actions: tuple[tuple[int, ...], ...]
    state: tuple[float, ...]


class ArrivalArchive:
    """Keep a bounded set of arrivals with different feet, velocity, or yaw."""

    def __init__(self, size=16):
        self.size = size
        self.stages = {}

    def add(self, stage, arrival):
        scales = (8, 8, 8, 16, 16, 16, 0.1)
        key = tuple(round(value * scale) for value, scale in zip(arrival.state, scales))
        entries = self.stages.setdefault(stage, {})
        if key in entries:
            return
        if len(entries) == self.size:
            del entries[next(iter(entries))]
        entries[key] = arrival

    def at(self, stage):
        return tuple(self.stages.get(stage, {}).values())

    def to_json(self):
        return {stage: [asdict(entry) for entry in entries.values()]
                for stage, entries in self.stages.items()}

    @classmethod
    def from_json(cls, data):
        archive = cls()
        for stage, entries in data.items():
            for entry in entries:
                archive.add(int(stage), Arrival(
                    entry["seed"], tuple(map(tuple, entry["actions"])), tuple(entry["state"]),
                ))
        return archive


class StagedBatch(ParkourBatch):
    """End the training task at an ordered target and optionally reset via a native prefix."""

    termination_version = SCORED_DEADLINE

    def __init__(self, definition, slots, *, variable_holds, hop_ticks, fall_below_y,
                 fixed_opening_yaw=False, archive=None, witness_starts=(), practice_probability=0.5,
                 progress_weight=0.0, crouch_penalty=0.0, landing_reward=1.0,
                 center_weight=0.0, launch_weight=0.0, fall_penalty=0.0, landing_weight=0.0,
                 flank_guides=None, flank_weight=0.0, arrival_disturbance=0.0, arrival_stages=None,
                 contact_stages=(), contact_weight=0.0,
                 challenge_stages=(), challenge_reward=0.0,
                 wall_launch_axes=None, wall_launch_weight=0.0,
                 walkoff_stages=(), walkoff_weight=0.0,
                 practice_lookback=1, reset_seed=42, record=False, resources=None, allow_goal_only=False):
        course = json.loads(definition)
        course_id = course.get("id")
        if not isinstance(course_id, str):
            raise ValueError("expected an course v1 ID")
        self.course_id = course_id
        self.targets = tuple(cell(p) for p in course.get("route", {}).get("targets", ()))
        if not self.targets and not allow_goal_only:
            raise ValueError("staged training requires authored route.targets")
        if not 1 <= hop_ticks <= 1200 or not 0 <= practice_probability <= 1:
            raise ValueError("invalid hop deadline or practice probability")
        if type(practice_lookback) is not int or practice_lookback < 1:
            raise ValueError("practice lookback must be a positive jump count")
        coefficients = (progress_weight, crouch_penalty, landing_reward, launch_weight, fall_penalty, landing_weight)
        if not np.isfinite(coefficients).all() or min(coefficients) < 0:
            raise ValueError("reward weights and penalties must be finite and nonnegative")
        if not 0 <= center_weight <= 1:
            raise ValueError("center weight must be in [0, 1]")
        if not 0 <= arrival_disturbance <= 1 or (arrival_disturbance and variable_holds):
            raise ValueError("arrival disturbances require a probability in [0, 1] and single-tick holds")
        self.platform_count = len(self.targets)
        self.stage_count = len(self.targets) + 1
        if arrival_stages is not None and any(type(stage) is not int or not 0 < stage < self.stage_count
                                             for stage in arrival_stages):
            raise ValueError("arrival disturbances require valid post-landing stage indices")
        self.arrivals = None
        if arrival_disturbance:
            from .research.arrival_disturbance import ArrivalDisturbance

            self.arrivals = ArrivalDisturbance(slots, reset_seed, arrival_disturbance, arrival_stages)
        if not np.isfinite(challenge_reward) or challenge_reward < 0:
            raise ValueError("challenge reward must be finite and nonnegative")
        self.stage_bonus = None
        if challenge_reward and challenge_stages:
            if any(type(stage) is not int or not 0 <= stage < self.stage_count for stage in challenge_stages):
                raise ValueError("challenge reward requires valid stage indices")
            self.stage_bonus = np.zeros(self.stage_count)
            self.stage_bonus[list(challenge_stages)] = challenge_reward
        if not np.isfinite(wall_launch_weight) or wall_launch_weight < 0:
            raise ValueError("wall launch weight must be finite and nonnegative")
        self.wall_launch_weight = float(wall_launch_weight) if wall_launch_axes else 0.
        if self.wall_launch_weight:
            self.wall_launch_axes = np.zeros((self.stage_count, 2, 2))
            self.wall_launch_stages = np.zeros(self.stage_count, dtype=bool)
            self.wall_launched = np.zeros(slots, dtype=bool)
            for stage, axes in wall_launch_axes.items():
                if (type(stage) is not int or not 0 <= stage < self.stage_count
                        or np.shape(axes) != (2, 2) or not np.all(np.isfinite(axes))
                        or not np.allclose(np.asarray(axes) @ np.asarray(axes).T, np.eye(2))):
                    raise ValueError("wall launches require stage indices and orthogonal unit axes")
                self.wall_launch_axes[stage] = axes
                self.wall_launch_stages[stage] = True
        if not np.isfinite(walkoff_weight) or walkoff_weight < 0:
            raise ValueError("walk-off weight must be finite and nonnegative")
        self.walkoff_weight = float(walkoff_weight) if walkoff_stages else 0.
        if self.walkoff_weight:
            if any(type(stage) is not int or not 0 <= stage < self.stage_count for stage in walkoff_stages):
                raise ValueError("walk-off penalty requires valid stage indices")
            self.walkoff_stages = np.zeros(self.stage_count, dtype=bool)
            self.walkoff_stages[list(walkoff_stages)] = True
            self.walkoff_seen = np.zeros(slots, dtype=bool)
        if not np.isfinite(contact_weight) or contact_weight < 0:
            raise ValueError("contact penalty weight must be finite and nonnegative")
        self.contact_weight = float(contact_weight)
        self.contact_charges = 0
        self.contact_visits = 0
        self.measure_contacts = bool(contact_stages)
        if self.measure_contacts:
            if any(type(stage) is not int or not 0 <= stage < self.stage_count for stage in contact_stages):
                raise ValueError("contact penalty requires valid stage indices")
            self.contact_stages = np.zeros(self.stage_count, dtype=bool)
            self.contact_stages[list(contact_stages)] = True
            self.contact_seen = np.zeros(slots, dtype=bool)
        if not np.isfinite(flank_weight) or flank_weight < 0:
            raise ValueError("flank reward weight must be finite and nonnegative")
        self.flank_weight = float(flank_weight)
        if self.flank_weight:
            self.flank_guides = np.full((self.stage_count, 2), np.inf)
            self.flank_closest = np.full(slots, np.inf)
            for stage, point in (flank_guides or {}).items():
                if (type(stage) is not int or not 0 <= stage < self.stage_count
                        or np.shape(point) != (2,) or not np.all(np.isfinite(point))):
                    raise ValueError("flank guides require valid stage indices and finite horizontal points")
                self.flank_guides[stage] = point
        self.hop_ticks = hop_ticks
        self.depth = 1
        self.holds = HOLDS if variable_holds else (1,)
        self.fixed_opening_yaw = fixed_opening_yaw
        self.archive = archive
        self.witness_starts = tuple(witness_starts)
        if self.witness_starts and (archive is not None or any(
            not 0 <= stage < self.stage_count or not arrival.actions for stage, arrival in self.witness_starts
        )):
            raise ValueError("witness starts require nonempty prefixes at valid stages and no online archive")
        self.practice_probability = practice_probability
        self.practice_lookback = practice_lookback
        self.progress_weight = float(progress_weight)
        self.crouch_penalty = float(crouch_penalty)
        self.center_weight = float(center_weight)
        self.launch_weight = float(launch_weight)
        self.fall_penalty = float(fall_penalty)
        self.landing_weight = float(landing_weight)
        self.landing_reward = float(landing_reward)
        self.rng = np.random.default_rng(reset_seed)
        self.seeds = [reset_seed + i for i in range(slots)]
        self.spawn_seeds = self.seeds.copy()
        self.record = record
        self.actions_taken = [[] for _ in range(slots)]
        self.frames = [[] for _ in range(slots)]
        self.passed = np.zeros(slots, dtype=np.intp)
        self.hop_start = np.zeros(slots, dtype=np.int64)
        self.start_stage = np.zeros(slots, dtype=np.intp)
        self.started_from_witness = np.zeros(slots, dtype=bool)
        self.status = np.full(slots, "needs_reset", dtype="<U24")
        self.closest = np.full(slots, np.inf)
        self.best_launch = np.zeros(slots)
        self.last_durations = np.zeros(slots, dtype=np.int64)
        self.episode_rewards = np.zeros(slots, dtype=np.float64)
        self.landed_ticks = [[None] * self.platform_count for _ in range(slots)]
        self.first_landings = {}
        self.practice_starts = 0
        self.policy_ticks = 0
        self.prefix_ticks = 0
        targets = np.asarray(self.targets).reshape(-1, 3)
        goal_low, goal_high = goal_bounds(course)
        self.lows = np.vstack((targets + [0, 1, 0], goal_low))
        self.highs = np.vstack((targets + 1, goal_high))
        self.target_centers = (self.lows + self.highs) * 0.5
        self.target_half_widths = ((self.highs - self.lows) * 0.5)[:, (0, 2)]
        super().__init__([definition] * slots, resources=resources,
                         max_ticks=min(1200, hop_ticks * self.stage_count),
                         fall_below_y=fall_below_y, track_position=True, track_movement=True)
        self.single_observation_space = gym.spaces.Box(-1, 1, (STATE_WIDTH + 11,), np.float32)
        self.single_action_space = gym.spaces.MultiDiscrete((*ACTION_SIZES, len(self.holds)))
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, slots)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, slots)
        self.neutral_action = np.append(self.neutral_action, 0)

    @property
    def native_ticks(self):
        return self.policy_ticks + self.prefix_ticks

    def set_depth(self, depth):
        if not 1 <= depth <= self.stage_count:
            raise ValueError("depth exceeds the course")
        self.depth = depth
        self.status.fill("needs_reset")

    def _target_indices(self):
        return np.minimum(self.passed, self.stage_count - 1)

    def _distances(self, position):
        targets = self._target_indices()
        delta = position - np.clip(position, self.lows[targets], self.highs[targets])
        edge = np.linalg.norm(delta, axis=1)
        if self.center_weight:
            center = np.linalg.norm(position - self.target_centers[targets], axis=1)
            return (1 - self.center_weight) * edge + self.center_weight * center
        return edge

    def _observe(self, obs, info):
        targets = self._target_indices()
        features = ego_landing_features(
            info["position"], info["yaw"], self.lows[targets], self.highs[targets],
        )
        features[:, 6:] = np.clip(features[:, 6:] / 16, -1, 1)
        player = obs[:, :STATE_WIDTH].copy()
        # Use a fresh hop deadline at every ordered landing. The native course
        # deadline is still available through the minimum.
        remaining = 1 - (info["tick"] - self.hop_start) / self.hop_ticks
        course_remaining = min(1200, self.hop_ticks * self.stage_count) - info["tick"]
        player[:, 14] = np.clip(np.minimum(remaining, course_remaining / self.hop_ticks), 0, 1)
        return np.column_stack((player, features)).astype(np.float32)

    @staticmethod
    def _state(info, slot):
        return (*info["position"][slot].tolist(), *info["velocity"][slot].tolist(),
                float(info["yaw"][slot]))

    def _launch_progress(self, info, active):
        """Reward improved takeoff velocity projected onto the next top face."""
        gains = np.zeros(self.num_envs)
        velocity = info["velocity"]
        slots = np.flatnonzero(active & info["jumped"] & (velocity[:, 1] > .2))
        if not len(slots):
            return gains
        position = info["position"][slots]
        v = velocity[slots]
        target = self.target_centers[self._target_indices()[slots]]
        # Constant acceleration is a shaping estimate. Landing remains a native contact.
        discriminant = v[:, 1] ** 2 + .16 * (position[:, 1] - target[:, 1])
        flight = (v[:, 1] + np.sqrt(np.maximum(0., discriminant))) / .08
        projected = position[:, (0, 2)] + flight[:, None] * v[:, (0, 2)]
        distance = np.linalg.norm(projected - target[:, (0, 2)], axis=1)
        alignment = np.where(discriminant >= 0, np.exp(-distance), 0.)
        gains[slots] = np.maximum(0., alignment - self.best_launch[slots])
        self.best_launch[slots] = np.maximum(alignment, self.best_launch[slots])
        return gains

    def _flank_distances(self, positions):
        guide = self.flank_guides[self._target_indices()]
        return np.linalg.norm(positions[:, (0, 2)] - guide, axis=1)

    def _wall_launch_bonus(self, info, stages, active, gained):
        """Credit momentum toward the open flank on the first native jump of a wall stage."""
        launched = active & ~gained & info["jumped"] & self.wall_launch_stages[stages] & ~self.wall_launched
        self.wall_launched |= launched
        self.wall_launched[gained] = False
        bonus = np.zeros(self.num_envs)
        if launched.any():
            velocity = info["velocity"][launched][:, (0, 2)]
            components = np.einsum("ijk,ik->ij", self.wall_launch_axes[stages[launched]], velocity)
            # Normalize forward and flank speeds in blocks per native tick.
            bonus[launched] = np.clip(components / [.18, .10], 0., 1.).prod(axis=1)
        return bonus

    def _charge_walkoffs(self, stages, active, gained, was_grounded, grounded, jumped):
        charge = active & ~gained & was_grounded & ~grounded & ~jumped & self.walkoff_stages[stages] & ~self.walkoff_seen
        self.walkoff_seen |= charge
        self.walkoff_seen[gained] = False
        return charge

    def _flank_progress(self, positions, active, gained):
        distances = self._flank_distances(positions)
        gains = np.zeros(self.num_envs)
        same_stage = active & ~gained
        improve = same_stage & (distances < self.flank_closest)
        gains[improve] = self.flank_closest[improve] - distances[improve]
        self.flank_closest[improve | gained] = distances[improve | gained]
        return gains

    def _charge_contacts(self, stages, active, gained):
        charge = active & ~gained & self.contact_stages[stages] & ~self.contact_seen
        if charge.any():
            charge &= np.asarray(self._native.horizontal_contacts())
        self.contact_seen |= charge
        self.contact_seen[gained] = False
        self.contact_charges += int(np.count_nonzero(charge))
        entered = gained & (self.passed < self.depth)
        self.contact_visits += int(np.count_nonzero(self.contact_stages[self.passed[entered]]))
        return charge

    def _advance(self, actions, active, *, restoring=False):
        obs, _, terminated, truncated, info = super().step(actions, active=active)
        if restoring:
            self.prefix_ticks += int(active.sum())
        else:
            self.policy_ticks += int(active.sum())
        previous_stage = self.passed.copy()
        self.closest[active] = np.minimum(self.closest, self._distances(info["position"]))[active]
        for slot in np.flatnonzero(active):
            status = str(info["status"][slot])
            if status in ("invalid_player_state", "physics_error"):
                raise RuntimeError(f"Horizon simulation failed in slot {slot}: {status}")
            stage = previous_stage[slot]
            landing = (info["landed_on"][slot] == self.targets[stage]
                       if stage < len(self.targets) else status == "success")
            if self.archive is not None:
                self.actions_taken[slot].append(tuple(map(int, actions[slot])))
            if landing and status in ("running", "success", "truncated"):
                if stage < self.platform_count:
                    self.landed_ticks[slot][stage] = int(info["tick"][slot])
                self.passed[slot] += 1
                self.hop_start[slot] = info["tick"][slot]
                self.closest[slot] = np.inf
                self.best_launch[slot] = 0.
                if not restoring:
                    self.first_landings.setdefault(int(stage + 1), self.native_ticks)
                    if self.archive is not None and status == "running":
                        self.archive.add(int(stage + 1), Arrival(
                            self.seeds[slot], tuple(self.actions_taken[slot]), self._state(info, slot),
                        ))
            if self.passed[slot] == self.depth:
                self.status[slot] = "success"
            elif terminated[slot] or truncated[slot]:
                self.status[slot] = "fell" if status == "fell" else "truncated"
            elif info["tick"][slot] - self.hop_start[slot] >= self.hop_ticks:
                self.status[slot] = "truncated"
        info["status"] = self.status.copy()
        gained = self.passed != previous_stage
        if self.record:
            frame_status = np.where(
                (self.status == "success") & (self.passed < self.stage_count),
                "truncated",
                self.status,
            )
            frame_info = {**info, "status": frame_status}
            for slot in np.flatnonzero(active):
                self.frames[slot].append(replay_frame(
                    slot, obs, frame_info, list(map(int, actions[slot])), {"landing": float(gained[slot])},
                ))
        return obs, info, gained

    def reset(self, *, seed=None, mask=None):
        mask = self._mask(mask)
        seed = _seed_value(seed)
        slots = np.flatnonzero(mask)
        chosen = {}
        practice_stage = max(0, self.depth - self.practice_lookback)
        entries = self.archive.at(practice_stage) if self.archive is not None and seed is None else ()
        witness_starts = tuple(pair for pair in self.witness_starts if pair[0] < self.depth)
        if witness_starts and seed is not None:
            self.rng = np.random.default_rng(seed)
        for slot in slots:
            self.status[slot] = "running"
            self.passed[slot] = self.hop_start[slot] = self.start_stage[slot] = 0
            self.actions_taken[slot] = []
            self.episode_rewards[slot] = 0.0
            self.best_launch[slot] = 0.
            self.landed_ticks[slot] = [None] * self.platform_count
            self.started_from_witness[slot] = False
            if witness_starts:
                if seed is not None:
                    self.spawn_seeds[slot] = seed + int(slot)
                self.seeds[slot] = self.spawn_seeds[slot]
                if self.rng.random() < self.practice_probability:
                    chosen[slot] = witness_starts[self.rng.integers(len(witness_starts))]
                    self.seeds[slot] = chosen[slot][1].seed
                    self.started_from_witness[slot] = True
            elif seed is not None:
                self.seeds[slot] = seed + int(slot)
            elif entries and self.rng.random() < self.practice_probability:
                entry = entries[self.rng.integers(len(entries))]
                chosen[slot] = (practice_stage, entry)
                self.seeds[slot] = entry.seed
        obs, info = super().reset(seeds=self.seeds, mask=mask)
        self.closest[mask] = self._distances(info["position"])[mask]
        if self.record:
            for slot in slots:
                self.frames[slot] = [replay_frame(slot, obs, info)]
        actions = np.tile(self.neutral_action[:-1], (self.num_envs, 1))
        for tick in range(max((len(entry.actions) for _, entry in chosen.values()), default=0)):
            active = np.zeros(self.num_envs, dtype=bool)
            for slot, (_, entry) in chosen.items():
                if tick < len(entry.actions):
                    active[slot] = True
                    actions[slot] = entry.actions[tick]
            obs, info, _ = self._advance(actions, active, restoring=True)
            if np.any(self.status[active] != "running"):
                raise RuntimeError("archived prefix ended before practice could start")
        for slot, (stage, entry) in chosen.items():
            if self.passed[slot] != stage or self._state(info, slot) != entry.state:
                raise RuntimeError("archived landing did not reproduce")
            self.start_stage[slot] = self.passed[slot]
        if self.flank_weight:
            self.flank_closest[mask] = self._flank_distances(info["position"])[mask]
        if self.wall_launch_weight:
            self.wall_launched[mask] = False
        if self.walkoff_weight:
            self.walkoff_seen[mask] = False
        if self.arrivals is not None:
            self.arrivals.reset(mask, self.passed, self.depth)
        if self.measure_contacts:
            self.contact_seen[mask] = False
            self.contact_visits += int(np.count_nonzero(self.contact_stages[self.passed[mask]]))
        self.practice_starts += len(chosen)
        return self._observe(obs, info), {**info, "status": self.status.copy()}

    def step(self, actions, *, active=None, gamma=0.995):
        active = self._mask(active).copy()
        actions = np.asarray(actions)
        sizes = self.single_action_space.nvec
        if (actions.shape != (self.num_envs, len(sizes))
                or not np.issubdtype(actions.dtype, np.integer)
                or np.any(actions < 0) or np.any(actions >= sizes)):
            raise ValueError("invalid staged controls")
        if not active.any() or np.any(self.status[active] != "running"):
            raise gym.error.ResetNeeded("select at least one running slot")
        if self.arrivals is not None:
            actions = self.arrivals.apply(actions, active, self.passed)
        native_actions = actions[:, :-1].copy()
        if self.fixed_opening_yaw:
            native_actions[self.passed == 0, -1] = NEUTRAL_YAW
        holds = np.asarray(self.holds)[actions[:, -1]]
        rewards = np.zeros(self.num_envs)
        initial_active = active.copy()
        prev_closest = self.closest.copy()
        self.last_durations = np.zeros(self.num_envs, dtype=np.int64)
        stages_needed = (self.landing_weight or self.measure_contacts or self.wall_launch_weight
                         or self.walkoff_weight or self.stage_bonus is not None)
        for tick in range(int(holds[active].max())):
            targets = self._target_indices() if stages_needed else None
            was_grounded = self._observations[:, 3] == 1. if self.walkoff_weight else None
            obs, info, gained = self._advance(native_actions, active)
            if self.arrivals is not None:
                self.arrivals.advance(active, gained)
            self.last_durations += active
            rewards += gamma**tick * self.landing_reward * gained
            if self.stage_bonus is not None and gained.any():
                rewards[gained] += gamma**tick * self.stage_bonus[targets[gained]]
            if self.landing_weight and gained.any():
                landed = targets[gained]
                feet = info["position"][gained][:, (0, 2)]
                centers = self.target_centers[landed][:, (0, 2)]
                offset = np.abs(feet - centers) / self.target_half_widths[landed]
                centering = np.clip(1 - offset.max(axis=1), 0., 1.)
                rewards[gained] += gamma**tick * self.landing_weight * centering
            if self.launch_weight:
                rewards += gamma**tick * self.launch_weight * self._launch_progress(info, active & ~gained)
            if self.flank_weight:
                rewards += gamma**tick * self.flank_weight * self._flank_progress(info["position"], active, gained)
            if self.wall_launch_weight:
                rewards += gamma**tick * self.wall_launch_weight * self._wall_launch_bonus(info, targets, active, gained)
            if self.walkoff_weight:
                charge = self._charge_walkoffs(targets, active, gained, was_grounded, obs[:, 3] == 1., info["jumped"])
                rewards -= gamma**tick * self.walkoff_weight * charge
            if self.measure_contacts:
                rewards -= gamma**tick * self.contact_weight * self._charge_contacts(targets, active, gained)
            active &= (self.status == "running") & ~gained & (tick + 1 < holds)
            if not active.any():
                break
            # Yaw is an impulse, so a hold never repeats the chosen turn.
            native_actions[:, -1] = NEUTRAL_YAW
        if self.progress_weight:
            progressed = initial_active & np.isfinite(self.closest) & np.isfinite(prev_closest)
            rewards[progressed] += self.progress_weight * np.maximum(
                0.0, prev_closest[progressed] - self.closest[progressed],
            )
        if self.crouch_penalty:
            crouched = initial_active & (actions[:, 4] == 1)
            rewards[crouched] -= self.crouch_penalty * self.last_durations[crouched]
        if self.fall_penalty:
            rewards[initial_active & (self.status == "fell")] -= self.fall_penalty
        self.episode_rewards[initial_active] += rewards[initial_active]
        terminated = (self.status == "success") | (self.status == "fell")
        truncated = self.status == "truncated"
        finished = {}
        for slot in np.flatnonzero(initial_active & (terminated | truncated)):
            native_success = bool(self.passed[slot] == self.stage_count)
            landed = min(int(self.passed[slot]), self.platform_count)
            episode_status = (
                "truncated"
                if self.status[slot] == "success" and not native_success
                else str(self.status[slot])
            )
            closest = (
                0.0
                if native_success
                else float(self._distances(info["position"])[slot])
                if not np.isfinite(self.closest[slot])
                else float(self.closest[slot])
            )
            finished[int(slot)] = ({
                "status": episode_status,
                "ticks": int(info["tick"][slot]),
                "reward": float(self.episode_rewards[slot]),
                "reward_components": {"stage_reward": float(self.episode_rewards[slot])},
                "closest_to_next": closest,
                "route_progress": (landed + int(native_success)) / self.stage_count,
                "completed_targets": landed,
                "goal_landings": int(native_success),
                "first_reached_ticks": None,
                "first_landed_ticks": self.landed_ticks[slot].copy(),
                "highest_reached": None,
                "highest_landed": landed,
                "from_spawn": bool(self.start_stage[slot] == 0 and not self.started_from_witness[slot]),
            }, self.frames[slot])
        return self._observe(obs, info), rewards, terminated, truncated, {
            **info, "passed": self.passed.copy(), "start_stage": self.start_stage.copy(),
            "closest": self.closest.copy(), "duration": self.last_durations.copy(),
            "finished": finished,
        }
