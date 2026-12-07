"""Synchronous Gymnasium and batch interfaces for the Horizon controlled tick."""

import os
from operator import index

import gymnasium as gym
import numpy as np

from . import _native  # ty: ignore[missing-module-member]  # Provided by the PyO3 build.

Resources = _native.Resources
ACTION_VERSION = 7
ACTION_SIZES = (3, 3, 2, 2, 2, _native.YAW_CHOICES)
OBSERVATION_WIDTH = _native.HELD_OBSERVATION_WIDTH
STATE_WIDTH = _native.HELD_STATE_WIDTH
_STATUS = np.array(
    ["running", "success", "fell", "invalid_player_state", "truncated", "physics_error", "needs_reset"]
)


class PhysicsError(RuntimeError):
    """Horizon stopped during a tick. See slot and completed for the applied prefix."""

    def __init__(self, message, slot, completed):
        super().__init__(message)
        self.slot = slot
        self.completed = completed


def _seed_value(seed):
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be a nonnegative integer")
    try:
        value = index(seed)
    except TypeError as error:
        raise ValueError("seed must be a nonnegative integer") from error
    if value < 0:
        raise ValueError("seed must be a nonnegative integer")
    return value


def _world_seed(seed):
    # Interpret the low 64 bits as a signed integer for Horizon.
    return (seed + (1 << 63)) % (1 << 64) - (1 << 63)


class ParkourBatch:
    """Fixed slots with explicit resets and one native masked batch call per step."""

    def __init__(
        self, courses, *, resources=None, max_ticks=200, fall_below_y=-64.0,
        track_position=False, track_movement=False,
    ):
        if isinstance(courses, str):
            raise TypeError("courses must be an iterable of v1 course JSON strings")
        definitions = list(courses)
        if not definitions:
            raise ValueError("at least one course is required")
        if resources is None:
            root = os.environ.get("HORIZON_RESOURCES")
            if not root:
                raise ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")
            resources = Resources(root)
        self.num_envs = len(definitions)
        self.action_version = ACTION_VERSION
        self.single_action_space = gym.spaces.MultiDiscrete(list(ACTION_SIZES))
        self.single_observation_space = gym.spaces.Box(-1.0, 1.0, (OBSERVATION_WIDTH,), np.float32)
        self.neutral_action = np.array([0, 0, 0, 0, 0, 3], dtype=np.int64)  # Keep yaw.
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self._native = _native.NativeBatch(
            resources, definitions, max_ticks, fall_below_y, track_position, track_movement,
        )
        self._observations = np.zeros((self.num_envs, OBSERVATION_WIDTH), np.float32)
        self._positions = np.full((self.num_envs, 3), np.nan) if track_position else None
        self._velocities = np.full((self.num_envs, 3), np.nan) if track_movement else None
        self._jumped = np.zeros(self.num_envs, dtype=bool) if track_movement else None
        self._yaw = np.zeros(self.num_envs, dtype=np.float32) if track_movement else None
        self._landed_on: list[tuple[int, int, int] | None] | None = (
            [None] * self.num_envs if track_movement else None
        )
        self._status = np.full(self.num_envs, 6, np.uint8)
        self._ticks = np.zeros(self.num_envs, np.uint32)

    def _mask(self, mask):
        if self._native is None:
            raise RuntimeError("environment is closed")
        if mask is None:
            return np.ones(self.num_envs, dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != (self.num_envs,) or mask.dtype != np.dtype(bool):
            raise ValueError(f"expected a boolean mask of shape ({self.num_envs},)")
        return mask

    def _update(self, ids, frames):
        data, rewards, statuses, ticks, positions, movement = frames
        self._observations[ids] = np.frombuffer(data, dtype="<f4").reshape(-1, OBSERVATION_WIDTH)
        if self._positions is not None:
            self._positions[ids] = np.frombuffer(positions, dtype="<f8").reshape(-1, 3)
        if movement is not None:
            assert self._velocities is not None and self._jumped is not None
            assert self._yaw is not None and self._landed_on is not None
            velocities, jumped, yaw, landings = movement
            self._velocities[ids] = np.frombuffer(velocities, dtype="<f8").reshape(-1, 3)
            self._jumped[ids] = jumped
            self._yaw[ids] = yaw
            for slot, landing in zip(ids, landings):
                self._landed_on[slot] = landing
        self._status[ids] = np.frombuffer(statuses, dtype=np.uint8)
        self._ticks[ids] = ticks
        return rewards

    def _info(self):
        info: dict[str, np.ndarray | list] = {"status": _STATUS[self._status], "tick": self._ticks.copy()}
        state = self._observations[:, :STATE_WIDTH]
        for field, channel in (("crouching", 7), ("jump_ready", 8), ("supported", 9), ("jump_held", 11),
                               ("sprint_requested", 12), ("crouch_requested", 13)):
            info[field] = state[:, channel].astype(bool)
        if self._positions is not None:
            info["position"] = self._positions.copy()
        if self._velocities is not None:
            assert self._jumped is not None and self._yaw is not None and self._landed_on is not None
            info["velocity"] = self._velocities.copy()
            info["jumped"] = self._jumped.copy()
            info["yaw"] = self._yaw.copy()
            info["landed_on"] = self._landed_on.copy()
        return info

    def reset(self, *, seed=None, seeds=None, mask=None):
        """Reset selected slots using a base seed or one seed per slot."""
        mask = self._mask(mask)
        assert self._native is not None
        seed = _seed_value(seed)
        ids = np.flatnonzero(mask)
        if seeds is None:
            seeds = [None if seed is None else seed + i for i in range(self.num_envs)]
        elif seed is not None or len(seeds) != self.num_envs:
            raise ValueError("supply a base seed or one seed per slot")
        slots = []
        for i in ids:
            value = _seed_value(seeds[i])
            slots.append((int(i), None if value is None else _world_seed(value)))
        self._update(ids, self._native.reset(slots))
        return self._observations.copy(), self._info()

    def _step_result(self, ids, frames):
        rewards = np.zeros(self.num_envs, np.float64)
        rewards[ids] = self._update(ids, frames)
        stepped = np.zeros(self.num_envs, dtype=bool)
        stepped[ids] = True
        info = self._info()
        info["stepped"] = stepped
        terminated = ((self._status >= 1) & (self._status <= 3)) | (self._status == 5)
        return self._observations.copy(), rewards, terminated, self._status == 4, info

    def step(self, actions, *, active=None):
        """Advance active slots once, returning rows for all slots in construction order."""
        active = self._mask(active)
        assert self._native is not None
        actions = np.asarray(actions)
        sizes = ACTION_SIZES
        if actions.shape != (self.num_envs, len(sizes)):
            raise ValueError(f"expected actions of shape ({self.num_envs}, {len(sizes)})")
        if not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("actions must be integers")
        if np.any(actions < 0) or np.any(actions >= sizes):
            raise ValueError("action out of range")
        blocked = np.flatnonzero(active & (self._status != 0))
        if blocked.size:
            slot = blocked[0]
            raise gym.error.ResetNeeded(f"slot {slot} is {_STATUS[self._status[slot]]}; reset before stepping")
        ids = np.flatnonzero(active)
        rows = actions.tolist()
        native_actions = [tuple(row) if enabled else None for row, enabled in zip(rows, active)]
        try:
            frames = self._native.step(native_actions)
        except _native.NativeBatchError as error:
            message, slot, completed = error.args
            self._status[slot] = 5
            result = self._step_result(ids[ids < slot], completed)
            raise PhysicsError(message, slot, result) from error
        return self._step_result(ids, frames)

    def close(self):
        self._native = None


class ParkourEnv(gym.Env):
    """One course with Gymnasium's reset and step contract."""

    metadata = {"render_modes": []}

    def __init__(self, course, *, resources=None, max_ticks=200, fall_below_y=-64.0):
        self._batch = ParkourBatch(
            [course], resources=resources, max_ticks=max_ticks, fall_below_y=fall_below_y,
        )
        self.observation_space = self._batch.single_observation_space
        self.action_space = self._batch.single_action_space
        self.neutral_action = self._batch.neutral_action.copy()
        self.render_mode = None

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("this environment has no reset options")
        seed = _seed_value(seed)
        observations, info = self._batch.reset(seed=seed)
        super().reset(seed=seed)
        return observations[0], self._info(info)

    def _info(self, info):
        return {key: values[0].item() for key, values in info.items() if key != "stepped"}

    def step(self, action):
        observations, rewards, terminated, truncated, info = self._batch.step(np.asarray(action)[None, ...])
        return (
            observations[0],
            float(rewards[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            self._info(info),
        )

    def close(self):
        self._batch.close()
