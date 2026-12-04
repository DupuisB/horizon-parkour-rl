"""Combine fixed staged course groups into one PPO vector environment."""

from itertools import accumulate

import numpy as np


class MixedStagedBatch:
    def __init__(self, groups):
        if not groups:
            raise ValueError("at least one course group is required")
        self.groups = tuple(groups)
        first = groups[0]
        self.single_observation_space = first.single_observation_space
        self.single_action_space = first.single_action_space
        self.termination_version = first.termination_version
        self.ends = tuple(accumulate(group.num_envs for group in groups))
        self.slices = tuple(slice(left, right) for left, right in zip((0, *self.ends), self.ends))
        self.num_envs = self.ends[-1]
        for group in groups:
            if (group.single_observation_space != self.single_observation_space
                    or group.single_action_space != self.single_action_space
                    or group.termination_version != self.termination_version):
                raise ValueError("course groups must have the same policy interfaces")

    @property
    def native_ticks(self):
        return sum(group.native_ticks for group in self.groups)

    @property
    def policy_ticks(self):
        return sum(group.policy_ticks for group in self.groups)

    @property
    def prefix_ticks(self):
        return sum(group.prefix_ticks for group in self.groups)

    @property
    def last_durations(self):
        return np.concatenate([group.last_durations for group in self.groups])

    @staticmethod
    def _info(rows):
        return {key: np.concatenate([row[key] for row in rows]) for key in ("status", "tick")}

    def reset(self, *, seed=None, mask=None):
        observations, infos = [], []
        for group, section in zip(self.groups, self.slices):
            obs, info = group.reset(seed=None if seed is None else seed + section.start,
                                    mask=None if mask is None else mask[section])
            observations.append(obs)
            infos.append(info)
        return np.concatenate(observations), self._info(infos)

    def step(self, actions):
        results = [group.step(actions[section]) for group, section in zip(self.groups, self.slices)]
        observations, rewards, terminal, truncated, infos = zip(*results)
        return (np.concatenate(observations), np.concatenate(rewards), np.concatenate(terminal),
                np.concatenate(truncated), self._info(infos))

    def close(self):
        for group in self.groups:
            group.close()
