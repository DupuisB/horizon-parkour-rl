"""Seeded, two-tick control disturbances at an ordered landing during training."""

import numpy as np


ARRIVAL_CONTROLS = ((5, 0), (5, 6), (3, 0))


class ArrivalDisturbance:
    def __init__(self, slots, seed, probability, stages=None):
        self.rng = np.random.default_rng(seed ^ 0x69D85)
        self.probability = probability
        self.stages = None if stages is None else np.asarray(stages, dtype=np.intp)
        self.stage = np.full(slots, -1, dtype=np.intp)
        self.age = np.zeros(slots, dtype=np.intp)
        self.delay = np.zeros(slots, dtype=np.intp)
        self.axis = np.zeros(slots, dtype=np.intp)
        self.value = np.zeros(slots, dtype=np.intp)
        self.changed_ticks = 0

    def reset(self, mask, passed, depth):
        self.stage[mask] = -1
        self.age[mask] = 0
        eligible = np.flatnonzero(mask & (passed + 1 < depth))
        for slot in eligible[self.rng.random(len(eligible)) < self.probability]:
            if self.stages is None:
                self.stage[slot] = self.rng.integers(passed[slot] + 1, depth)
            else:
                available = self.stages[(self.stages > passed[slot]) & (self.stages < depth)]
                if not available.size:
                    continue
                self.stage[slot] = self.rng.choice(available)
            self.delay[slot] = self.rng.integers(3)
            self.axis[slot], self.value[slot] = ARRIVAL_CONTROLS[self.rng.integers(len(ARRIVAL_CONTROLS))]

    def apply(self, actions, active, passed):
        scheduled = active & (passed == self.stage) & (self.age >= self.delay) & (self.age < self.delay + 2)
        slots = np.flatnonzero(scheduled)
        columns = self.axis[slots]
        values = self.value[slots]
        count = int(np.count_nonzero(actions[slots, columns] != values))
        if not count:
            return actions
        executed = actions.copy()
        executed[slots, columns] = values
        self.changed_ticks += count
        return executed

    def advance(self, active, gained):
        self.age[active] += 1
        self.age[gained] = 0
