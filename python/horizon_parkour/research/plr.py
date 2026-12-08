"""Seeded rank-based Prioritized Level Replay for an immutable training pool."""

from dataclasses import dataclass
from itertools import groupby
from math import fsum, isfinite
from random import Random


@dataclass(frozen=True)
class Level:
    fingerprint: str
    split: str
    frontier: bool = False


class LevelSampler:
    """Mix rank-based learning potential with age since the last rollout update."""

    def __init__(self, levels, *, mode, seed, rho=0.30, beta=1.0, score_alpha=0.30, frontier_weight=3.0):
        ordered = sorted(levels, key=lambda level: level.fingerprint)
        if not ordered or any(level.split != "train" or not level.fingerprint for level in ordered):
            raise ValueError("the replay population must contain train levels")
        self._levels = {level.fingerprint: level.frontier for level in ordered}
        if len(self._levels) != len(ordered):
            raise ValueError("duplicate level fingerprint")
        if (mode not in ("uniform", "plr") or not 0 <= rho <= 1 or not 0 < beta or not isfinite(beta)
                or not 0 < score_alpha <= 1 or not 1 <= frontier_weight or not isfinite(frontier_weight)):
            raise ValueError("invalid replay parameters")
        self._settings = {"mode": mode, "rho": rho, "beta": beta, "score_alpha": score_alpha,
                          "frontier_weight": frontier_weight}
        self._rng = Random(seed)
        self._updates = 0
        self._scores = dict.fromkeys(self._levels)
        self._last_sampled = dict.fromkeys(self._levels, 0)

    def probabilities(self):
        if self._settings["mode"] == "uniform":
            return dict.fromkeys(self._levels, 1 / len(self._levels))
        ranked = sorted(self._levels, key=self._rank_score, reverse=True)
        first_rank = 1
        top_rank = None
        priorities = {}
        for _, tied in groupby(ranked, key=self._rank_score):
            group = list(tied)
            rank = first_rank + (len(group) - 1) / 2
            if top_rank is None:
                top_rank = rank
            for level in group:
                prior = self._settings["frontier_weight"] if self._levels[level] else 1
                priorities[level] = prior * (rank / top_rank) ** (-1 / self._settings["beta"])
            first_rank += len(group)
        scale = max(priorities.values())
        priorities = {level: weight / scale for level, weight in priorities.items()}
        ages = {level: 1 + self._updates - tick for level, tick in self._last_sampled.items()}
        score_total, age_total = fsum(priorities.values()), sum(ages.values())
        rho = self._settings["rho"]
        return {level: (1 - rho) * (priorities[level] / score_total) + rho * (ages[level] / age_total)
                for level in self._levels}

    def _rank_score(self, level):
        score = self._scores[level]
        return -1 if score is None else score

    def sample(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("sample count must be a positive integer")
        probabilities = self.probabilities()
        return self._rng.choices(list(probabilities), weights=list(probabilities.values()), k=count)

    def update(self, scores):
        """Apply one feedback round, with one nonnegative score per visited level."""
        if scores.keys() - self._levels.keys():
            raise ValueError("feedback contains an unknown training level")
        if not scores or any(not isfinite(score) or score < 0 for score in scores.values()):
            raise ValueError("feedback requires finite nonnegative scores")
        self._updates += 1
        alpha = self._settings["score_alpha"]
        for level, score in scores.items():
            before = self._scores[level]
            self._scores[level] = float(score if before is None else before + alpha * (score - before))
            self._last_sampled[level] = self._updates

    def state_dict(self):
        return {"schema": 1, **self._settings, "frontier": self._levels.copy(), "updates": self._updates,
                "scores": self._scores.copy(), "last_sampled": self._last_sampled.copy(),
                "rng": self._rng.getstate()}

    def load_state_dict(self, state):
        if state["schema"] != 1 or any(state[key] != value for key, value in self._settings.items()):
            raise ValueError("checkpoint sampler settings differ")
        scores, last = state["scores"], state["last_sampled"]
        if state["frontier"] != self._levels or scores.keys() != self._levels.keys() or last.keys() != self._levels.keys():
            raise ValueError("checkpoint sampler population differs from train")
        updates = state["updates"]
        if type(updates) is not int or updates < 0 or any(
            type(last[level]) is not int or not 0 <= last[level] <= updates
            or (scores[level] is None) != (last[level] == 0)
            or (scores[level] is not None and (not isfinite(scores[level]) or scores[level] < 0))
            for level in self._levels
        ):
            raise ValueError("invalid checkpoint sampler feedback")
        rng_version, rng_values, spare = state["rng"]
        rng = Random()
        rng.setstate((rng_version, tuple(rng_values), spare))
        self._rng, self._updates = rng, updates
        self._scores, self._last_sampled = scores.copy(), last.copy()
