"""Deterministic draws, feedback, rehearsal and checkpoint contracts for PLR."""

import json
import unittest

from horizon_parkour.research.plr import Level, LevelSampler


LEVELS = [Level(name, "train", name == "frontier") for name in ("easy", "frontier", "unseen")]


class PLRSamplerTests(unittest.TestCase):
    def test_uniform_and_plr_are_seeded_and_order_independent(self):
        for mode in ("uniform", "plr"):
            first = LevelSampler(LEVELS, mode=mode, seed=83)
            second = LevelSampler(reversed(LEVELS), mode=mode, seed=83)
            for _ in range(10):
                self.assertEqual(first.sample(16), second.sample(16))
                for sampler in (first, second):
                    sampler.update({"easy": 0.3, "frontier": 0.8})
            self.assertEqual(first.state_dict(), second.state_dict())
            if mode == "uniform":
                self.assertEqual(set(first.probabilities().values()), {1 / 3})

    def test_rank_scores_temperature_and_frontier_prior(self):
        cold = LevelSampler(LEVELS, mode="plr", seed=1, rho=0, beta=0.5, frontier_weight=1)
        warm = LevelSampler(LEVELS, mode="plr", seed=1, rho=0, beta=2, frontier_weight=1)
        for sampler in (cold, warm):
            initial = sampler.probabilities()
            self.assertEqual(set(initial.values()), {1 / 3})
            sampler.update({"easy": 0.1, "frontier": 0.8, "unseen": 0.1})
            weights = sampler.probabilities()
            self.assertAlmostEqual(sum(weights.values()), 1)
            self.assertGreater(weights["frontier"], weights["easy"])
            self.assertEqual(weights["unseen"], weights["easy"])
        self.assertGreater(cold.probabilities()["frontier"], warm.probabilities()["frontier"])
        prior = LevelSampler(LEVELS, mode="plr", seed=1, rho=0, frontier_weight=3)
        self.assertAlmostEqual(prior.probabilities()["frontier"], 3 / 5)

    def test_staleness_gives_mastered_and_unseen_levels_rehearsal(self):
        sampler = LevelSampler(LEVELS, mode="plr", seed=220, rho=0.5, frontier_weight=1)
        for _ in range(20):
            sampler.update({"easy": 0, "frontier": 1})
        before = sampler.probabilities()
        for _ in range(50):
            sampler.update({"frontier": 1})
        weights = sampler.probabilities()
        self.assertGreater(weights["easy"], before["easy"])
        self.assertGreater(weights["unseen"], weights["easy"])
        samples = sampler.sample(1000)
        self.assertGreater(samples.count("easy"), 100)
        self.assertGreater(samples.count("unseen"), 100)

    def test_default_prior_does_not_starve_learnable_level_for_flat_zero_solve_levels(self):
        levels = [Level("learnable", "train"), Level("flat", "train", frontier=True),
                  Level("noisy_flat", "train", frontier=True)]
        sampler = LevelSampler(levels, mode="plr", seed=12)
        self.assertEqual(set(sampler.probabilities().values()), {1 / 3})
        for _ in range(30):
            # Zero-solve walls provide zero or low rollout value error. All levels have the same age.
            sampler.update({"learnable": 0.35, "flat": 0.0, "noisy_flat": 0.015})
        draws = sampler.sample(1000)
        self.assertGreater(draws.count("learnable"), 450)
        self.assertGreater(draws.count("flat"), 100)
        self.assertGreater(draws.count("noisy_flat"), 100)

    def test_json_checkpoint_resumes_scores_ages_and_draws(self):
        source = LevelSampler(LEVELS, mode="plr", seed=77, rho=0.7, score_alpha=0.25)
        source.update({"frontier": 1})
        source.sample(7)
        source.update({"easy": 0, "frontier": 3})
        self.assertEqual(source.state_dict()["scores"]["frontier"], 1.5)
        expected_state = json.loads(json.dumps(source.state_dict()))
        clone = LevelSampler(LEVELS, mode="plr", seed=2, rho=0.7, score_alpha=0.25)
        clone.load_state_dict(expected_state)
        self.assertEqual(clone.probabilities(), source.probabilities())
        self.assertEqual(clone.sample(40), source.sample(40))
        clone.update({"unseen": 0.8})
        source.update({"unseen": 0.8})
        self.assertEqual(clone.state_dict(), source.state_dict())

    def test_training_population_cannot_admit_evaluation_fingerprints(self):
        for split in ("dev", "held-out", "v3"):
            with self.assertRaisesRegex(ValueError, "train"):
                LevelSampler([*LEVELS, Level("test-only", split)], mode="plr", seed=5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            LevelSampler([*LEVELS, LEVELS[0]], mode="uniform", seed=5)
        sampler = LevelSampler(LEVELS, mode="plr", seed=6)
        before = sampler.state_dict()
        with self.assertRaisesRegex(ValueError, "unknown"):
            sampler.update({"easy": 1, "dev-fingerprint": 1})
        self.assertEqual(sampler.state_dict(), before)
        for key in ("scores", "last_sampled"):
            state = sampler.state_dict()
            state[key]["held-out-fingerprint"] = 1
            with self.assertRaisesRegex(ValueError, "population"):
                sampler.load_state_dict(state)
        self.assertEqual(sampler.state_dict(), before)

    def test_invalid_inputs_leave_state_unchanged(self):
        for options in ({"rho": 1.1}, {"beta": 0}, {"frontier_weight": float("nan")}, {"score_alpha": 0}):
            with self.assertRaises(ValueError):
                LevelSampler(LEVELS, mode="plr", seed=3, **options)
        sampler = LevelSampler(LEVELS, mode="plr", seed=4)
        before = sampler.state_dict()
        for score in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                sampler.update({"frontier": score})
        self.assertEqual(sampler.state_dict(), before)
