import unittest

from horizon_parkour.custom_course import GoalAttempt, GoalRewards
from horizon_parkour.six_jump import rank


class GoalRewardTest(unittest.TestCase):
    def test_grounded_progress_is_bounded_and_cannot_be_farmed(self):
        attempt = GoalAttempt(GoalRewards(), (0, 64, 0), ((10, 64, 0), (11, 64, 1)))
        self.assertEqual(attempt.step(1, (9, 64, 0), False, "running")["progress"], 0)
        self.assertAlmostEqual(attempt.step(2, (5, 64, 0), True, "running")["progress"], 0.05)
        for tick, x in enumerate([0, 5] * 10, 3):
            self.assertEqual(attempt.step(tick, (x, 64, 0), True, "running")["progress"], 0)
        self.assertAlmostEqual(attempt.step(23, (10, 64, 0), True, "running")["progress"], 0.049)
        self.assertEqual(attempt.progress, 0.99)
        self.assertEqual(attempt.step(24, (10, 64, 0), True, "truncated")["timeout"], -0.2)

    def test_native_success_ranks_first_and_falls_cannot_gain_progress(self):
        attempt = GoalAttempt(GoalRewards(progress=0), (0, 64, 0), ((2, 64, 0), (3, 64, 1)))
        self.assertEqual(attempt.step(1, (2, 64, 0), True, "fell")["fell"], -0.2)
        self.assertEqual(attempt.progress, 0)
        fell = attempt.summary("fell", 1)
        self.assertEqual(attempt.step(2, (2, 64, 0), True, "success")["finish"], 10)
        success = attempt.summary("success", 2)
        self.assertGreater(rank(success), rank({**fell, "reward": 100}))
        self.assertEqual(success["first_landed_ticks"], [])


class TimeCostTest(unittest.TestCase):
    def test_waiting_and_terminal_tick_are_charged_and_legacy_is_unchanged(self):
        attempt=GoalAttempt(GoalRewards(tick=-0.0001), (0,64,0), ((10,64,0),(11,64,1)))
        for tick in range(1,21):
            self.assertEqual(attempt.step(tick,(0,64,0),True,"running")["tick"],-0.0001)
        self.assertAlmostEqual(attempt.summary("running",20)["reward"],-0.002)
        parts=attempt.step(21,(10,64,0),True,"success")
        self.assertEqual(parts["tick"],-0.0001)
        self.assertEqual(parts["finish"],10)
        legacy=GoalAttempt(GoalRewards(),(0,64,0),((10,64,0),(11,64,1)))
        self.assertEqual(sum(legacy.step(1,(0,64,0),True,"running").values()),0)
        with self.assertRaises(ValueError): GoalRewards(tick=0.01)


class AwayCostTest(unittest.TestCase):
    def make(self):
        return GoalAttempt(GoalRewards(away=-0.01), (0,64,0), ((10,64,0),(11,64,1)))

    def test_only_positive_distance_changes_are_charged_each_time(self):
        attempt = self.make()
        self.assertEqual(attempt.step(1,(0,64,0),True,"running")["away"],0)
        self.assertEqual(attempt.step(2,(2,64,0),True,"running")["away"],0)
        self.assertAlmostEqual(attempt.step(3,(1,64,0),True,"running")["away"],-0.01)
        self.assertEqual(attempt.step(4,(2,64,0),True,"running")["away"],0)
        self.assertAlmostEqual(attempt.step(5,(1,64,0),True,"running")["away"],-0.01)
        self.assertAlmostEqual(attempt.summary("running",5)["reward_components"]["away"],-0.02)

    def test_airborne_and_terminal_motion_and_fresh_attempt(self):
        attempt=self.make()
        parts=attempt.step(1,(0,67,0),False,"running")
        self.assertAlmostEqual(parts["away"],-0.01*((109**0.5)-10))
        parts=attempt.step(2,(0,60,0),False,"fell")
        self.assertLess(parts["away"],0)
        self.assertEqual(parts["fell"],-0.2)
        self.assertEqual(self.make().step(1,(0,64,0),True,"running")["away"],0)
        legacy=GoalAttempt(GoalRewards(),(0,64,0),((10,64,0),(11,64,1)))
        self.assertEqual(legacy.step(1,(-10,64,0),True,"running")["away"],0)
        for value in (0.01,float("nan"),float("-inf")):
            with self.assertRaises(ValueError): GoalRewards(away=value)
