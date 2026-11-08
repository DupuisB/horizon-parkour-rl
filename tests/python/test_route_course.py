import json
import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import Resources
from horizon_parkour.route_course import OrderedAttempt, OrderedRoute, RouteBatch
from horizon_parkour.six_jump import Rewards, SixJumpBatch


COURSE = (Path(__file__).resolve().parents[2] / "fixtures/courses/six-jump.json").read_text()
MARKED = json.loads(COURSE)
MARKED["route"] = {"version": 1, "targets": [block["position"] for block in MARKED["blocks"][2:-1]]}


class OrderedRewardTest(unittest.TestCase):
    def test_only_next_landing_advances_and_native_finish_wins_even_with_a_skip(self):
        route = OrderedRoute(MARKED)
        attempt = OrderedAttempt(Rewards(), route)
        first, second = route.blocks[:2]
        self.assertEqual(attempt.step(1, route.centers[2], second, "running")["landing"], 0)
        self.assertEqual(attempt.step(2, route.centers[1], None, "running")["landing"], 0)
        self.assertEqual(attempt.step(3, route.centers[1], first, "running")["landing"], 1)
        for tick in range(4, 14):
            self.assertEqual(sum(attempt.step(tick, route.centers[1], first, "running").values()), 0)
        self.assertEqual(attempt.step(14, route.centers[-1], None, "running")["finish"], 0)
        self.assertLess(attempt.summary("running", 14)["route_progress"], 1.0)
        self.assertEqual(attempt.step(15, route.centers[-1], (3, 64, 23), "success")["finish"], 10)
        summary = attempt.summary("success", 15)
        self.assertEqual(summary["first_landed_ticks"], [3, None, None, None, None, 15])
        self.assertEqual(summary["route_progress"], 1.0)

    def test_terminal_penalties_and_bounded_projection(self):
        route = OrderedRoute(MARKED)
        attempt = OrderedAttempt(Rewards(), route)
        middle = (route.centers[0] + route.centers[1]) / 2
        self.assertAlmostEqual(attempt.step(1, middle, None, "running")["progress"], 0.05)
        for tick in range(2, 12):
            pos = middle if tick % 2 else route.centers[0]
            self.assertEqual(sum(attempt.step(tick, pos, None, "running").values()), 0)
        self.assertEqual(attempt.step(12, middle, None, "truncated")["timeout"], -0.2)
        attempt = OrderedAttempt(Rewards(), route)
        self.assertEqual(attempt.step(1, middle, None, "fell")["fell"], -0.2)
        self.assertEqual(attempt.summary("fell", 1)["route_progress"], 0.0)


class NativeOrderedRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batches(self, **options):
        original = SixJumpBatch(COURSE, 1, resources=self.resources, rewards=Rewards(), **options)
        self.addCleanup(original.close)
        route = RouteBatch(json.dumps(MARKED), 1, resources=self.resources, rewards=Rewards(), **options)
        self.addCleanup(route.close)
        for batch in (original, route):
            obs, _ = batch.reset(seed=42)
            self.assertEqual(obs.shape, (1, 424))
            self.assertEqual(batch.single_action_space.nvec.tolist(), [3, 3, 2, 2, 6])
            self.assertEqual(obs[0, -1], 0.5)
        return original, route

    def test_held_jump_repeats_without_milestone_credit(self):
        batches = self.batches(max_ticks=40)
        for batch in batches:
            jumps, landings = [], []
            for tick in range(1, 41):
                _, _, _, truncated, info = batch.step([[0, 0, 1, 0, 0]])
                if info["jumped"][0]:
                    jumps.append(tick)
                if info["landed_on"][0] is not None:
                    landings.append(tick)
            self.assertGreaterEqual(len(jumps), 2)
            self.assertLess(landings[0], jumps[1])
            self.assertTrue(truncated[0])
            self.assertEqual(info["finished"][0][0]["reward"], -0.2)

    def test_sprint_landing_target_and_fall_match_original(self):
        original, route = self.batches(max_ticks=48, fall_below_y=60, record=True)
        for tick in range(1, 49):
            forward = int(3 <= tick <= 8 or tick > 19)
            action = [[forward, 0, int(tick == 8), forward, 0]]
            legacy = original.step(action)
            obs, _, term, _, info = route.step(action)
            np.testing.assert_array_equal(obs, legacy[0])
            if tick == 3:
                self.assertTrue(obs[0, 4])
            if tick == 19:
                self.assertEqual(info["landed_on"][0], (0, 63, 4))
                self.assertEqual(info["reward_components"][0]["landing"], 1.0)
                self.assertAlmostEqual(obs[0, -1], (8.5 - info["position"][0, 2]) / 8)
            if term[0]:
                summary, frames = info["finished"][0]
                self.assertEqual(summary["status"], "fell")
                self.assertEqual(summary["reward_components"]["fell"], -0.2)
                self.assertEqual(summary["first_landed_ticks"], [19, None, None, None, None, None])
                self.assertEqual(len(frames), tick + 1)
                break
        else:
            self.fail("agent did not fall")

    def test_native_parser_rejects_bad_or_missing_route(self):
        for metadata, error in (({"version": 2, "targets": MARKED["route"]["targets"]}, "unsupported version"),
                                (None, "requires explicit intermediate targets")):
            with self.assertRaisesRegex(ValueError, error):
                RouteBatch(json.dumps({**MARKED, "route": metadata}), 1,
                           resources=self.resources, rewards=Rewards())
