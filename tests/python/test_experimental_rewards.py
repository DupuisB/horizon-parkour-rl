"""Native deterministic reward and lifecycle verification."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour.experimental_rewards import (
    GOAL_POTENTIAL, GUIDED_POTENTIAL, ORDERED_LANDING, ORDERED_LANDING_V2,
    SCORED_DEADLINE, SPARSE, STAGED_LIKE_CROUCH_PENALTY,
)
from horizon_parkour.full_map import AUTONOMOUS_TASK, GUIDED_TASK, FullMapBatch

ROOT = Path(__file__).resolve().parents[2]
NEUTRAL = [0, 0, 0, 0, 0, 3]
PROFILES = ((GUIDED_TASK, SPARSE), (GUIDED_TASK, GUIDED_POTENTIAL),
            (GUIDED_TASK, ORDERED_LANDING), (GUIDED_TASK, ORDERED_LANDING_V2),
            (AUTONOMOUS_TASK, SPARSE), (AUTONOMOUS_TASK, GOAL_POTENTIAL))


def fixture(name, *, marked=True):
    course = json.loads((ROOT / f"fixtures/courses/{name}.json").read_text())
    if marked:
        targets = ([entry["position"] for entry in course["blocks"][2:-1]] if name == "six-jump"
                   else [{"x": 0, "y": 63, "z": 1}])
        course["route"] = {"version": 1, "targets": targets}
    return course


class ExperimentalNativeTest(unittest.TestCase):
    def batch(self, course, task, reward, **kwargs):
        batch = FullMapBatch(json.dumps(course), kwargs.pop("slots", 1), task=task,
                             reward_version=reward, termination_version=SCORED_DEADLINE, **kwargs)
        self.addCleanup(batch.close)
        return batch

    def test_walking_cannot_credit_and_spawn_support_targets_are_rejected(self):
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            course = fixture("flat-platform")
            batch = self.batch(course, GUIDED_TASK, reward, max_ticks=12)
            batch.reset()
            crossed = False
            for _ in range(12):
                _, _, term, trunc, info = batch.step([[1, 0, 0, 0, 0, 3]])
                crossed |= 1 <= info["position"][0, 2] < 2
                self.assertEqual(batch.attempts[0].next_target, 0)
                self.assertIsNone(info["landed_on"][0])
                if term[0] or trunc[0]:
                    break
            self.assertTrue(crossed)
            course["spawn"]["position"] = [.5, 64, 1.5]
            # M1 explicitly forbids an authored target overlapping spawn support.
            with self.assertRaisesRegex(ValueError, "overlaps spawn support"):
                self.batch(course, GUIDED_TASK, reward, max_ticks=3)

    def test_sparse_controls_have_no_tick_or_transition_cost(self):
        for task in (GUIDED_TASK, AUTONOMOUS_TASK):
            batch = self.batch(fixture("flat-platform"), task, SPARSE, max_ticks=4)
            batch.reset()
            for action in ([0, 0, 0, 1, 1, 3], [0, 0, 1, 0, 0, 3], [0, 0, 0, 1, 1, 3]):
                _, paid, term, trunc, info = batch.step([action])
                self.assertEqual(info["status"][0], "running")
                self.assertFalse(term[0] or trunc[0])
                self.assertEqual(paid[0], 0)

    def test_native_out_of_order_contact_and_fall_contact_cannot_advance(self):
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            for fall in (False, True):
                course = fixture("flat-platform")
                target = {"x": 0, "y": 63, "z": 1}
                course["route"]["targets"] = ([target] if fall else
                                                [{"x": 0, "y": 63, "z": 0}, target])
                course["spawn"]["position"] = [.5, 65, 1.5]
                batch = self.batch(course, GUIDED_TASK, reward, max_ticks=12,
                                   fall_below_y=64.1 if fall else 59)
                batch.reset()
                contact = None
                for _ in range(12):
                    _, _, term, trunc, info = batch.step([NEUTRAL])
                    self.assertEqual(batch.attempts[0].next_target, 0)
                    self.assertEqual(info["reward_components"][0]["landing"], 0)
                    contact = info["landed_on"][0]
                    if contact is not None or term[0] or trunc[0]:
                        break
                self.assertEqual(contact, (0, 63, 1))
                self.assertEqual(info["status"][0], "fell" if fall else "running")

    def test_native_landing_then_masked_reset_replays_all_guided_rewards(self):
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            with self.subTest(reward=reward):
                batch = self.batch(fixture("six-jump"), GUIDED_TASK, reward, slots=2, max_ticks=19, record=True)
                initial, _ = batch.reset(seed=5)
                episodes = []
                for repeat in range(2):
                    frames = []
                    for tick in range(1, 20):
                        forward = int(3 <= tick <= 8)
                        obs, paid, term, trunc, info = batch.step(
                            [[forward, 0, int(tick == 8), forward, 0, 3], NEUTRAL], active=[True, False])
                        frames.append((info["position"].copy(), paid.copy()))
                        self.assertEqual(batch.attempts[0].next_target, int(tick == 19))
                        self.assertEqual(batch.attempts[1].next_target, 0)
                        self.assertEqual(paid[1], 0)
                        self.assertEqual(info["reward_components"][0]["landing"],
                                         .2 if reward == ORDERED_LANDING and tick == 19 else 0)
                    self.assertFalse(term[0])
                    self.assertTrue(trunc[0])
                    self.assertEqual(info["status"][0], "truncated")
                    self.assertEqual(info["landed_on"][0], (0, 63, 4))
                    self.assertEqual(batch.attempts[0].potential, 0)
                    self.assertEqual(info["reward_components"][0]["deadline"], -.2)
                    self.assertEqual(len(info["finished"][0][1]), 20)
                    summary = info["finished"][0][0]
                    self.assertEqual(summary["highest_landed"], 1)
                    self.assertEqual(summary["first_landed_ticks"], [19, None, None, None, None])
                    self.assertIsNone(summary["highest_reached"])
                    self.assertIsNone(summary["first_reached_ticks"])
                    self.assertEqual(batch.platform_count, 5)
                    episodes.append(frames)
                    reset, _ = batch.reset(mask=[True, False])
                    for key in reset:
                        np.testing.assert_array_equal(reset[key], initial[key])
                    self.assertEqual(batch.attempts[0].components["landing"], 0)
                    self.assertEqual(batch.attempts[0].landed, [None] * 5)
                for left, right in zip(*episodes):
                    for a, b in zip(left, right):
                        np.testing.assert_array_equal(a, b)

    def test_native_two_ordered_landings_and_revisit_preserve_first_ticks(self):
        course = fixture("flat-platform")
        course["spawn"]["position"] = [.5, 65, 1.5]
        course["route"]["targets"].append({"x": 1, "y": 63, "z": 1})
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            batch = self.batch(course, GUIDED_TASK, reward, max_ticks=36)
            batch.reset()
            contacts = []
            for tick in range(1, 37):
                prior = batch.attempts[0].closest
                _, _, _, _, info = batch.step([[0, int(7 <= tick <= 10), int(tick in (7, 20)), 0, 0, 3]])
                if info["landed_on"][0] is not None:
                    contacts.append((tick, info["landed_on"][0]))
                if tick in (6, 18):
                    self.assertGreater(batch.attempts[0].closest, prior)
                    self.assertAlmostEqual(batch.attempts[0].closest, .5)
            self.assertEqual(contacts, [(6, (0, 63, 1)), (18, (1, 63, 1)), (31, (1, 63, 1))])
            summary = info["finished"][0][0]
            self.assertEqual(summary["highest_landed"], 2)
            self.assertEqual(summary["completed_targets"], 2)
            self.assertEqual(summary["first_landed_ticks"], [6, 18])
            self.assertEqual(summary["closest_to_next"], .5)  # Finish is now pending.
            self.assertEqual(batch.platform_count, 2)

    def test_native_success_shortcut_fall_deadline_and_settling(self):
        for task, reward in PROFILES:
            for y, z, cutoff, expected in ((65, 2.5, 59, "success"),
                                          (65, -.5, 64, "fell"), (64, 2.5, 59, "truncated")):
                with self.subTest(task=task, reward=reward, expected=expected):
                    course = fixture("flat-platform")
                    course["spawn"]["position"] = [1.5, y, z]
                    batch = self.batch(course, task, reward, max_ticks=12, fall_below_y=cutoff)
                    batch.reset()
                    for _ in range(12):
                        _, paid, term, trunc, info = batch.step([NEUTRAL])
                        if term[0] or trunc[0]:
                            break
                    self.assertEqual(info["status"][0], expected)
                    attempt = batch.attempts[0]
                    self.assertEqual(attempt.next_target, 0)
                    self.assertEqual(attempt.potential, 0)
                    component = {"success": "finish", "fell": "fell", "truncated": "deadline"}[expected]
                    expected_value = (
                        (1.0 if expected == "success" else 0.0)
                        if reward == ORDERED_LANDING_V2
                        else (10 if expected == "success" else -.2)
                    )
                    self.assertEqual(info["reward_components"][0][component], expected_value)
                    self.assertAlmostEqual(paid[0], sum(info["reward_components"][0].values()))
                    if reward in (SPARSE, ORDERED_LANDING):
                        self.assertEqual(attempt.reward, 10 if expected == "success" else -.2)

    def test_ordered_landing_v2_applies_crouch_penalty_in_full_map_batch(self):
        course = fixture("flat-platform")
        batch = self.batch(course, GUIDED_TASK, ORDERED_LANDING_V2, max_ticks=6, fall_below_y=59)
        batch.reset()
        _, paid, _, _, info = batch.step([[0, 0, 0, 0, 1, 3]])
        self.assertAlmostEqual(info["reward_components"][0]["crouch"], -STAGED_LIKE_CROUCH_PENALTY)
        self.assertAlmostEqual(paid[0], sum(info["reward_components"][0].values()))

    def test_autonomous_routes_leave_observations_outcomes_and_rewards_identical(self):
        for reward in (SPARSE, GOAL_POTENTIAL):
            for y, z, cutoff in ((65, 2.5, 59), (65, -.5, 64), (64, 2.5, 59)):
                bare = fixture("flat-platform", marked=False)
                bare["spawn"]["position"] = [1.5, y, z]
                marked = deepcopy(bare)
                marked["route"] = fixture("flat-platform")["route"]
                batches = [self.batch(course, AUTONOMOUS_TASK, reward, max_ticks=12, fall_below_y=cutoff)
                           for course in (bare, marked)]
                a, b = [batch.reset(seed=7)[0] for batch in batches]
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                for _ in range(12):
                    a, b = [batch.step([NEUTRAL]) for batch in batches]
                    for key in a[0]:
                        np.testing.assert_array_equal(a[0][key], b[0][key])
                    for left, right in zip(a[1:4], b[1:4]):
                        np.testing.assert_array_equal(left, right)
                    self.assertEqual(a[4]["reward_components"], b[4]["reward_components"])
                    np.testing.assert_array_equal(a[4]["status"], b[4]["status"])
                    if a[2][0] or a[3][0]:
                        self.assertEqual(a[4]["finished"], b[4]["finished"])
                        break
