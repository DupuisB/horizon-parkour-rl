"""Pure standard-library checks; no native resources or PPO runtime required."""

from copy import deepcopy
from math import sqrt
from pathlib import Path
import sys
import unittest

# Import the standalone engine without loading the package's native extension.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/horizon_parkour"))
from experimental_rewards import (
    GAMMA, GOAL_POTENTIAL, GUIDED_POTENTIAL, ORDERED_LANDING, ORDERED_LANDING_V2,
    SCORED_DEADLINE, SPARSE, STAGED_LIKE_CROUCH_PENALTY, STAGED_LIKE_PROGRESS_WEIGHT,
    RewardState, RewardSystem, rectangle_distance,
)

GUIDED_TASK = "guided_parkour_v1"
AUTONOMOUS_TASK = "autonomous_parkour_v1"


def arithmetic_course():
    # Minimal deterministic geometry for pure reward arithmetic, not a training course.
    return {"spawn": {"position": [0, 64, .5]},
            "goal": {"min": {"x": 12, "y": 63, "z": 0},
                     "max": {"x": 13, "y": 63, "z": 1}},
            "route": {"targets": [{"x": 4, "y": 63, "z": 0},
                                  {"x": 8, "y": 65, "z": 0}]}}


def system(version, course=None):
    task = AUTONOMOUS_TASK if version == GOAL_POTENTIAL else GUIDED_TASK
    return RewardSystem.from_course(course or arithmetic_course(), task, version, SCORED_DEADLINE)


class ExperimentalArithmeticTest(unittest.TestCase):
    def test_custom_rewards_disable_progress_and_change_terminal_rewards(self):
        reward = RewardSystem.from_course(
            arithmetic_course(), AUTONOMOUS_TASK, GOAL_POTENTIAL, SCORED_DEADLINE,
            coefficients={"progress_weight": 0.0, "finish_reward": 3.5,
                          "fall_penalty": 0.75, "timeout_penalty": 1.25},
        )
        for status, component, expected in (
            ("success", "finish", 3.5), ("fell", "fell", -0.75),
            ("truncated", "deadline", -1.25),
        ):
            with self.subTest(status=status):
                state = RewardState(reward)
                self.assertEqual(state.step(1, [5, 64, .5], None, "running")["shaping"], 0)
                parts = state.step(2, [6, 64, .5], None, status)
                self.assertEqual(parts["shaping"], 0)
                self.assertEqual(parts[component], expected)
                self.assertEqual(state.reward, expected)

    def test_reporting_tracks_once_only_landings_and_current_stage_distance(self):
        state = RewardState(system(SPARSE))
        self.assertEqual(state.closest, 4)
        state.step(1, [2, 64, .5], None, "running")
        self.assertEqual(state.closest, 2)
        state.step(2, [4.5, 64, .5], None, "running")
        self.assertEqual(state.closest, 0)
        self.assertEqual(state.summary("running", 2)["first_landed_ticks"], [None, None])
        state.step(3, [4.5, 64, .5], (4, 63, 0), "running")
        self.assertAlmostEqual(state.closest, sqrt(3.5**2 + 2**2))
        state.step(4, [8.5, 66, .5], None, "running")
        self.assertEqual(state.closest, 0)
        state.step(5, [8.5, 66, .5], (8, 65, 0), "running")
        self.assertAlmostEqual(state.closest, sqrt(3.5**2 + 2**2))
        state.step(6, [8.5, 66, .5], (8, 65, 0), "running")
        state.step(7, [12, 64, .5], None, "success")
        summary = state.summary("success", 7)
        self.assertEqual(summary["highest_landed"], 2)  # Finish is counted separately.
        self.assertEqual(summary["first_landed_ticks"], [3, 5])
        self.assertIsNone(summary["highest_reached"])
        self.assertIsNone(summary["first_reached_ticks"])
        self.assertEqual(summary["closest_to_next"], 0)
        summary["first_landed_ticks"][0] = None
        self.assertEqual(state.landed, [3, 5])
        reset = RewardState(state.system)
        self.assertEqual(reset.landed, [None, None])
        self.assertEqual(reset.closest, 4)

    def test_top_rectangles_fixed_normalization_and_clipping(self):
        reward = system(GUIDED_POTENTIAL)
        for actual, expected in zip(reward.normalizers, [4, sqrt(3.5**2 + 2**2), sqrt(3.5**2 + 2**2)]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(rectangle_distance([14, 64, 2], reward.finish), 0)
        self.assertEqual(rectangle_distance([15, 66, 4], reward.finish), 3)
        self.assertEqual(reward.potential([-100, 64, .5], 0), 0)
        self.assertAlmostEqual(reward.potential([2, 64, .5], 0), 1 / 12)
        self.assertAlmostEqual(reward.potential([4.5, 64, .5], 0), 1 / 6)
        self.assertEqual(reward.potential([12, 64, .5], 2), .5)
        # Normalizers are fixed from authored anchors and clamped to one block.
        close = arithmetic_course()
        close["spawn"]["position"] = [3.5, 64, .5]
        near = system(GUIDED_POTENTIAL, close)
        self.assertEqual(near.normalizers[0], 1)
        self.assertAlmostEqual(RewardState(near).potential, 1 / 12)

    def test_guided_transition_arithmetic_switches_only_after_landing(self):
        state = RewardState(system(GUIDED_POTENTIAL))
        first = state.step(1, [2, 64, .5], None, "running")
        self.assertAlmostEqual(first["shaping"], GAMMA / 12)
        # Proximity can change q but never k; a skipped target contact also cannot advance k.
        state.step(2, [8.5, 66, .5], (8, 65, 0), "running")
        self.assertEqual(state.next_target, 0)
        before = state.potential
        landing = state.step(3, [4.5, 64, .5], (4, 63, 0), "running")
        self.assertEqual(state.next_target, 1)
        self.assertAlmostEqual(state.potential, 1 / 6)
        self.assertAlmostEqual(landing["shaping"], GAMMA / 6 - before)
        self.assertEqual(landing["landing"], 0)
        state.step(4, [4.5, 64, .5], (4, 63, 0), "running")
        self.assertEqual(state.next_target, 1)
        state.step(5, [8.5, 66, .5], (8, 65, 0), "running")
        self.assertEqual(state.next_target, 2)
        self.assertAlmostEqual(state.potential, 1 / 3)

    def test_autonomous_arithmetic_ignores_route_without_reading_it(self):
        course = arithmetic_course()
        course["route"] = object()  # Would fail if the reward attempted to inspect metadata.
        reward = RewardSystem.from_course(course, AUTONOMOUS_TASK, GOAL_POTENTIAL, SCORED_DEADLINE)
        self.assertEqual(reward.normalizers, (12,))
        self.assertEqual(reward.targets, ())
        state = RewardState(reward)
        self.assertEqual(state.step(1, [6, 64, .5], None, "running")["shaping"], GAMMA * .25)
        self.assertEqual(state.step(2, [6, 64, .5], None, "running")["shaping"], (GAMMA - 1) * .25)
        self.assertEqual(state.step(3, [12, 64, .5], None, "success")["shaping"], -.25)
        close = deepcopy(course)
        close["spawn"]["position"] = [11.5, 64, .5]
        near = RewardSystem.from_course(close, AUTONOMOUS_TASK, GOAL_POTENTIAL, SCORED_DEADLINE)
        self.assertEqual(near.normalizers, (1,))
        self.assertEqual(near.potential(near.spawn, 0), .25)

    def test_discounted_potential_telescopes_with_nonzero_initial_and_terminal(self):
        for version in (GUIDED_POTENTIAL, GOAL_POTENTIAL):
            course = arithmetic_course()
            course["spawn"]["position"] = [3.5 if version == GUIDED_POTENTIAL else 11.5, 64, .5]
            for terminal in (None, "success", "fell", "truncated"):
                with self.subTest(version=version, terminal=terminal):
                    state = RewardState(system(version, course))
                    initial = state.potential
                    self.assertGreater(initial, 0)
                    total = 0
                    for tick, feet in enumerate(([4.5, 64, .5], [6, 65, .5], [8.5, 66, .5]), 1):
                        contact = (4, 63, 0) if tick == 1 else None
                        parts = state.step(tick, feet, contact, terminal if tick == 3 and terminal else "running")
                        total += GAMMA ** (tick - 1) * parts["shaping"]
                    self.assertAlmostEqual(total, -initial + GAMMA**3 * state.potential, places=14)
                    if terminal:
                        self.assertEqual(state.potential, 0)

    def test_ordered_once_no_proximity_no_shortcut_and_bounded_total(self):
        state = RewardState(system(ORDERED_LANDING))
        for contact in (None, (8, 65, 0)):
            self.assertEqual(sum(state.step(1, [8.5, 66, .5], contact, "running").values()), 0)
            self.assertEqual(state.next_target, 0)
        self.assertEqual(state.step(2, [4.5, 64, .5], (4, 63, 0), "running")["landing"], .5)
        self.assertEqual(state.step(3, [4.5, 64, .5], (4, 63, 0), "running")["landing"], 0)
        self.assertEqual(state.step(4, [8.5, 66, .5], (8, 65, 0), "running")["landing"], .5)
        self.assertEqual(state.components["landing"], 1)
        self.assertEqual(state.step(5, [8.5, 66, .5], (8, 65, 0), "running")["landing"], 0)
        # Guard the floating-point cap for counts whose repeated 1/N can exceed one.
        for count in (3, 6, 9, 17):
            course = arithmetic_course()
            course["route"]["targets"] = [dict(x=x, y=63, z=0) for x in range(count)]
            state = RewardState(system(ORDERED_LANDING, course))
            for target in state.system.targets:
                parts = state.step(1, [0, 64, 0], target, "running")
                self.assertAlmostEqual(parts["landing"], 1 / count)
            self.assertLessEqual(state.components["landing"], 1)
            self.assertAlmostEqual(state.components["landing"], 1)

    def test_terminal_base_reward_potential_and_fall_precedence(self):
        for version in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING, GOAL_POTENTIAL):
            for status, component, expected in (("success", "finish", 10), ("fell", "fell", -.2),
                                                ("truncated", "deadline", -.2)):
                with self.subTest(version=version, status=status):
                    state = RewardState(system(version))
                    state.step(1, [2, 64, .5], None, "running")
                    before = state.potential
                    parts = state.step(2, [4.5, 64, .5], (4, 63, 0), status)
                    self.assertEqual(parts[component], expected)
                    self.assertEqual(parts["shaping"], -before)
                    self.assertEqual(state.potential, 0)
                    self.assertEqual(state.next_target, int(status != "fell" and version != GOAL_POTENTIAL))
                    self.assertAlmostEqual(state.summary(status, 2)["reward"], sum(state.components.values()))
            for status in ("invalid_player_state", "physics_error"):
                with self.assertRaisesRegex(RuntimeError, status):
                    RewardState(system(version)).step(1, [0, 64, 0], None, status)

    def test_contract_rejects_unknown_mismatched_and_empty_guidance(self):
        for task, reward, termination in ((AUTONOMOUS_TASK, GUIDED_POTENTIAL, SCORED_DEADLINE),
                                          (GUIDED_TASK, GOAL_POTENTIAL, SCORED_DEADLINE),
                                          (GUIDED_TASK, SPARSE, None),
                                          (GUIDED_TASK, "experimental_sparse_v2", SCORED_DEADLINE)):
            with self.assertRaises(ValueError):
                RewardSystem.from_course(arithmetic_course(), task, reward, termination)
        for route in (None, {"targets": []}):
            course = arithmetic_course()
            if route is None:
                del course["route"]
            else:
                course["route"] = route
            with self.assertRaisesRegex(ValueError, "at least one authored target"):
                system(GUIDED_POTENTIAL, course)

    def test_ordered_landing_v2_matches_staged_rewards(self):
        state = RewardState(system(ORDERED_LANDING_V2))
        approach = state.step(1, [2, 64, .5], None, "running")
        self.assertAlmostEqual(approach["shaping"], STAGED_LIKE_PROGRESS_WEIGHT * 2.0)
        self.assertEqual(approach["crouch"], 0.0)
        retreat = state.step(2, [1, 64, .5], None, "running", crouched=True)
        self.assertEqual(retreat["shaping"], 0.0)
        self.assertAlmostEqual(retreat["crouch"], -STAGED_LIKE_CROUCH_PENALTY)
        landing = state.step(3, [4.5, 64, .5], (4, 63, 0), "running")
        self.assertEqual(landing["landing"], 1.0)
        self.assertEqual(landing["shaping"], 0.0)
        self.assertEqual(state.next_target, 1)
        second = state.step(4, [8.5, 66, .5], (8, 65, 0), "running")
        self.assertEqual(second["landing"], 1.0)
        finish = state.step(5, [12, 64, .5], None, "success")
        self.assertEqual(finish["finish"], 1.0)
        self.assertEqual(finish["shaping"], 0.0)
        for status in ("fell", "truncated"):
            terminal = RewardState(system(ORDERED_LANDING_V2)).step(1, [0, 64, .5], None, status)
            self.assertEqual(terminal["fell"], 0.0)
            self.assertEqual(terminal["deadline"], 0.0)
