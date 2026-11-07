import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from horizon_parkour import Resources
from horizon_parkour.custom_course import ControlRewards, GoalAttempt, GoalBatch, GoalRewards, schemas
from horizon_parkour.six_jump import rank

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from overnight import custom_config, parser_for_commands
from overnight_report import write_json
from overnight_train import restore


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


class CustomControlTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.definition = (ROOT / "fixtures/courses/flat-platform.json").read_bytes()

    def config(self, *args):
        return custom_config(parser_for_commands().parse_args(["start", *args]),
                             self.definition, self.resources, "flat-platform")

    def test_launch_defaults_and_explicit_legacy_profiles(self):
        default = self.config()
        self.assertEqual(schemas(default), (5, 4))
        self.assertEqual(default["reward_version"], "m1_goal_distance_v4")
        self.assertEqual(default["reward"], {
            "finish": 10.0, "progress": 0.1, "fell": -0.2, "timeout": -0.2, "tick": -0.0001,
            "away": 0.0, "sprint_transition": -0.002, "crouch_transition": -0.002, "jump": 0.0,
        })
        original, ablation = (self.config("--custom-profile", profile) for profile in ("legacy", "reward-only"))
        self.assertEqual(schemas(original), (4, 3))
        self.assertEqual(original["reward_version"], "m1_goal_distance_v3")
        self.assertEqual(original["reward"]["away"], -0.01)
        self.assertEqual(ablation, {**original, "reward": {**original["reward"], "away": 0.0}})
        self.assertEqual(schemas({"reward_version": "m1_goal_distance_v1"}), (3, 3))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            schemas({**default, "action_version": 4})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            schemas({**default, "observation_version": 3})
        with self.assertRaisesRegex(ValueError, "requires --custom-profile legacy"):
            self.config("--away-reward", "-0.01")

    def test_per_tick_penalties_and_episode_diagnostics_use_requested_states(self):
        batch = GoalBatch(self.definition.decode(), 1, resources=self.resources, max_ticks=8, record=True)
        self.addCleanup(batch.close)
        obs, _ = batch.reset(seed=42)
        self.assertEqual(obs.shape[1:], batch.single_observation_space.shape)
        transitions = []
        for movement, jump, disabled, crouch in (
            (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (2, 1, 0, 0),
            (0, 1, 1, 1), (0, 1, 1, 1), (0, 0, 0, 0), (0, 0, 0, 0),
        ):
            obs, reward, _, _, info = batch.step([[movement, 0, jump, disabled, crouch, 3]])
            parts = info["reward_components"][0]
            self.assertEqual(parts["away"], 0.0)
            self.assertEqual(parts["jump"], 0.0)
            self.assertEqual(parts["tick"], -0.0001)
            self.assertAlmostEqual(reward[0], sum(parts.values()))
            transitions.append((parts["sprint_transition"], parts["crouch_transition"]))
            if len(transitions) == 2:
                self.assertTrue(obs[0, 4])
            elif len(transitions) == 3:
                self.assertFalse(obs[0, 4])  # Horizon canceled sprint with the request still on.
        self.assertEqual(transitions, [(0, 0)] * 4 + [(-0.002, -0.002), (0, 0), (-0.002, -0.002), (0, 0)])
        row, frames = info["finished"][0]
        self.assertEqual((row["status"], row["ticks"], row["goal_landings"]), ("truncated", 8, 0))
        self.assertEqual(row["reward_components"]["timeout"], -0.2)
        self.assertAlmostEqual(row["reward"], sum(row["reward_components"].values()))
        self.assertEqual(row["controls"], {
            "jump_presses": 1, "native_jumps": 1, "jump_held_ticks": 3,
            "sprint_on_ticks": 6, "sprint_off_ticks": 2, "sprint_active_ticks": 1,
            "sprint_transitions": 2, "crouch_held_ticks": 2, "crouch_transitions": 2,
        })
        self.assertIsNone(frames[0]["crouch"])
        self.assertTrue(frames[5]["crouch"])
        self.assertEqual(frames[5]["action"], [0, 0, 1, 1])
        batch.reset()
        *_, info = batch.step([batch.neutral_action])
        self.assertEqual(info["reward_components"][0]["sprint_transition"], 0)
        self.assertEqual(info["reward_components"][0]["crouch_transition"], 0)

    def test_default_away_cost_stays_zero_when_retreating_grounded_or_airborne(self):
        attempt = GoalAttempt(ControlRewards(), (0, 64, 0), ((10, 64, 0), (11, 64, 1)), sprint_on=True)
        self.assertEqual(attempt.step(1, (-1, 64, 0), True, "running", sprint=True)["away"], 0)
        self.assertEqual(attempt.step(2, (-2, 66, 0), False, "running", sprint=True)["away"], 0)

    def test_checkpoint_schema_gate_runs_before_deserialization(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            write_json(run / "provenance.json", {
                "action_version": 4, "observation_version": 3, "reward_version": "m1_goal_distance_v3",
            })
            config = {"resume": {"run": str(run), "checkpoint": "archived.zip"}}
            with patch("overnight_train.TimedPPO.load") as load:
                with self.assertRaisesRegex(ValueError, "resume provenance mismatch: action_version"):
                    restore(config, None, {"action_version": 5})
                load.assert_not_called()
