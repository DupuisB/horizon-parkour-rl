import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from stable_baselines3 import PPO
import torch

from horizon_parkour import CONTROL_STATE_START, ParkourBatch, Resources
from horizon_parkour.custom_course import GoalBatch
from horizon_parkour.m9b import ExperimentalGoalBatch, ExperimentalRewards, Factors
from horizon_parkour.ppo import ParkourVecEnv


ROOT = Path(__file__).resolve().parents[2]
FLAT = (ROOT / "fixtures/courses/flat-platform.json").read_text()
CEILING = (ROOT / "fixtures/courses/ceiling-two-jump.json").read_text()
FROZEN = (ROOT / "docs/evidence/m8c3/custom-course.json").read_text()
# Each five-digit row is an archived action-v4 request including relative turn.
ARCHIVED_ACTIONS = [
    list(map(int, row)) for row in (
        "11112 11112 11115 11110 11110 10015 10015 10015 10015 10015 10010 "
        "10115 10115 10112 10115 11112 11112 10005 10000 10015 11010 11015 "
        "11015 11100 11100 11105 11105 11115 11115 10005 10005 20005 21000 "
        "20005 20000 22103 22103 22106"
    ).split()
]


def course(name, cells, goal):
    def pos(cell):
        return dict(zip("xyz", cell))

    return json.dumps({
        "format_version": 1, "id": name,
        "blocks": [{"position": pos(cell), "id": "minecraft:stone"} for cell in sorted(set(cells))],
        "spawn": {"position": [0.5, 64, 0.5], "yaw": 0, "pitch": 0},
        "goal": {"min": pos(goal), "max": pos(goal)},
    })


def action(move=0, jump=False, *, off=False, crouch=False, turn=3):
    return [move, 0, int(jump), int(off), int(crouch), turn]


START = [(x, 63, z) for x in range(-1, 2) for z in range(-2, 1)]
RAISED = course("m9b-raised", START + [(0, 64, 2), (0, 64, 5)], (0, 64, 5))
RAISED_ACTIONS = [action(int(t <= 18), 6 <= t <= 9 or 12 <= t <= 15) for t in range(1, 27)]


class M9bTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, definition, slots=1, *, kind=ExperimentalGoalBatch, max_ticks=90,
              fall_below_y=60, **kwargs):
        batch = kind(definition, slots, resources=self.resources, max_ticks=max_ticks,
                     fall_below_y=fall_below_y, **kwargs)
        self.addCleanup(batch.close)
        return batch

    def play(self, batch, actions):
        batch.reset(seed=42)
        outputs = []
        for row in actions:
            result = batch.step([row])
            outputs.append(result)
            if result[2][0] or result[3][0]:
                break
        return outputs

    def test_flat_jump_timing_for_all_three_gates(self):
        # Tick 3 takes off, 14 lands. Each schedule requests a second jump differently.
        cases = (
            (range(3, 21), (15, None, None)),               # Same hold through landing.
            ([3, *range(8, 21)], (15, None, None)),         # Airborne edge expires.
            ([3, *range(12, 21)], (15, None, 15)),          # Airborne edge just in time.
            ([3, *range(14, 21)], (15, None, 15)),          # Edge on collision tick.
            ([3, 12, 13], (None, None, None)),              # Released before landing.
            ([3, 15], (15, 15, 15)),                        # Fresh press once grounded.
            ([3, 14, 16], (16, 16, 16)),                    # Release and re-arm.
        )
        for held, expected in cases:
            for gate, second in zip(("level", "edge", "buffered"), expected):
                with self.subTest(held=list(held), gate=gate):
                    batch = self.batch(FLAT, factors=Factors(jump_gate=gate))
                    outputs = self.play(batch, [action(jump=t in held) for t in range(1, 21)])
                    self.assertEqual(outputs[13][-1]["landed_on"][0], (0, 63, 0))
                    self.assertEqual([t for t, item in enumerate(outputs, 1) if item[-1]["jumped"][0]],
                                     [3] if second is None else [3, second])
                    batch.close()

    def test_masked_buffer_and_actual_control_state(self):
        batch = self.batch(FLAT, 2)
        reset, info = batch.reset()
        self.assertEqual(reset.shape, (2, 439))
        self.assertTrue(info["sprint_requested"].all())
        self.assertFalse(reset[:, 4].any())
        yes_no = np.array([True, False])
        obs, *_, info = batch.step([action(jump=True, crouch=True)] * 2, active=yes_no)
        self.assertEqual(info["jump_buffer_ticks"].tolist(), [3, 0])
        self.assertTrue(info["crouch_requested"][0])
        self.assertTrue(info["crouching"][0])
        obs, info = batch.reset(mask=~yes_no)
        self.assertEqual(info["jump_buffer_ticks"].tolist(), [3, 0])
        obs, *_, info = batch.step([action(jump=True, crouch=True)] * 2, active=yes_no)
        self.assertTrue(info["crouching"][0])
        self.assertTrue(info["jump_ready"][0])
        self.assertTrue(info["supported"][0])
        _, info = batch.reset(mask=yes_no)
        self.assertEqual(info["jump_buffer_ticks"].tolist(), [0, 0])

    def test_native_delay_alias_under_ceiling(self):
        for version in (4, 6):
            options = {"controls": (0, False, False, True)} if version == 6 else {}
            batch = ParkourBatch([CEILING] * 2, resources=self.resources, action_version=version,
                                 track_movement=True, **options)
            self.addCleanup(batch.close)
            batch.reset(seed=42)
            def row(held):
                return action(jump=held, off=True) if version == 6 else [0, 0, int(held), 0, 3]
            for t in range(1, 6):
                obs, *_, info = batch.step([row(t >= 3), row(False)])
            np.testing.assert_array_equal(obs[0, :421], obs[1, :421])
            if version == 6:
                self.assertEqual(info["jump_ready"].tolist(), [False, True])
                self.assertGreater(obs[0, CONTROL_STATE_START + 1], 0)
            _, *_, info = batch.step([row(True)] * 2)
            self.assertEqual(info["jumped"].tolist(), [False, True])

    def test_pending_and_expired_holds_distinguish_identical_physics(self):
        batch = self.batch(FLAT, 2)
        batch.reset()
        for t in range(1, 15):
            obs, *_, info = batch.step([action(jump=t == 3 or t >= start) for start in (8, 14)])
        np.testing.assert_array_equal(obs[0, :CONTROL_STATE_START], obs[1, :CONTROL_STATE_START])
        self.assertEqual(info["jump_buffer_ticks"].tolist(), [0, 3])
        _, *_, info = batch.step([action(jump=True)] * 2)
        self.assertEqual(info["jumped"].tolist(), [False, True])

    def test_sprint_factors_and_crouch_remap(self):
        for factors, expected in (
            (Factors(), [True, False]),
            (Factors(sprint_at_reset=False, force_sprint_off=False), [True, True]),
        ):
            batch = self.batch(FLAT, factors=factors)
            _, info = batch.reset()
            self.assertEqual(bool(info["sprint_requested"][0]), factors.sprint_at_reset)
            actual = [bool(batch.step([action(1, off=off)])[0][0, 4]) for off in (False, True)]
            self.assertEqual(actual, expected)
        batch = self.batch(FLAT, factors=Factors(crouch_available=False, observation_history=False),
                           max_ticks=2, record=True)
        actions = np.array([action(crouch=True)])
        batch.reset()
        for _ in range(2):
            obs, *_, info = batch.step(actions)
            self.assertFalse(info["crouch_requested"][0])
            self.assertFalse(obs[0, -2:].any())
        self.assertEqual(actions[0, 4], 1)
        self.assertFalse(info["finished"][0][1][-1]["crouch"])

    def test_reward_history_and_far_goal_aliases(self):
        wall = course("m9b-wall", [(0, 63, z) for z in range(5)] + [(0, y, -1) for y in (64, 65)],
                      (0, 63, 4))
        old = self.batch(wall, 2, kind=GoalBatch)
        new = self.batch(wall, 2, rewards=ExperimentalRewards(progress=0.1, tick=-0.0001))
        for batch in (old, new):
            batch.reset()
            for t in range(1, 53):
                moves = [2, 1 if t <= 14 else 2] if t <= 50 else [1, 1]
                obs, rewards, *_, info = batch.step([action(move, off=True) for move in moves])
                if t == 50:
                    np.testing.assert_array_equal(info["position"][0], info["position"][1])
                    if batch is old:
                        np.testing.assert_array_equal(obs[0], obs[1])
                    else:
                        np.testing.assert_array_equal(obs[0, :-1], obs[1, :-1])
                        self.assertLess(obs[0, -1], obs[1, -1])
            np.testing.assert_allclose(rewards, [0.001314515048859799, -0.0001], atol=1e-12)
        definitions = [course("m9b-far", START + [goal], goal) for goal in ((20, 63, 20), (40, 63, 20))]
        old_rows = [self.batch(d, kind=GoalBatch).reset()[0] for d in definitions]
        new_rows = [self.batch(d).reset()[0] for d in definitions]
        np.testing.assert_array_equal(*old_rows)
        self.assertLess(new_rows[0][0, CONTROL_STATE_START + 7], new_rows[1][0, CONTROL_STATE_START + 7])

    def test_walk_into_goal_and_early_failure(self):
        for kind, expected in ((GoalBatch, 0.99), (ExperimentalGoalBatch, 0)):
            batch = self.batch(FLAT, kind=kind, max_ticks=26)
            results = self.play(batch, [action(1 if t <= 10 else 0) for t in range(1, 27)])
            episode = results[-1][-1]["finished"][0][0]
            self.assertEqual((episode["status"], episode["route_progress"], episode["goal_landings"]),
                             ("truncated", expected, 0))
            if kind is GoalBatch:
                self.assertAlmostEqual(episode["reward_components"]["progress"], 0.099)
            else:
                self.assertEqual(episode["highest_grounded_goal_proximity"], 1)
                self.assertEqual(episode["reward_components"]["progress"], 0)

            batch = self.batch(FLAT, kind=kind, max_ticks=600)

            def failure_return(actions):
                return self.play(batch, actions)[-1][-1]["finished"][0][0]["reward"]
            retreat = failure_return([action(2)] * 600)
            idle = failure_return([action()] * 600)
            if kind is GoalBatch:
                self.assertAlmostEqual(retreat, -0.2017)
                self.assertAlmostEqual(idle, -0.26)
            else:
                self.assertEqual((retreat, idle), (-0.2, -0.2))

    def test_frozen_archive_controls(self):
        legacy = self.batch(FROZEN, kind=GoalBatch, action_version=4, record=True,
                            max_ticks=600, fall_below_y=106)
        reference = self.play(legacy, ARCHIVED_ACTIONS)
        episode, frames = reference[-1][-1]["finished"][0]
        self.assertEqual((episode["status"], episode["ticks"]), ("success", 38))
        self.assertEqual([frame["tick"] for frame in frames if frame["jumped"]], [3, 15, 27])
        if archived_path := os.getenv("M9B_ARCHIVED_TRACE"):
            archived_bytes = Path(archived_path).read_bytes()
            self.assertEqual(hashlib.sha256(archived_bytes).hexdigest(),
                             "fc5b6255844dc96c30d8e4679ed0b468e2d90f0650f9bb1263dba0f7510aec66")
            for actual, archived in zip(frames, json.loads(archived_bytes)["frames"], strict=True):
                for key in ("position", "velocity", "jumped", "yaw", "status", "action", "heading"):
                    self.assertEqual(actual[key], archived[key], key)
        matched = [[*row[:3], int(not outcome[0][0, 4]), 0, row[-1]]
                   for row, outcome in zip(ARCHIVED_ACTIONS, reference, strict=True)]
        edge = self.batch(FROZEN, kind=GoalBatch, max_ticks=200, fall_below_y=106)
        lost = self.play(edge, matched + [action()] * 162)
        self.assertFalse(lost[2][-1]["jumped"][0])
        self.assertNotEqual(lost[-1][-1]["status"][0], "success")
        pulsed = [[*row[:2], int(t in (3, 15, 27)), *row[3:]] for t, row in enumerate(matched, 1)]
        for candidate, rows in ((edge, pulsed), (self.batch(FROZEN, max_ticks=600, fall_below_y=106), matched)):
            results = self.play(candidate, rows)
            self.assertEqual(results[-1][-1]["status"][0], "success")
            for old, new in zip(reference, results, strict=True):
                for key in ("position", "velocity", "jumped", "yaw", "landed_on"):
                    np.testing.assert_array_equal(old[-1][key], new[-1][key])
                self.assertEqual(old[0][0, 4], new[0][0, 4])

    def test_raised_winding_and_restricted_witnesses(self):
        middle = [(x, 63, z) for x in range(-1, 2) for z in range(2, 6)]
        finish = [(x, 63, z) for x in range(3, 7) for z in range(2, 6)]
        winding = course("m9b-winding", START + middle + finish, (4, 63, 4))
        winding_actions = [action(int(t <= 8 or 22 <= t <= 32), t in (6, 24),
                                  turn=0 if 16 <= t <= 21 else 3) for t in range(1, 36)]
        restricted = course("m9b-restricted",
                            [(0, 63, z) for z in (-2, -1, 0, 2, 3, 4)] + [(0, 66, -1), (0, 66, 0)],
                            (0, 63, 2))
        restricted_actions = [action(int(t <= 6), t == 6) for t in range(1, 9)]
        for definition, actions, jumps, landings in (
            (RAISED, RAISED_ACTIONS, [6, 15], [(14, (0, 64, 2)), (26, (0, 64, 5))]),
            (winding, winding_actions, [6, 24], [(17, (0, 63, 3)), (35, (4, 63, 4))]),
            (restricted, restricted_actions, [6], [(8, (0, 63, 2))]),
        ):
            with self.subTest(course=json.loads(definition)["id"]):
                batch = self.batch(definition, record=True, max_ticks=len(actions))
                results = self.play(batch, actions)
                episode, frames = results[-1][-1]["finished"][0]
                self.assertTrue(episode["native_complete"])
                self.assertEqual(episode["qualifying_intermediate_landings"], len(landings) - 1)
                self.assertEqual([f["tick"] for f in frames if f["jumped"]], jumps)
                self.assertEqual([(f["tick"], f["landed_on"]) for f in frames if f["landed_on"]], landings)
                if definition == restricted:
                    self.assertAlmostEqual(frames[6]["position"][1], 64.2, places=5)
                if definition == RAISED:
                    self.assertEqual(results[13][-1]["jump_buffer_ticks"][0], 1)
                    self.assertTrue(results[-1][2][0])
                    self.assertFalse(results[-1][3][0])

    def test_fixed_critic_collector_uses_terminal_objective(self):
        for kind, options, finite, finish_actions, tick_cost in (
            (ExperimentalGoalBatch, {}, True, RAISED_ACTIONS, 0),
            (ExperimentalGoalBatch, {"factors": Factors(finite_horizon=False)}, False, RAISED_ACTIONS, 0),
            (GoalBatch, {}, False, [action(int(t <= 18), t in (6, 15)) for t in range(1, 27)], -0.0001),
        ):
            for case, cap, actions, status, terminal_reward in (
                ("success", 90, finish_actions, "success", 10),
                ("fall", 90, [action(2)] * 40, "fell", -0.2),
                ("timeout", 2, [action()] * 2, "truncated", -0.2),
                ("success on cap", 26, finish_actions, "success", 10),
            ):
                with self.subTest(kind=kind.__name__, finite=finite, case=case):
                    terminal_reward += tick_cost
                    batch = self.batch(RAISED, kind=kind, max_ticks=cap, **options)
                    direct = self.play(batch, actions)
                    self.assertEqual(direct[-1][-1]["status"][0], status)
                    env = ParkourVecEnv(batch)
                    steps = len(direct)
                    model = PPO("MlpPolicy", env, n_steps=steps, batch_size=steps, gamma=0.995,
                                policy_kwargs={"net_arch": [8]}, seed=42, device="cpu")
                    _, callback = model._setup_learn(steps)
                    rows = iter(actions)
                    captured = []
                    real_step = env.step_wait

                    def capture():
                        result = real_step()
                        if result[2][0]:
                            obs, rewards, _, (info,) = result
                            captured.append((obs, float(rewards[0]), info))
                        return result

                    def forward(obs):
                        return torch.tensor([next(rows)]), torch.zeros(1), torch.zeros(1)

                    def value(obs):
                        return torch.where(obs[:, 15] == 1, 7.0, 2.0)

                    with (patch.object(env, "step_wait", side_effect=capture),
                          patch.object(model.policy, "forward", side_effect=forward),
                          patch.object(model.policy, "predict_values", side_effect=value)):
                        model.collect_rollouts(env, callback, model.rollout_buffer, steps)
                    reset, reward, info = captured[0]
                    bootstrap = not finite and status == "truncated"
                    self.assertEqual(info["TimeLimit.truncated"], bootstrap)
                    self.assertEqual(info["status"], status)
                    self.assertAlmostEqual(reward, terminal_reward, places=5)
                    self.assertEqual(reset[0, 15], 1)
                    np.testing.assert_array_equal(info["terminal_observation"], direct[-1][0][0])
                    target = terminal_reward + (0.995 * 2 if bootstrap else 0)
                    self.assertAlmostEqual(model.rollout_buffer.returns[-1, 0], target, places=5)
