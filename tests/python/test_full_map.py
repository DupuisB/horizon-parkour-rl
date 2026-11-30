import json
import os
from pathlib import Path
import unittest

import numpy as np

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.experimental_rewards import SPARSE
from horizon_parkour.full_map import AUTONOMOUS_TASK, GUIDED_TASK, MAX_BLOCKS, FullMapBatch

FLAT = Path("fixtures/courses/flat-platform.json").read_text()
DIAGONAL = Path("fixtures/courses/diagonal-jump.json").read_text()
SIX_JUMP = Path("fixtures/courses/six-jump.json").read_text()
NEUTRAL = [0, 0, 0, 0, 0, 3]


def expected_landing(position, low, high):
    x, y, z = position
    cx, cy, cz = (np.array(low) + np.array(high)) / 2 - position
    center = [cx, cy, cz]
    return [
        *np.clip(np.array(center) / 16, -1, 1),
        *(np.sign(center) * np.log1p(np.abs(center)) / np.log(2**32)),
        low[0] - x, high[0] - x, low[1] - y, low[2] - z, high[2] - z,
    ]


def block(x, y, z, material="stone"):
    return {"position": dict(zip("xyz", (x, y, z))), "id": f"minecraft:{material}"}


def limit_course():
    course = json.loads(FLAT)
    # Use the upper end of the coordinate range to expose float32 rounding.
    origin = 29_999_990
    for entry in course["blocks"]:
        entry["position"]["x"] += origin
    course["spawn"]["position"][0] += origin
    for corner in course["goal"].values():
        corner["x"] += origin
    course["blocks"].extend(block(x, 56, z) for x in range(128) for z in range(64))
    del course["blocks"][MAX_BLOCKS:]
    return course


class FullMapObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, course, task=AUTONOMOUS_TASK, slots=1, reward_version=SPARSE, **kwargs):
        batch = FullMapBatch(course, slots, task=task, reward_version=reward_version,
                             resources=self.resources, **kwargs)
        self.addCleanup(batch.close)
        return batch

    def check_geometry(self, obs, course):
        actual = obs["blocks"][0]
        valid = obs["valid_blocks"][0].astype(bool)
        materials = {"minecraft:stone": 1, "minecraft:cobblestone": 2}
        expected = sorted((*[b["position"][axis] for axis in "xyz"], materials[b["id"]])
                          for b in course["blocks"])
        np.testing.assert_array_equal(actual[valid], expected)
        np.testing.assert_array_equal(valid, np.arange(MAX_BLOCKS) < len(expected))
        np.testing.assert_array_equal(actual[~valid], 0)
        self.assertEqual(actual.dtype, np.int32)

    def test_exact_state_and_geometry_reset_tick_and_masking(self):
        course = json.loads(DIAGONAL)
        course["blocks"].extend([block(-5, 61, 4), block(2, 67, -4),
                                 block(2, 68, -4), block(3, 67, -4), block(33, 64, -21)])
        definition = json.dumps(course)
        batch = self.batch(definition, slots=2, max_ticks=3)
        obs, info = batch.reset(seed=123)
        self.assertTrue(batch.observation_space.contains(obs))
        self.check_geometry(obs, course)
        sin45 = np.sqrt(0.5)
        np.testing.assert_allclose(obs["player"][0],
                                   [0, 0, 0, 0, 0, -sin45, sin45, 0, 0, 0, 0, 0, 0, 0, 1, 0.5, 0, 0.5])
        np.testing.assert_array_equal(obs["player_cell"], [[-2, 64, 0], [-2, 64, 0]])
        np.testing.assert_array_equal(obs["local"][0, 6, 0, 8], 1)
        np.testing.assert_allclose(obs["finish"][0], expected_landing([-1.5, 64, .5],
                                                                     [1, 64, 3], [2, 64, 5]))
        self.assertEqual(obs["route_hint"].shape, (2, 13))
        np.testing.assert_array_equal(obs["route_hint"], 0)
        pristine = {key: value.copy() for key, value in obs.items()}
        obs["blocks"][0, 0] = 0  # The cached layout must survive caller mutation.
        actions = [[1, 2, 1, 1, 1, 6], NEUTRAL]
        for tick in range(1, 4):
            obs, reward, term, trunc, info = batch.step(actions, active=[True, False])
            self.assertEqual(info["tick"].tolist(), [tick, 0])
            self.assertEqual(term.tolist(), [False, False])
            self.assertEqual(trunc.tolist(), [tick == 3, False])
            self.assertEqual(reward.tolist(), [-0.2 if tick == 3 else 0.0, 0.0])
            self.assertTrue(batch.observation_space.contains(obs))
            for key, value in obs.items():
                np.testing.assert_array_equal(value[1], pristine[key][1])
            self.assertEqual(obs["player"][0, 9], info["supported"][0])
            self.assertEqual(obs["player"][0, 10], float(tick == 3))
            np.testing.assert_array_equal(obs["player"][0, 11:14], [1, 1, 1])
            self.assertAlmostEqual(obs["player"][0, 14], 1 - tick / 3, places=6)
            position = info["position"][0]
            base = np.floor(position).astype(int)
            reconstructed = obs["player_cell"][0] + obs["player"][0, 15:18]
            np.testing.assert_allclose(reconstructed, position, atol=1e-7)
            np.testing.assert_allclose(obs["finish"][0], expected_landing(position, [1, 64, 3], [2, 64, 5]))
            grid = np.zeros((7, 9, 9), np.uint8)
            for entry in course["blocks"]:
                dx, dy, dz = np.array([entry["position"][axis] for axis in "xyz"]) - base
                if -4 <= dx <= 4 and -3 <= dy <= 3 and -4 <= dz <= 4:
                    grid[dy + 3, dz + 4, dx + 4] = 1
            np.testing.assert_array_equal(obs["local"][0], grid)
            np.testing.assert_array_equal(obs["blocks"], pristine["blocks"])
            np.testing.assert_array_equal(obs["valid_blocks"], pristine["valid_blocks"])
        reset, _ = batch.reset(mask=[True, False])
        for key in pristine:
            np.testing.assert_array_equal(reset[key], pristine[key])

    def test_hold_forward_matches_native_forward_in_physics_and_replays(self):
        held = self.batch(FLAT, force_forward=True, record=True, max_ticks=2)
        standard = self.batch(FLAT, max_ticks=2)
        held.reset(seed=9)
        standard.reset(seed=9)
        policy_action = np.array([[0, 1, 1, 1, 0, 4]])
        native_action = np.array([[1, 1, 1, 1, 0, 4]])
        self.assertTrue(held.action_space.contains(policy_action))
        self.assertFalse(held.action_space.contains(native_action))

        for _ in range(2):
            _, reward, _, _, info = held.step(policy_action)
            _, expected_reward, _, _, expected = standard.step(native_action)
            np.testing.assert_array_equal(info["position"], expected["position"])
            np.testing.assert_array_equal(info["velocity"], expected["velocity"])
            np.testing.assert_array_equal(reward, expected_reward)
            self.assertEqual(policy_action[0, 0], 0)

        _, frames = info["finished"][0]
        for frame in frames[1:]:
            self.assertEqual(frame["action"], [1, 1, 1, 1])
            self.assertEqual(frame["heading"], 4)

    def test_limit_order_and_integer_reconstruction(self):
        course = limit_course()
        forward = self.batch(json.dumps(course)).reset()[0]
        self.check_geometry(forward, course)
        self.assertEqual(forward["valid_blocks"].sum(), MAX_BLOCKS)
        self.assertEqual(forward["player_cell"][0, 0], 29_999_990)
        course["blocks"].reverse()
        reverse = self.batch(json.dumps(course)).reset()[0]
        for key in forward:
            np.testing.assert_array_equal(forward[key], reverse[key])
        course["blocks"].append(block(0, 55, 0))
        with self.assertRaisesRegex(ValueError, "8192 blocks"):
            self.batch(json.dumps(course))

    def test_distant_finish_preserves_adjacent_rectangle_edges(self):
        course = json.loads(FLAT)
        course["blocks"] = [block(-29_999_999, 63, 0), block(29_999_999, 67, 3)]
        course["spawn"]["position"] = [-29_999_998.5, 64, 0.5]
        course["goal"] = {key: course["blocks"][1]["position"] for key in ("min", "max")}
        obs, _ = self.batch(json.dumps(course)).reset()
        finish = obs["finish"][0]
        self.assertEqual(finish.dtype, np.float64)
        np.testing.assert_array_equal(finish[:3], [1, 4 / 16, 3 / 16])
        np.testing.assert_array_equal(finish[6:], [59_999_997.5, 59_999_998.5, 4, 2.5, 3.5])
        np.testing.assert_allclose(finish[3:6], np.log1p([59_999_998, 4, 3]) / np.log(2**32))
        course["spawn"]["position"][0] += 1
        closer = self.batch(json.dumps(course)).reset()[0]["finish"][0]
        self.assertEqual(closer[0], finish[0])
        self.assertLess(closer[3], finish[3])

    def test_guidance_follows_native_landing_and_autonomous_ignores_route(self):
        course = json.loads(SIX_JUMP)
        course["route"] = {"version": 1, "targets": [b["position"] for b in course["blocks"][2:-1]]}
        marked = json.dumps(course)
        guided = self.batch(marked, GUIDED_TASK)
        auto = self.batch(marked)
        bare = self.batch(SIX_JUMP)
        self.assertEqual(guided.observation_space, auto.observation_space)
        g, a, b = (batch.reset(seed=5)[0] for batch in (guided, auto, bare))
        initial_hint = [1, 0, *expected_landing([.5, 64, .5], [0, 64, 4], [1, 64, 5])]
        np.testing.assert_allclose(g["route_hint"][0], initial_hint)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        with self.assertRaisesRegex(ValueError, "requires?.*authored"):
            self.batch(SIX_JUMP, GUIDED_TASK)
        for tick in range(1, 20):
            forward = int(3 <= tick <= 8)
            action = [[forward, 0, int(tick == 8), forward, 0, 3]]
            g, gr, gt, gx, gi = guided.step(action)
            a, ar, at, ax, ai = auto.step(action)
            b, br, bt, bx, bi = bare.step(action)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
                if key != "route_hint":
                    np.testing.assert_array_equal(g[key], a[key])
            for left, right in ((gr, ar), (gr, br), (gt, at), (gt, bt), (gx, ax), (gx, bx)):
                np.testing.assert_array_equal(left, right)
            self.assertEqual(gi.keys(), ai.keys())
            self.assertEqual(ai.keys(), bi.keys())
            self.assertEqual(ai["landed_on"], bi["landed_on"])
            np.testing.assert_array_equal(a["route_hint"], 0)
            z = 8 if tick == 19 else 4
            expected = [1, int(tick == 19) / 6,
                        *expected_landing(gi["position"][0], [0, 64, z], [1, 64, z + 1])]
            np.testing.assert_allclose(g["route_hint"][0], expected)
        self.assertEqual(gi["landed_on"][0], (0, 63, 4))
        np.testing.assert_allclose(guided.reset()[0]["route_hint"][0], initial_hint)

    def test_guided_final_target_and_terminal_hints(self):
        course = json.loads(SIX_JUMP)
        course["route"] = {"version": 1, "targets": [course["blocks"][2]["position"]]}
        guided = self.batch(json.dumps(course), GUIDED_TASK, max_ticks=19)
        guided.reset()
        for tick in range(1, 20):
            forward = int(3 <= tick <= 8)
            obs, _, term, trunc, info = guided.step([[forward, 0, int(tick == 8), forward, 0, 3]])
        self.assertFalse(term.item())
        self.assertTrue(trunc.item())
        self.assertEqual(info["landed_on"][0], (0, 63, 4))
        np.testing.assert_allclose(obs["route_hint"][0, :2], [1, .5])
        np.testing.assert_array_equal(obs["route_hint"][0, 2:], obs["finish"][0])

        course = json.loads(FLAT)
        course["route"] = {"version": 1, "targets": [{"x": 0, "y": 63, "z": 1}]}
        course["spawn"]["position"] = [1.5, 65.0, 2.5]
        for task in (GUIDED_TASK, AUTONOMOUS_TASK):
            batch = self.batch(json.dumps(course), task, max_ticks=12)
            batch.reset()
            for _ in range(12):
                obs, reward, term, _, info = batch.step([NEUTRAL])
                if term.item():
                    break
            self.assertEqual(info["status"][0], "success")
            self.assertEqual(reward.item(), 10.0)
            np.testing.assert_array_equal(obs["route_hint"][0, :2], [0, .5 if task == GUIDED_TASK else 0])
            np.testing.assert_array_equal(obs["route_hint"][0, 2:], 0)

        course["spawn"]["position"] = [1.5, 65.0, -0.5]
        guided = self.batch(json.dumps(course), GUIDED_TASK, max_ticks=12, fall_below_y=64)
        guided.reset()
        for _ in range(12):
            obs, reward, term, _, info = guided.step([NEUTRAL])
            if term.item():
                break
        self.assertEqual(info["status"][0], "fell")
        self.assertEqual(reward.item(), -0.2)
        expected = expected_landing(info["position"][0], [0, 64, 1], [1, 64, 2])
        np.testing.assert_allclose(obs["route_hint"][0], [1, 0, *expected])

    def test_native_finish_and_replay_compatible_trace(self):
        course = json.loads(FLAT)
        # Both runs begin in the same rectangle. Only an airborne landing succeeds.
        for y, expected in ((64.0, "truncated"), (65.0, "success")):
            course["spawn"]["position"] = [1.5, y, 2.5]
            definition = json.dumps(course)
            batch = self.batch(definition, record=True, max_ticks=12)
            native = ParkourBatch([definition], resources=self.resources, max_ticks=12)
            self.addCleanup(native.close)
            batch.reset()
            native.reset()
            for _ in range(12):
                obs, reward, term, trunc, info = batch.step([NEUTRAL])
                _, _, native_term, native_trunc, native_info = native.step([NEUTRAL])
                for left, right in ((term, native_term), (trunc, native_trunc)):
                    np.testing.assert_array_equal(left, right)
                self.assertEqual(info["status"][0], native_info["status"][0])
                if term[0] or trunc[0]:
                    break
            summary, frames = info["finished"][0]
            self.assertEqual(summary["status"], expected)
            self.assertEqual(summary["reward"], 10.0 if expected == "success" else -0.2)
            self.assertEqual(frames[0]["action"], None)
            self.assertEqual(frames[-1]["action"], NEUTRAL[:4])
            self.assertEqual(frames[-1]["crouch"], False)
            self.assertEqual(frames[-1]["heading"], 3)
            self.assertEqual(obs["finish"][0, 8], 0)
            np.testing.assert_array_equal(obs["route_hint"], 0)
