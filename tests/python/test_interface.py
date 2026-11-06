import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from horizon_parkour import ParkourBatch, ParkourEnv, PhysicsError, Resources, _native

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"max_ticks": 40, "fall_below_y": 60.0}


def expected_observation(raw, course, max_ticks=40):
    position = np.array(raw["position"])
    base = np.floor(position).astype(int)
    yaw = math.radians(float(np.float32(raw["yaw"])))
    goal_min = course["goal"]["min"]
    goal_max = course["goal"]["max"]
    goal = [(goal_min[a] + goal_max[a] + 1) / 2 for a in "xyz"]
    goal[1] = goal_max["y"] + 1
    extents = [(goal_max[axis] - goal_min[axis] + 1) / 8 for axis in ("x", "z")]
    geometry = np.zeros((5, 9, 9), dtype=np.float32)
    for block in course["blocks"]:
        dx, dy, dz = np.array([block["position"][axis] for axis in "xyz"]) - base
        if -4 <= dx <= 4 and -3 <= dy <= 1 and -4 <= dz <= 4:
            geometry[dy + 3, dz + 4, dx + 4] = 1
    remaining = np.float32(1) - np.float32(raw["tick"]) / np.float32(max_ticks)
    return np.array([
        *np.clip(raw["velocity"], -1, 1), raw["grounded"], raw["sprinting"],
        math.sin(yaw), math.cos(yaw), *np.clip((goal - position) / 16, -1, 1),
        *np.clip(extents, -1, 1), *(position - base), remaining, *geometry.ravel(),
    ], dtype=np.float32)


def actions_at(i):
    return np.array([
        [int(i >= 2), 0, int(i == 8), int(i >= 5)],
        [1 if 3 <= i < 6 else 2 if i == 6 else 0,
         1 if 3 <= i < 6 else 2 if i == 6 else 0,
         int(4 <= i < 7), int(3 <= i < 7)],
        [int(i >= 2), 0, 0, int(i >= 5)],
        [0, 0, 0, 0],
    ], dtype=np.int64)


def status_name(status):
    if isinstance(status, dict):
        return {"Fell": "fell", "InvalidPlayerState": "invalid_player_state"}[status["Failure"]]
    return status.lower()


class InterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=ROOT
        ))
        oracle = Path(metadata["target_directory"]) / "debug/examples/python-oracle"
        cls.traces = json.loads(subprocess.check_output([oracle], cwd=ROOT))
        cls.courses = [json.dumps(trace["course"]) for trace in cls.traces]

    def make_batch(self):
        batch = ParkourBatch(self.courses, resources=self.resources, **CONFIG)
        self.addCleanup(batch.close)
        return batch

    def test_gymnasium_and_single_native_trace(self):
        env = ParkourEnv(self.courses[0], resources=self.resources, **CONFIG)
        self.addCleanup(env.close)
        check_env(env, skip_render_check=True, skip_close_check=True)
        with self.assertRaises(gym.error.ResetNeeded):
            fresh = ParkourEnv(self.courses[0], resources=self.resources)
            self.addCleanup(fresh.close)
            fresh.step([0, 0, 0, 0])
        trace = self.traces[0]
        for seed in (123, None, 123):
            obs, info = env.reset(seed=seed)
            np.testing.assert_array_equal(obs, expected_observation(trace["initial"], trace["course"]))
            self.assertEqual(info, {"status": "running", "tick": 0})
            for i, step in enumerate(trace["steps"]):
                obs, reward, terminated, truncated, info = env.step(actions_at(i)[0])
                np.testing.assert_array_equal(obs, expected_observation(step["observation"], trace["course"]))
                self.assertEqual(reward, step["reward"])
                self.assertEqual((terminated, truncated), (step["status"] == "Success", False))
                self.assertEqual(info, {"status": status_name(step["status"]), "tick": i + 1})
            self.assertEqual(info, {"status": "success", "tick": 20})
            with self.assertRaises(gym.error.ResetNeeded):
                env.step([0, 0, 0, 0])

    def test_m5b1_witnesses_replay_with_policy_actions(self):
        oracle = Path(json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=ROOT
        ))["target_directory"]) / "debug/parkour-reachability"
        cases = [
            (["search", "fixtures/courses/two-platform-gap.json"], 1),
            (["search", "fixtures/courses/diagonal-jump.json"], 2),
            (["generate", "diagonal", "34"], 2),
        ]
        with tempfile.TemporaryDirectory() as work:
            for i, (command, version) in enumerate(cases):
                with self.subTest(command=command):
                    output = Path(work) / f"{i}.json"
                    subprocess.run(
                        [oracle, *command, "128", "20261106", output], cwd=ROOT,
                        check=True, capture_output=True,
                    )
                    witness = json.loads(output.read_text())
                    self.replay_witness(witness, version)

    def replay_witness(self, witness, version):
        course = witness["course"]
        config = witness["search"]["episode"]
        max_ticks = config["max_ticks"]
        spawn_x, _, spawn_z = course["spawn"]["position"]
        left = course["goal"]["min"]["x"] + 0.5
        right = course["goal"]["max"]["x"] + 0.5
        goal_z = (course["goal"]["min"]["z"] + course["goal"]["max"]["z"] + 1) / 2

        def aim(x):
            return math.degrees(math.atan2(spawn_x - x, goal_z - spawn_z))

        near = aim(min(max(spawn_x, left), right))
        headings = [None, 0.0] + [
            np.float32((yaw + 180) % 360 - 180)
            for yaw in (near, near - 10, near + 10, aim((left + right) / 2), course["spawn"]["yaw"])
        ]
        changed_yaw = False
        with ParkourEnv(json.dumps(course), resources=self.resources, action_version=version, **config) as env:
            obs, info = env.reset(seed=witness["search"]["world_seed"])
            self.assertEqual(info, {"status": "running", "tick": 0})
            np.testing.assert_array_equal(obs, expected_observation(witness["initial"], course, max_ticks))
            for frame in witness["frames"]:
                keys, step = frame["action"], frame["result"]
                self.assertFalse(keys["forward"] and keys["backward"])
                self.assertFalse(keys["left"] and keys["right"])
                self.assertFalse(keys["sneak"])
                action = [
                    int(keys["forward"]) + 2 * int(keys["backward"]),
                    int(keys["left"]) + 2 * int(keys["right"]),
                    int(keys["jump"]),
                    int(keys["sprint"]),
                ]
                yaw = None if keys["yaw"] is None else np.float32(keys["yaw"])
                changed_yaw |= yaw is not None and yaw != np.float32(course["spawn"]["yaw"])
                if version == 2:
                    action.append(headings.index(yaw))
                self.assertTrue(env.action_space.contains(action))
                obs, reward, terminated, truncated, info = env.step(action)
                self.assertTrue(np.isfinite(obs).all() and env.observation_space.contains(obs))
                np.testing.assert_array_equal(obs, expected_observation(step["observation"], course, max_ticks))
                self.assertEqual((reward, terminated, truncated), (step["reward"], step["status"] == "Success", False))
                self.assertEqual(info, {"status": status_name(step["status"]), "tick": step["observation"]["tick"]})
            self.assertEqual(info["status"], "success")
            self.assertEqual(changed_yaw, version == 2)

    def test_mixed_batch_matches_native_in_slot_order_with_explicit_resets(self):
        batch = self.make_batch()
        obs, info = batch.reset(seed=123)
        self.assertTrue(batch.observation_space.contains(obs))
        for slot, trace in enumerate(self.traces):
            np.testing.assert_array_equal(obs[slot], expected_observation(trace["initial"], trace["course"]))
        for i in range(40):
            active = np.array([i < len(trace["steps"]) for trace in self.traces])
            obs, rewards, terminated, truncated, info = batch.step(actions_at(i), active=active)
            np.testing.assert_array_equal(info["stepped"], active)
            for slot, trace in enumerate(self.traces):
                step = trace["steps"][min(i, len(trace["steps"]) - 1)]
                status = status_name(step["status"])
                np.testing.assert_array_equal(obs[slot], expected_observation(step["observation"], trace["course"]))
                self.assertEqual(info["tick"][slot], min(i + 1, len(trace["steps"])))
                self.assertEqual(info["status"][slot], status)
                self.assertEqual(rewards[slot], step["reward"] if active[slot] else 0.0)
                self.assertEqual(terminated[slot], status in {"success", "fell", "invalid_player_state"})
                self.assertEqual(truncated[slot], status == "truncated")
        self.assertEqual(info["status"][[0, 2, 3]].tolist(), ["success", "fell", "truncated"])
        with self.assertRaisesRegex(gym.error.ResetNeeded, "slot 0"):
            batch.step(actions_at(0))
        reset_obs, info = batch.reset(mask=[True, False, False, True], seed=123)
        np.testing.assert_array_equal(reset_obs[[1, 2]], obs[[1, 2]])
        np.testing.assert_array_equal(info["tick"][[0, 3]], [0, 0])
        _, _, _, _, info = batch.step(actions_at(0), active=[True, False, False, True])
        np.testing.assert_array_equal(info["tick"][[0, 3]], [1, 1])

    def test_invalid_input_is_atomic_and_output_does_not_alias(self):
        batch = self.make_batch()
        before, _ = batch.reset(seed=123)
        bad_value = actions_at(0)
        bad_value[3, 3] = 2
        for actions in (bad_value, actions_at(0)[:-1], actions_at(0).astype(float), actions_at(0).astype(bool)):
            with self.assertRaises(ValueError):
                batch.step(actions)
        with self.assertRaises(ValueError):
            batch.step(actions_at(0), active=[1, 0, 1, 0])
        with self.assertRaises(ValueError):
            batch.reset(seed=-1)
        with self.assertRaises(ValueError):
            batch.reset(mask=[True])
        obs, _, _, _, info = batch.step(actions_at(0), active=[False] * 4)
        np.testing.assert_array_equal(obs, before)
        np.testing.assert_array_equal(info["tick"], [0] * 4)
        obs.fill(1.0)
        info["tick"].fill(99)
        obs, _, _, _, info = batch.step(actions_at(0))
        for slot, trace in enumerate(self.traces):
            np.testing.assert_array_equal(obs[slot], expected_observation(trace["steps"][0]["observation"], trace["course"]))
        np.testing.assert_array_equal(info["tick"], [1] * 4)

    def test_target_geometry_beyond_the_grid_is_distinguishable(self):
        def distant_goal(shift):
            course = json.loads(self.courses[0])
            for block in course["blocks"]:
                if block["position"]["z"] >= course["goal"]["min"]["z"]:
                    block["position"]["z"] += shift
            for corner in course["goal"].values():
                corner["z"] += shift
            return json.dumps(course)

        batch = ParkourBatch([distant_goal(5), distant_goal(6)], resources=self.resources)
        self.addCleanup(batch.close)
        obs, _ = batch.reset()
        np.testing.assert_array_equal(obs[0, 16:], obs[1, 16:])
        self.assertEqual(obs[1, 9] - obs[0, 9], 1 / 16)

    def test_native_resource_and_course_errors(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "missing Horizon movement table"):
                Resources(path)
        with self.assertRaisesRegex(ValueError, "course at slot 1"):
            ParkourBatch([self.courses[0], "{}"], resources=self.resources)
        with self.assertRaisesRegex(ValueError, "max ticks"):
            ParkourBatch(self.courses, resources=self.resources, max_ticks=0)

    def test_python_failure_recovery_uses_prefix_without_retry(self):
        batch = self.make_batch()
        batch.reset(seed=123)
        native = batch._native

        class Fault:
            def step(self, actions):
                prefix = native.step([actions[0], None, None, None])
                raise _native.NativeBatchError("Horizon tick failed", 2, prefix)

        # The Rust binding test induces a real Horizon fault. Here the injected
        # exception isolates the public wrapper's bookkeeping and error shape.
        batch._native = Fault()
        with self.assertRaises(PhysicsError) as failure:
            batch.step(actions_at(0), active=[True, False, True, True])
        error = failure.exception
        self.assertEqual(error.slot, 2)
        self.assertEqual(str(error), "Horizon tick failed")
        _, _, _, _, info = error.completed
        np.testing.assert_array_equal(info["stepped"], [True, False, False, False])
        np.testing.assert_array_equal(info["tick"], [1, 0, 0, 0])
        self.assertEqual(info["status"][2], "physics_error")
        batch._native = native
        with self.assertRaisesRegex(gym.error.ResetNeeded, "physics_error"):
            batch.step(actions_at(0))
        batch.reset(mask=[False, False, True, False])
        _, _, _, _, info = batch.step(actions_at(0))
        np.testing.assert_array_equal(info["tick"], [2, 1, 1, 1])
