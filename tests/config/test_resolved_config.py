"""Deterministic cross-language tests for the managed configuration contract."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import rl_config

COMPOSER = ROOT / "scripts" / "resolve-config.py"
CONTROLLER = ROOT / "scripts" / "overnight.py"
NATIVE_MAX_TICKS = 2**31 - 1
compose = runpy.run_path(str(COMPOSER))["compose_config"]


class ResolvedConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = compose("managed_named_route")
        cls.canonical = rl_config.resolve(cls.config)

    def test_repeated_processes_produce_identical_canonical_bytes(self):
        with TemporaryDirectory() as scratch:
            for index in range(2):
                path = Path(scratch) / f"config-{index}.json"
                env = {**os.environ, "PYTHONHASHSEED": str(index)}
                result = subprocess.run(
                    [sys.executable, str(COMPOSER), "managed_named_route", "--output", str(path)],
                    env=env, capture_output=True, check=True, text=True,
                )
                self.assertEqual(path.read_bytes(), self.canonical)
                self.assertEqual(result.stdout.strip(), sha256(self.canonical).hexdigest())
        self.assertEqual(sha256(self.canonical).hexdigest(),
                         "675afa4d6e6f572b66a1c3aa99d8fa5a1f8b636a876f73c071c71344c2c9a953")
        self.assertEqual(rl_config.resolve(dict(reversed(list(self.config.items())))), self.canonical)
        self.assertEqual(rl_config.load(self.canonical, sha256(self.canonical).hexdigest()), self.config)

    def test_experimental_profiles_are_deterministic_and_pin_contracts(self):
        identities = set()
        for name, task, reward in (("G0", "guided", "experimental_sparse_v1"),
                                   ("G1", "guided", "guided_potential_v1"),
                                   ("G2", "guided", "ordered_landing_v1"),
                                   ("A0", "autonomous", "experimental_sparse_v1"),
                                   ("A1", "autonomous", "goal_potential_v1")):
            with self.subTest(name=name), TemporaryDirectory() as scratch:
                data = compose(name, ["task.fall_below_y=59"])
                canonical = rl_config.resolve(data)
                identity = sha256(canonical).hexdigest()
                identities.add(identity)
                projected = rl_config.projection(rl_config.load(canonical, identity))
                self.assertEqual((projected["action_version"], projected["observation_version"]), (7, 6))
                self.assertEqual(projected["task_version"], f"{task}_parkour_v1")
                self.assertEqual(projected["reward_version"], reward)
                self.assertEqual(projected["reward"], {})
                self.assertEqual(projected["termination_version"], "scored_deadline_v1")
                self.assertEqual(projected["ppo"]["gamma"], .995)
                self.assertEqual(projected["policy_version"], "sb3_ppo_full_map_v2")
                path = Path(scratch) / "resolved.json"
                for index in range(2):
                    result = subprocess.run(
                        [sys.executable, str(COMPOSER), name, "--output", str(path), "task.fall_below_y=59"],
                        env={**os.environ, "PYTHONHASHSEED": str(index)}, text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), identity)
                    self.assertEqual(path.read_bytes(), canonical)
        self.assertEqual(len(identities), 5)

    def test_experimental_contract_rejects_semantic_overrides(self):
        for name in ("G0", "G1", "G2", "A0", "A1"):
            for override in ("termination.version=scored_deadline_v2", "policy.gamma=0.99",
                             "+reward.coefficients.finish=10", "action.version=5", "observation.version=4",
                             "policy.version=sb3_ppo_full_map_v1", "reward.version=experimental_sparse_v2"):
                with self.subTest(name=name, override=override), self.assertRaises(ValueError):
                    rl_config.resolve(compose(name, ["task.fall_below_y=59", override]))
            data = compose(name, ["task.fall_below_y=59"])
            del data["termination"]
            with self.assertRaisesRegex(ValueError, "incompatible termination"):
                rl_config.resolve(data)
        for name, override in (("G1", "task=autonomous_parkour"), ("G2", "task=autonomous_parkour"),
                                ("A1", "task=guided_parkour")):
            with self.assertRaisesRegex(ValueError, "incompatible component"):
                rl_config.resolve(compose(name, [override, "task.fall_below_y=59"]))
        historical = compose("full_map", ["task.fall_below_y=59"])
        for value in ({"version": "scored_deadline_v1"}, {"version": "historical_v1"}, None, ["scored_deadline_v1"]):
            with self.assertRaises(ValueError):
                rl_config.resolve({**historical, "termination": value})

    def test_compatible_composition_and_same_shape_incompatibility(self):
        for name, action, observation in (("managed_ordered_route", 3, 2),
                                          ("managed_reward_only", 4, 3), ("managed_m9a", 5, 4)):
            with self.subTest(name=name):
                payload = compose(name, ["task.fall_below_y=59"])
                canonical = rl_config.resolve(payload)
                config = rl_config.projection(rl_config.load(canonical, sha256(canonical).hexdigest()))
                self.assertEqual((config["action_version"], config["observation_version"]), (action, observation))
        config = compose("managed_reward_only", ["task.fall_below_y=59"])
        config["action"]["version"] = 2  # Same MultiDiscrete shape as v4.
        with self.assertRaisesRegex(ValueError, "incompatible component"):
            rl_config.resolve(config)
        config = compose("managed_m9a", ["action=v4", "task.fall_below_y=59"])
        with self.assertRaisesRegex(ValueError, "incompatible component"):
            rl_config.resolve(config)

    def test_episode_tick_boundaries(self):
        for name, limit in (("managed_named_route", NATIVE_MAX_TICKS),
                            ("managed_ordered_route", 1200), ("managed_m9a", 1200)):
            config = compose(name, ["task.fall_below_y=59"])
            for ticks in (0, 1, 1200, 1201, NATIVE_MAX_TICKS, NATIVE_MAX_TICKS + 1):
                with self.subTest(name=name, ticks=ticks):
                    config["task"]["max_ticks"] = ticks
                    if 1 <= ticks <= limit:
                        canonical = rl_config.resolve(config)
                        checked = rl_config.load(canonical, sha256(canonical).hexdigest())
                        self.assertEqual(checked["task"]["max_ticks"], ticks)
                    else:
                        with self.assertRaisesRegex(ValueError, "invalid task episode limits"):
                            rl_config.resolve(config)

    def test_full_map_modes_pin_the_compatible_components(self):
        identities = set()
        for task in ("autonomous_parkour", "guided_parkour"):
            data = compose("full_map", [f"task={task}", "task.fall_below_y=59"])
            canonical = rl_config.resolve(data)
            identity = sha256(canonical).hexdigest()
            identities.add(identity)
            config = rl_config.projection(rl_config.load(canonical, identity))
            self.assertEqual((config["action_version"], config["observation_version"]), (7, 6))
            self.assertEqual(config["task_version"], f"{task}_v1")
            self.assertEqual(config["reward_version"], "native_sparse_v1")
            self.assertEqual(config["policy_version"], "sb3_ppo_full_map_v2")
            old = canonical.replace(b"sb3_ppo_full_map_v2", b"sb3_ppo_full_map_v1")
            with self.assertRaisesRegex(ValueError, "requires its original build"):
                rl_config.load(old, sha256(old).hexdigest())
        self.assertEqual(len(identities), 2)
        for override in ("action=v5", "action.version=6", "observation=v4",
                         "policy=managed_ppo", "reward=goal_distance_v4", "task=custom_goal"):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "incompatible component"):
                rl_config.resolve(compose("full_map", [override, "task.fall_below_y=59"]))
        data["reward"]["coefficients"]["finish"] = 1.0
        with self.assertRaisesRegex(ValueError, "no configurable coefficients"):
            rl_config.resolve(data)

    def test_oversized_named_route_is_rejected_before_worker_launch(self):
        ticks = NATIVE_MAX_TICKS + 1
        with TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            path = scratch / "resolved.json"
            resolve = subprocess.run(
                [sys.executable, str(COMPOSER), "managed_named_route", "--output", str(path),
                 f"task.max_ticks={ticks}"],
                capture_output=True, text=True,
            )
            self.assertEqual(resolve.returncode, 2, resolve.stderr)
            self.assertIn("invalid task episode limits", resolve.stderr)
            self.assertFalse(path.exists())

            # Simulate JSON from a resolver without the native upper bound.
            original = b'"max_ticks":' + str(self.config["task"]["max_ticks"]).encode()
            invalid = self.canonical.replace(original, b'"max_ticks":' + str(ticks).encode(), 1)
            self.assertEqual(json.loads(invalid)["task"]["max_ticks"], ticks)
            path.write_bytes(invalid)
            root = scratch / "runs"
            launch = subprocess.run(
                [sys.executable, str(CONTROLLER), "start-config", str(path),
                 sha256(invalid).hexdigest(), "--root", str(root)],
                env={**os.environ, "HORIZON_RESOURCES": str(scratch / "missing-resources")},
                capture_output=True, text=True,
            )
            self.assertEqual(launch.returncode, 1, launch.stderr)
            self.assertIn("invalid task episode limits", launch.stderr)
            self.assertFalse(root.exists())

    def test_unknown_versions_and_schema(self):
        for group, invalid in (("action", 99), ("observation", 99), ("reward", "new"),
                               ("task", "new"), ("policy", "new")):
            with self.subTest(group=group):
                config = deepcopy(self.config)
                config[group]["version"] = invalid
                with self.assertRaisesRegex(ValueError, f"unknown {group} version"):
                    rl_config.resolve(config)
        with self.assertRaisesRegex(ValueError, "unsupported config schema"):
            rl_config.resolve({**self.config, "schema": 2})

    def test_types_keys_ranges_and_duplicates(self):
        for override in ("training.seed=true", "training.envs=0", "training.steps=1",
                         "policy.gamma=1.1", "policy.batch_size=3",
                         "reward.coefficients.progress=-0.1", "reward.coefficients.fell=1",
                         "reward.coefficients.finish=0", "+reward.coefficients.typo=0",
                         "reward.coefficients.finish='10'", "reward.coefficients.finish=.inf"):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    rl_config.resolve(compose("managed_named_route", [override]))
        for raw in (self.canonical.replace(b'"schema":1', b'"schema":1,"schema":1'),
                    self.canonical.replace(b'"fell":', b'"fell":0,"fell":'),
                    self.canonical.replace(b'"steps":null,', b''),
                    self.canonical + b'{}', b' ' * (rl_config.MAX_BYTES + 1)):
            with self.subTest(raw=raw[:128]):
                with self.assertRaises(ValueError):
                    rl_config.validate("resolve", raw)

    def test_positional_arrays_cannot_replace_named_objects(self):
        ordered = json.loads(self.canonical)
        with self.assertRaisesRegex(ValueError, "must be JSON objects"):
            rl_config.resolve(list(ordered.values()))
        for key in ("action", "observation", "reward", "task", "policy", "training"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "must be JSON objects"):
                rl_config.resolve({**ordered, key: list(ordered[key].values())})
        config = deepcopy(ordered)
        config["training"]["evaluation"] = list(ordered["training"]["evaluation"].values())
        with self.assertRaisesRegex(ValueError, "must be JSON objects"):
            rl_config.resolve(config)

    def test_tampering_and_noncanonical_input(self):
        identity = sha256(self.canonical).hexdigest()
        changed = self.canonical.replace(b'20261107', b'20261108')
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            rl_config.load(changed, identity)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            rl_config.validate("check", changed, identity)
        noncanonical = json.dumps(self.config, indent=2).encode()
        with self.assertRaisesRegex(ValueError, "not canonical"):
            rl_config.load(noncanonical, sha256(noncanonical).hexdigest())

    def test_run_projection_and_missing_identity(self):
        with TemporaryDirectory() as scratch:
            run = Path(scratch)
            archive = run / rl_config.RESOLVED
            archive.write_bytes(self.canonical)
            identity = sha256(self.canonical).hexdigest()
            config = {**rl_config.projection(self.config), rl_config.IDENTITY: identity}
            self.assertEqual(rl_config.read_run(run, config, launched=identity), self.config)
            with self.assertRaisesRegex(ValueError, "worker settings differ"):
                rl_config.read_run(run, {**config, "seed": 3})
            with self.assertRaisesRegex(ValueError, "worker settings differ"):
                rl_config.read_run(run, {**config, "policy_version": rl_config.FULL_MAP_POLICY})
            with self.assertRaisesRegex(ValueError, "missing its resolved config identity"):
                rl_config.read_run(run, {})
            with self.assertRaisesRegex(ValueError, "identity differs from launch"):
                rl_config.read_run(run, config, launched="0" * 64)
