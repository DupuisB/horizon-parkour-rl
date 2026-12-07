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
CONTROLLER = ROOT / "scripts" / "train_cli.py"
compose = runpy.run_path(str(COMPOSER))["compose_config"]


class ResolvedConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = compose("A1", ["task.fall_below_y=59.0"])
        cls.canonical = rl_config.resolve(cls.config)

    def test_experimental_profiles_are_deterministic_and_pin_contracts(self):
        identities = set()
        profiles = (
            ("G0", 6, "guided_parkour_v1", "experimental_sparse_v1", "sb3_ppo_full_map_v2", 600),
            ("G1", 6, "guided_parkour_v1", "guided_potential_v1", "sb3_ppo_full_map_v2", 600),
            ("G2", 6, "guided_parkour_v1", "ordered_landing_v2", "sb3_ppo_full_map_v2", 600),
            ("A0", 6, "autonomous_parkour_v1", "experimental_sparse_v1", "sb3_ppo_full_map_v2", 600),
            ("A1", 6, "autonomous_parkour_v1", "goal_potential_v1", "sb3_ppo_full_map_v2", 600),
            ("S1", 7, "staged_parkour_v1", "staged_v1", "sb3_ppo_staged_v1", 80),
        )
        for name, obs, task, reward, policy, max_ticks in profiles:
            with self.subTest(name=name), TemporaryDirectory() as scratch:
                data = compose(name, ["task.fall_below_y=59"])
                canonical = rl_config.resolve(data)
                identity = sha256(canonical).hexdigest()
                identities.add(identity)
                projected = rl_config.projection(rl_config.load(canonical, identity))
                self.assertEqual((projected["action_version"], projected["observation_version"]), (7, obs))
                self.assertEqual(projected["task_version"], task)
                self.assertEqual(projected["reward_version"], reward)
                self.assertEqual(projected["reward"], {})
                self.assertEqual(projected["termination_version"], "scored_deadline_v1")
                self.assertEqual(projected["episode"]["max_ticks"], max_ticks)
                self.assertEqual(projected["ppo"]["gamma"], .995)
                self.assertEqual(projected["policy_version"], policy)
                path = Path(scratch) / "resolved.json"
                for index in range(2):
                    result = subprocess.run(
                        [sys.executable, str(COMPOSER), name, "--output", str(path), "task.fall_below_y=59"],
                        env={**os.environ, "PYTHONHASHSEED": str(index)}, text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), identity)
                    self.assertEqual(path.read_bytes(), canonical)
        self.assertEqual(len(identities), 6)

    def test_hold_forward_profile_keeps_legacy_config_identity(self):
        overrides = ["task.fall_below_y=59"]
        current = rl_config.resolve(compose("A1Forward", overrides))
        legacy = rl_config.resolve(compose("A1Z", overrides))
        self.assertEqual(current, legacy)
        self.assertTrue(json.loads(current)["action"]["force_forward"])

    def test_cli_uses_profile_defaults_and_accepts_unlimited(self):
        from train_cli import parser_for_commands, resolve_cli_start

        parser = parser_for_commands()
        course = json.loads((ROOT / "fixtures/courses/six-jump-guided.json").read_bytes())
        for flags in (["--unlimited"], ["--seconds", "0"]):
            with self.subTest(flags=flags):
                args = parser.parse_args(["start", "--profile", "S1", "--steps", "64", *flags])
                config = json.loads(resolve_cli_start(args, course))["training"]
                self.assertIsNone(config["seconds"])
                self.assertEqual(config["steps"], 64)
                self.assertEqual(config["evaluation"]["every_ticks"], 32768)
                self.assertEqual(config["evaluation"]["sampled_episodes"], 15)
        args = parser.parse_args(["start", "--profile", "A1Z", "--eval-samples", "7"])
        self.assertEqual(args.profile, "A1Forward")
        config = json.loads(resolve_cli_start(args, course))["training"]
        self.assertEqual(config["seconds"], 28800)
        self.assertEqual(config["evaluation"]["sampled_episodes"], 7)

    def test_experimental_contract_rejects_semantic_overrides(self):
        for name in ("G0", "G1", "G2", "A0", "A1", "S1"):
            for override in ("termination.version=scored_deadline_v2", "policy.gamma=0.99",
                             "+reward.coefficients.finish=10", "action.version=5", "observation.version=4",
                             "policy.version=sb3_ppo_full_map_v1", "reward.version=experimental_sparse_v2"):
                with self.subTest(name=name, override=override), self.assertRaises(ValueError):
                    rl_config.resolve(compose(name, ["task.fall_below_y=59", override]))
            data = compose(name, ["task.fall_below_y=59"])
            del data["termination"]
            with self.assertRaises(ValueError):
                rl_config.resolve(data)
        for name, override in (("G1", "task=autonomous_parkour"), ("G2", "task=autonomous_parkour"),
                                ("A1", "task=guided_parkour"), ("S1", "task=guided_parkour"),
                                ("S1", "observation=v6"), ("S1", "policy=full_map_ppo"),
                                ("G2", "policy=staged_ppo"), ("G2", "observation=v7")):
            with self.assertRaisesRegex(ValueError, "incompatible component"):
                rl_config.resolve(compose(name, [override, "task.fall_below_y=59"]))

    def test_episode_tick_boundaries(self):
        for name in ("A1", "G1", "S1"):
            config = compose(name, ["task.fall_below_y=59"])
            for ticks in (0, 1, 600, 1200, 1201):
                with self.subTest(name=name, ticks=ticks):
                    config["task"]["max_ticks"] = ticks
                    if 1 <= ticks <= 1200:
                        canonical = rl_config.resolve(config)
                        checked = rl_config.load(canonical, sha256(canonical).hexdigest())
                        self.assertEqual(checked["task"]["max_ticks"], ticks)
                    else:
                        with self.assertRaisesRegex(ValueError, "invalid task episode limits"):
                            rl_config.resolve(config)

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
        for override in ("training.seed=true", "training.envs=0", "training.seconds=0", "training.steps=1",
                         "policy.gamma=1.1", "policy.batch_size=3",
                         "+reward.coefficients.typo=0"):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    rl_config.resolve(compose("A1", ["task.fall_below_y=59", override]))
        unlimited = rl_config.resolve(compose("G2", ["task.fall_below_y=59", "training.seconds=null", "training.steps=null"]))
        loaded = rl_config.load(unlimited, sha256(unlimited).hexdigest())
        self.assertIsNone(loaded["training"]["seconds"])
        self.assertIsNone(loaded["training"]["steps"])
        for raw in (self.canonical.replace(b'"schema":1', b'"schema":1,"schema":1'),
                    self.canonical.replace(b'"steps":null,', b''),
                    self.canonical + b'{}', b' ' * (rl_config.MAX_BYTES + 1)):
            with self.subTest(raw=raw[:128]):
                with self.assertRaises(ValueError):
                    rl_config.validate("resolve", raw)

    def test_positional_arrays_cannot_replace_named_objects(self):
        ordered = json.loads(self.canonical)
        with self.assertRaisesRegex(ValueError, "must be JSON objects"):
            rl_config.resolve(list(ordered.values()))
        for key in ("action", "observation", "reward", "task", "termination", "policy", "training"):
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
            with self.assertRaisesRegex(ValueError, "missing its resolved config identity"):
                rl_config.read_run(run, {})
            with self.assertRaisesRegex(ValueError, "identity differs from launch"):
                rl_config.read_run(run, config, launched="0" * 64)
