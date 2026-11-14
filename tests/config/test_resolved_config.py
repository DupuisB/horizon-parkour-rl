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

    def test_named_drafts_are_blocked(self):
        for name in ("G0", "G1", "G2", "A0", "A1"):
            with self.subTest(name=name), TemporaryDirectory() as scratch:
                data = compose(name)
                self.assertEqual((data["experiment"], data["status"]), (name, "draft"))
                self.assertTrue(all(data[key] is None for key in ("action", "observation", "reward", "task", "policy")))
                path = Path(scratch) / "resolved.json"
                result = subprocess.run([sys.executable, str(COMPOSER), name, "--output", str(path)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("awaiting an approved component assignment", result.stderr)
                self.assertFalse(path.exists())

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
                         "policy.gamma=1.1", "policy.batch_size=3", "task.max_ticks=0",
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
            with self.assertRaisesRegex(ValueError, "missing its resolved config identity"):
                rl_config.read_run(run, {})
            with self.assertRaisesRegex(ValueError, "identity differs from launch"):
                rl_config.read_run(run, config, launched="0" * 64)
