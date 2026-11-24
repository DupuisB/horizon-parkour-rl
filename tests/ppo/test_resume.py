"""Managed resume using short real full-map PPO runs and scratch-only archive edits."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from best_recording import geometry_hash
from overnight_report import read_json, read_rows, write_json
import overnight_train as worker
from replay_retention import POLICY
from resume_archive import resume_source
import rl_config


def make_payload(*, seed=20261107, envs=2, n_steps=4, steps=8, seconds=90, reward="goal_potential_v1"):
    return {
        "schema": 1,
        "action": {"version": 7},
        "observation": {"version": 6},
        "reward": {"version": reward, "coefficients": {}},
        "task": {"version": "autonomous_parkour_v1", "max_ticks": 4, "fall_below_y": 59.0},
        "termination": {"version": "scored_deadline_v1"},
        "policy": {
            "version": "sb3_ppo_full_map_v2",
            "net_arch": [128, 128],
            "n_steps": n_steps,
            "batch_size": n_steps * envs,
            "n_epochs": 1,
            "learning_rate": 0.0003,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.015,
        },
        "training": {
            "seed": seed,
            "envs": envs,
            "seconds": seconds,
            "steps": steps,
            "record_attempts": False,
            "evaluation": {
                "every_ticks": 131072,
                "every_seconds": 300,
                "sampled_episodes": 1,
                "policy_seed": 61337,
                "world_seed": 92611,
            },
        },
    }


class ManagedResumeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        bundle = Path(os.environ["HORIZON_RESOURCES"]).resolve()
        cls.bundle = cls.root / "bundle"
        cls.bundle.mkdir()
        from physics_provenance import physics_snapshot
        with physics_snapshot(bundle, scratch=cls.root) as (snapshot, _):
            shutil.copytree(snapshot, cls.bundle, dirs_exist_ok=True)
        cls.definition = (ROOT / "fixtures/courses/flat-platform.json").read_bytes()
        cls.payload = make_payload()
        torch.set_num_threads(1)
        cls.initial, cls.identity, cls.settings = cls.publish("initial", cls.payload)
        with patch.object(worker, "configure_runtime"):
            worker.train(cls.initial)

    @classmethod
    def publish(cls, name, payload, resume=None):
        run = cls.root / name
        run.mkdir()
        data = rl_config.resolve(payload)
        identity = sha256(data).hexdigest()
        (run / rl_config.RESOLVED).write_bytes(data)
        (run / "course.json").write_bytes(cls.definition)
        settings = {
            "schema": 1,
            **rl_config.projection(rl_config.load(data, identity)),
            rl_config.IDENTITY: identity,
            "course_id": "flat-platform",
            "course_sha256": sha256(cls.definition).hexdigest(),
            "geometry_sha256": geometry_hash(json.loads(cls.definition)),
            "resources": str(cls.bundle),
            "replay_retention": POLICY.copy(),
            "resume": resume,
        }
        write_json(run / "config.json", settings)
        return run, identity, settings

    def setUp(self):
        self.parent = self.root / self._testMethodName
        shutil.copytree(self.initial, self.parent)
        self.before = read_json(self.parent / "provenance.json")
        self.rows = list(read_rows(self.parent / "checkpoints.jsonl"))
        self.child_payload = deepcopy(self.payload)
        self.child_payload["training"]["seed"] += 1

    def rewrite(self):
        write_json(self.parent / "provenance.json", self.before)
        (self.parent / "checkpoints.jsonl").write_bytes(
            b"".join(json.dumps(row).encode() + b"\n" for row in self.rows))

    def train_child(self, *, ticks=None, payload=None, name="child"):
        source = {**resume_source(self.parent, ticks, trusted=True), rl_config.IDENTITY: self.identity}
        run, child_id, _ = self.publish(f"{self._testMethodName}-{name}", payload or self.child_payload, source)
        with patch.object(worker, "configure_runtime"):
            worker.train(run)
        return run, child_id

    def reject(self, message, *, before_load=False, payload=None):
        with patch.object(worker, "evaluate") as evaluation, \
                patch.object(worker.TimedPPO, "load", wraps=worker.TimedPPO.load) as load:
            with self.assertRaisesRegex(ValueError, message):
                self.train_child(payload=payload)
            evaluation.assert_not_called()
            if before_load:
                load.assert_not_called()
            else:
                load.assert_called_once()

    def test_fresh_and_unchanged_resume(self):
        self.assertEqual(self.rows[-1]["model_ticks"], 8)
        self.assertEqual(self.before["physics_lineage"], "manifest-v1")
        child, child_id = self.train_child()
        rows = list(read_rows(child / "checkpoints.jsonl"))
        self.assertEqual([(row["trained_ticks"], row["model_ticks"]) for row in rows], [(0, 8), (8, 16)])
        model = worker.TimedPPO.load(child / rows[-1]["checkpoint"], device="cpu")
        self.assertEqual(model.parkour_resolved_config_sha256, child_id)

    def test_explicit_initial_checkpoint(self):
        child, _ = self.train_child(ticks=0)
        rows = list(read_rows(child / "checkpoints.jsonl"))
        self.assertEqual(rows[-1]["model_ticks"], 8)

    def test_rejects_incompatible_reward_before_load(self):
        incompatible = deepcopy(self.child_payload)
        incompatible["reward"]["version"] = "experimental_sparse_v1"
        self.reject("resume resolved config compatibility mismatch", before_load=True, payload=incompatible)

    def change_checkpoint(self, change):
        row = self.rows[-1]
        path = self.parent / row["checkpoint"]
        model = worker.TimedPPO.load(path, device="cpu")
        change(model)
        model.save(path)
        row["sha256"] = sha256(path.read_bytes()).hexdigest()
        self.rewrite()

    def test_rejects_material_optimizer_group_change(self):
        self.change_checkpoint(lambda m: m.policy.optimizer.param_groups[0].update(betas=(0.8, 0.99)))
        self.reject("checkpoint PPO optimizer parameter groups mismatch")

    def test_rejects_inherited_update_count_mismatch(self):
        self.change_checkpoint(lambda model: setattr(model, "_n_updates", 0))
        self.reject("checkpoint PPO inherited update count mismatch")

    def test_rejects_wrong_semantics_or_config_identity(self):
        self.change_checkpoint(lambda m: m.parkour_semantics.update(action_version=99))
        self.reject("checkpoint PPO action, observation or reward semantics mismatch")

    def test_rejects_changed_source_or_physics_before_load(self):
        self.before["source_sha256"]["scripts/overnight.py"] = "0" * 64
        self.rewrite()
        self.reject("resume provenance mismatch: source_sha256", before_load=True)

    def test_physics_changes_precede_native_loading_and_sb3(self):
        path = self.bundle / "landing-definitions.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        try:
            with patch.object(worker, "Resources") as native:
                self.reject("resume provenance mismatch: physics_manifest", before_load=True)
            native.assert_not_called()
        finally:
            path.write_bytes(original)

    def test_digest_failure_precedes_sb3(self):
        self.rows[-1]["sha256"] = "0" * 64
        self.rewrite()
        self.reject("checkpoint checksum mismatch", before_load=True)


if __name__ == "__main__":
    unittest.main()
