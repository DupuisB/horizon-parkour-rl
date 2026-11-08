"""Managed resume using short real PPO runs and scratch-only archive edits."""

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
from overnight import config_for, parser_for_commands
from overnight_report import read_json, read_rows, write_json
import overnight_train as worker
from resume_archive import resume_source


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
        # Materialize once from the trusted installation; subsequent writes are scratch-only.
        with physics_snapshot(bundle, scratch=cls.root) as (snapshot, _):
            shutil.copytree(snapshot, cls.bundle, dirs_exist_ok=True)
        cls.definition = (ROOT / "fixtures/courses/six-jump.json").read_bytes()
        args = parser_for_commands().parse_args([
            "start", "--envs", "2", "--rollout", "4", "--steps", "8", "--seconds", "30", "--eval-samples", "1",
        ])
        cls.config = config_for(args)
        cls.config["episode"]["max_ticks"] = 4
        cls.config.update(resources=str(cls.bundle), resume=None, steps=8, seconds=30,
                          course_sha256=sha256(cls.definition).hexdigest(),
                          geometry_sha256=geometry_hash(json.loads(cls.definition)))
        torch.set_num_threads(1)
        cls.initial = cls.new_run(cls.config)
        with patch.object(worker, "configure_runtime"):
            worker.train(cls.initial)

    @classmethod
    def new_run(cls, config):
        run = cls.root / f"run-{len(list(cls.root.glob('run-*'))):02}"
        run.mkdir()
        (run / "course.json").write_bytes(cls.definition)
        write_json(run / "config.json", config)
        return run

    def setUp(self):
        self.parent = self.root / self._testMethodName
        shutil.copytree(self.initial, self.parent)
        self.before = read_json(self.parent / "provenance.json")
        self.rows = list(read_rows(self.parent / "checkpoints.jsonl"))
        self.child = deepcopy(self.config)
        self.child["seed"] += 1

    def rewrite(self):
        write_json(self.parent / "provenance.json", self.before)
        (self.parent / "checkpoints.jsonl").write_bytes(
            b"".join(json.dumps(row).encode() + b"\n" for row in self.rows))

    def train_child(self, *, legacy=False, ticks=None):
        self.child["resume"] = resume_source(self.parent, ticks, trusted=True, allow_legacy=legacy)
        run = self.new_run(self.child)
        with patch.object(worker, "configure_runtime"):
            worker.train(run)
        return run

    def reject(self, message, *, before_load=False, legacy=False):
        with patch.object(worker, "evaluate") as evaluation, \
                patch.object(worker.TimedPPO, "load", wraps=worker.TimedPPO.load) as load:
            with self.assertRaisesRegex(ValueError, message):
                self.train_child(legacy=legacy)
            evaluation.assert_not_called()
            if before_load:
                load.assert_not_called()
            else:
                load.assert_called_once()

    def test_fresh_and_unchanged_resume(self):
        self.assertEqual(self.rows[-1]["model_ticks"], 8)
        self.assertEqual(self.before["physics_lineage"], "manifest-v1")
        child = self.train_child()
        rows = list(read_rows(child / "checkpoints.jsonl"))
        self.assertEqual([(row["trained_ticks"], row["model_ticks"]) for row in rows], [(0, 8), (8, 16)])
        update, = read_rows(child / "training-updates.jsonl")
        self.assertEqual(update["optimizer_steps"], 8)
        self.assertEqual(update["ppo"]["n_updates"], 8)

    def test_explicit_initial_checkpoint(self):
        child = self.train_child(ticks=0)
        rows = list(read_rows(child / "checkpoints.jsonl"))
        self.assertEqual(rows[-1]["model_ticks"], 8)

    def test_sidecars_declare_eight_checkpoint_uses_four(self):
        self.child["ppo"]["n_steps"] = 8
        self.before["training_settings"]["ppo"]["n_steps"] = 8
        self.rewrite()
        self.reject("checkpoint PPO setting mismatch: n_steps")

    def test_saved_env_count_is_checked_before_sb3_can_overwrite_it(self):
        self.child["envs"] = 4
        self.before["training_settings"]["envs"] = 4
        self.rewrite()
        self.reject("checkpoint PPO setting mismatch: n_envs")

    def change_checkpoint(self, change):
        row = self.rows[-1]
        path = self.parent / row["checkpoint"]
        model = worker.TimedPPO.load(path, device="cpu")  # our own disposable run
        change(model)
        model.save(path)
        row["sha256"] = sha256(path.read_bytes()).hexdigest()
        self.rewrite()

    def test_rejects_material_optimizer_group_change(self):
        def change(model):
            model.policy.optimizer.param_groups[0]["betas"] = (0.8, 0.99)

        self.change_checkpoint(change)
        self.reject("checkpoint PPO optimizer parameter groups mismatch")

    def test_rejects_inherited_update_count_mismatch(self):
        self.change_checkpoint(lambda model: setattr(model, "_n_updates", 0))
        self.reject("checkpoint PPO inherited update count mismatch")

    def test_rejects_same_space_checkpoint_with_wrong_semantics(self):
        def change(model):
            model.parkour_semantics["action_version"] = 99

        self.change_checkpoint(change)
        self.reject("checkpoint PPO action, observation or reward semantics mismatch")

    def test_experimental_v6_is_outside_managed_resume(self):
        self.child.update(action_version=6, observation_version=5, reward_version="m1_goal_experiment_v5")
        self.reject("unsupported reward version m1_goal_experiment_v5", before_load=True)

    def test_path_swap_at_sb3_boundary_loads_only_verified_bytes(self):
        load = worker.TimedPPO.load
        path = self.parent / self.rows[-1]["checkpoint"]

        def swap(stream, **kwargs):
            path.write_bytes(b"replacement dummy bytes")
            self.assertEqual(sha256(stream.getvalue()).hexdigest(), self.rows[-1]["sha256"])
            return load(stream, **kwargs)

        with patch.object(worker.TimedPPO, "load", side_effect=swap) as spy:
            child = self.train_child()
        spy.assert_called_once()
        self.assertEqual(list(read_rows(child / "checkpoints.jsonl"))[-1]["model_ticks"], 16)

    def test_checkpoint_step_agrees_with_journal(self):
        self.rows[0]["model_ticks"] = 8
        self.rows[-1]["model_ticks"] = 16
        self.rewrite()
        self.reject("checkpoint model timestep mismatch")

    def test_checkpoint_local_tick_agrees_with_journal(self):
        self.change_checkpoint(lambda model: setattr(model, "parkour_trained_ticks", 0))
        self.reject("checkpoint run-local trained tick mismatch")

    def test_digest_failure_precedes_sb3(self):
        self.rows[-1]["sha256"] = "0" * 64
        self.rewrite()
        self.reject("checkpoint checksum mismatch", before_load=True)

    def test_physics_changes_precede_native_loading_and_sb3(self):
        for name in ("landing-definitions.json", "damage-catalog.json", "block-behaviours.json",
                     "data/minecraft/damage_type/fall.json"):
            with self.subTest(resource=name):
                path = self.bundle / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                try:
                    with patch.object(worker, "Resources") as native:
                        self.reject("resume provenance mismatch: physics_manifest", before_load=True)
                    native.assert_not_called()
                finally:
                    path.write_bytes(original)

    def test_legacy_requires_opt_in_and_keeps_partial_lineage(self):
        self.before.pop("physics_manifest")
        self.before.pop("physics_lineage")
        hashes = self.before["source_sha256"]
        self.before["source_sha256"] = {
            name: worker.LEGACY_SOURCE[name][0] if name in worker.LEGACY_SOURCE else hashes[name]
            for name in worker.SOURCE_FILES
        }
        def remove_checkpoint_tags(model):
            del model.parkour_semantics
            del model.parkour_trained_ticks

        self.change_checkpoint(remove_checkpoint_tags)
        self.reject("--allow-legacy-physics", before_load=True)
        child = self.train_child(legacy=True)
        self.assertEqual(read_json(child / "provenance.json")["physics_lineage"], "legacy-partial")
        self.assertNotIn("physics_manifest", read_json(self.parent / "provenance.json"))
        self.before["source_sha256"]["scripts/overnight.py"] = "0" * 64
        self.rewrite()
        self.reject("legacy source_sha256", before_load=True, legacy=True)


if __name__ == "__main__":
    unittest.main()
