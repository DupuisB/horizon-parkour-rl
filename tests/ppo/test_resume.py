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
import rl_config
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

    def test_pre_registry_worker_source_hashes_still_resume(self):
        for path, (historical, _) in worker.PRE_REGISTRY_SOURCE.items():
            self.before["source_sha256"][path] = historical
        self.rewrite()
        child = self.train_child()
        self.assertEqual(list(read_rows(child / "checkpoints.jsonl"))[-1]["model_ticks"], 16)
        self.before["source_sha256"]["scripts/overnight.py"] = "0" * 64
        self.rewrite()
        self.reject("resume provenance mismatch: source_sha256", before_load=True)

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


class VersionedResumeTest(unittest.TestCase):
    def test_worker_archives_and_binds_checkpoint_to_exact_config(self):
        try:
            rl_config.validator()
        except ValueError:
            self.skipTest("build the standalone parkour-config validator first")
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            definition = (ROOT / "fixtures/courses/six-jump.json").read_bytes()
            args = parser_for_commands().parse_args([
                "start", "--envs", "2", "--rollout", "4", "--eval-samples", "1",
            ])
            config = config_for(args)
            config.update(resources=os.environ["HORIZON_RESOURCES"], resume=None, steps=8, seconds=90,
                          course_id="six-jump", course_sha256=sha256(definition).hexdigest(),
                          geometry_sha256=geometry_hash(json.loads(definition)))
            ppo = config["ppo"].copy()
            ppo["net_arch"] = ppo.pop("policy_kwargs")["net_arch"]
            payload = {
                "schema": 1, "action": {"version": 3}, "observation": {"version": 2},
                "reward": {"version": "six_jump_route_v1", "coefficients": config["reward"]},
                "task": {"version": "named_route_v1", "max_ticks": 4, "fall_below_y": 60.0},
                "policy": {"version": "sb3_ppo_mlp_v1", **ppo},
                "training": {key: config[key] for key in ("envs", "seed", "evaluation",
                                                          "steps", "seconds", "record_attempts")},
            }

            def publish(name, payload, resume=None):
                run = base / name
                run.mkdir()
                data = rl_config.resolve(payload)
                identity = sha256(data).hexdigest()
                (run / rl_config.RESOLVED).write_bytes(data)
                (run / "course.json").write_bytes(definition)
                settings = {**config, **rl_config.projection(rl_config.load(data, identity)),
                            rl_config.IDENTITY: identity, "resume": resume}
                write_json(run / "config.json", settings)
                return run, identity, settings

            parent, identity, settings = publish("parent", payload)
            env = {rl_config.LAUNCH_IDENTITY: identity,
                   rl_config.LAUNCH_SETTINGS: rl_config.settings_identity(settings)}
            torch.set_num_threads(1)
            with patch.object(worker, "configure_runtime"), patch.dict(os.environ, env):
                write_json(parent / "config.json", {**settings, "resources": "changed"})
                with self.assertRaisesRegex(ValueError, "worker settings differ from launch"):
                    worker.train(parent)
                write_json(parent / "config.json", settings)
                with patch.object(worker, "version", return_value="3.0"):
                    with self.assertRaisesRegex(ValueError, "requires stable-baselines3==2.7.1"):
                        worker.train(parent)
                worker.train(parent)

            before = read_json(parent / "provenance.json")
            self.assertEqual(before[rl_config.IDENTITY], identity)
            self.assertEqual(before["run_settings_sha256"], rl_config.settings_identity(settings))
            self.assertEqual((before["task_version"], before["policy_version"]),
                             ("named_route_v1", "sb3_ppo_mlp_v1"))
            rows = list(read_rows(parent / "checkpoints.jsonl"))
            path = parent / rows[-1]["checkpoint"]
            model = worker.TimedPPO.load(path, device="cpu")
            self.assertEqual(model.parkour_resolved_config_sha256, identity)

            def select_parent():
                return {**resume_source(parent, 8, trusted=True, allow_legacy=False),
                        rl_config.IDENTITY: identity}

            child_payload = deepcopy(payload)
            child_payload["training"]["seed"] += 1
            child, child_identity, _ = publish("child", child_payload, select_parent())
            self.assertNotEqual(identity, child_identity)
            with patch.object(worker, "configure_runtime"):
                worker.train(child)
            child_rows = list(read_rows(child / "checkpoints.jsonl"))
            self.assertEqual(child_rows[-1]["model_ticks"], 16)
            child_model = worker.TimedPPO.load(child / child_rows[-1]["checkpoint"], device="cpu")
            self.assertEqual(child_model.parkour_resolved_config_sha256, child_identity)

            incompatible = deepcopy(child_payload)
            incompatible["reward"]["coefficients"]["fell"] = -0.1
            wrong_child, _, _ = publish("incompatible", incompatible, select_parent())
            with patch.object(worker, "configure_runtime"), patch.object(worker.TimedPPO, "load") as loader:
                with self.assertRaisesRegex(ValueError, "resume resolved config compatibility mismatch"):
                    worker.train(wrong_child)
                loader.assert_not_called()

            model.parkour_resolved_config_sha256 = child_identity
            model.save(path)
            rows[-1]["sha256"] = sha256(path.read_bytes()).hexdigest()
            (parent / "checkpoints.jsonl").write_bytes(
                b"".join(json.dumps(row).encode() + b"\n" for row in rows))
            attacked, _, _ = publish("attacked", child_payload, select_parent())
            with patch.object(worker, "configure_runtime"), patch.object(worker, "evaluate") as evaluation:
                with self.assertRaisesRegex(ValueError, "checkpoint resolved config identity mismatch"):
                    worker.train(attacked)
                evaluation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
