from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import horizon_training as training
import train_cli
import rl_config
import studio_config

WORLD_A = "a" * 64
WORLD_B = "b" * 64


class TrainingControllerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "runs"
        self.control = self.base / "control"
        self.controller = training.Controller(self.root, self.control)
        self.resources = Path(os.environ.get("HORIZON_RESOURCES", ""))
        (self.base / "horizon-resources.json").touch()
        env = patch.dict(os.environ, HORIZON_RESOURCES=str(self.base))
        self.addCleanup(env.stop)
        env.start()

    def wait(self, check):
        deadline = monotonic() + 5
        while not check():
            self.assertLess(monotonic(), deadline, "detached worker did not respond")
            sleep(0.025)

    def test_helper_uses_the_same_configured_roots_as_the_native_mod(self):
        with patch.dict(os.environ, PARKOUR_TRAIN_DIR=str(self.root), PARKOUR_TRAIN_CONTROL=str(self.control)):
            with patch.object(training, "Controller", return_value=self.controller) as controller:
                with patch("builtins.print"):
                    self.assertEqual(training.main(["refresh"]), 0)
                controller.assert_called_once_with(self.root.resolve(), self.control.resolve())

    def start_worker(self, controller, studio):
        worker = self.base / "worker.py"
        worker.write_text("""
from pathlib import Path
import sys
from time import monotonic, sleep
sys.path.insert(0, str(Path.cwd() / "scripts"))
import train_cli
import os
import rl_config

def stand_in(run):
    if rl_config.LAUNCH_IDENTITY in os.environ:
        config = train_cli.read_json(run / "config.json")
        rl_config.read_run(run, config, launched=os.environ[rl_config.LAUNCH_IDENTITY])
        assert rl_config.settings_identity(config) == os.environ[rl_config.LAUNCH_SETTINGS]
    deadline = monotonic() + 20
    while not (run / "stop.requested").exists() and monotonic() < deadline:
        sleep(0.02)
    if (run / "stop.requested").exists():
        train_cli.write_json(run / "state.json", {"status":"stopped","ticks":8,"seconds":1})
    return 0

train_cli.worker = stand_in
sys.exit(train_cli.main())
""")

        def spawn(*args, **kwargs):
            child = subprocess.Popen(*args, **kwargs)

            def stop_fixture():
                if child.poll() is None:
                    (Path(args[0][4]) / "stop.requested").touch()
                    child.wait(timeout=5)

            self.addCleanup(stop_fixture)
            return child

        with patch.object(train_cli, "__file__", str(worker)), patch.object(train_cli, "subprocess") as process:
            process.Popen.side_effect = spawn
            process.DEVNULL = subprocess.DEVNULL
            try:
                message = controller.start_studio(*studio)
            except RuntimeError as error:
                log = max(self.root.glob("run-*/train.log"), default=None)
                if log is not None:
                    error.add_note(log.read_text(errors="replace"))
                raise
        run = self.controller.latest()
        self.assertIn(training.experiment_id(run), message)
        return run, message

    def studio_export(self, *, targets, world=WORLD_A):
        course = json.loads((training.ROOT / "fixtures/courses/flat-platform.json").read_bytes())
        if targets is not None:
            course["route"] = {"version": 1, "targets": targets}
        root = self.base / "exports"
        export = root / world / "flat-platform.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        training.write_json(export, course)
        return root, export, train_cli.sha256(export.read_bytes()).hexdigest()

    def test_evaluation_model_selects_named_and_custom_checkpoints(self):
        checkpoint = self.base / "runway.pt"
        checkpoint.touch()
        with patch.dict(os.environ, PARKOUR_EVAL2_CHECKPOINT=str(checkpoint),
                        PARKOUR_EVAL2_LAYOUT="clearance_3d_flanks"):
            self.assertEqual(training.evaluation_model("runway"),
                             (checkpoint.resolve(), "clearance_3d_flanks"))
        self.assertEqual(training.evaluation_model(f"voxel={checkpoint}"),
                         (checkpoint.resolve(), "voxel"))
        with self.assertRaisesRegex(ValueError, "not found"):
            training.evaluation_model(f"voxel={self.base / 'missing.pt'}")
        with self.assertRaisesRegex(ValueError, "Choose clearance"):
            training.evaluation_model("invalid")

    def test_studio_profiles_resolve_all_components(self):
        for name, profile in studio_config.profiles().items():
            with self.subTest(name=name):
                output = self.base / f"{name}.json"
                identity = studio_config.resolve(
                    profile, output, seconds=30, steps=1048576, fall_below_y=59.0,
                )
                resolved = rl_config.load(output.read_bytes(), identity)
                self.assertEqual(studio_config.components(resolved),
                                 {key: profile[key] for key in studio_config.components(resolved)})
                self.assertEqual(resolved["policy"]["gamma"], 0.995)
                self.assertEqual(resolved["training"]["seconds"], 30)
                self.assertEqual(resolved["training"]["steps"], 1048576)
                evaluation = resolved["training"]["evaluation"]
                expected = (32768, 15) if name == "S1" else (131072, 3)
                self.assertEqual((evaluation["every_ticks"], evaluation["sampled_episodes"]), expected)

    def test_studio_launch_archives_effective_versions_and_preserves_save_worker_lock(self):
        target = {"x": 0, "y": 63, "z": 1}
        root, _, digest = self.studio_export(targets=[target], world=WORLD_A)
        _, _, digest_b = self.studio_export(targets=[target], world=WORLD_B)
        own = training.Controller(self.root, self.control, WORLD_A)
        other = training.Controller(self.root, self.control, WORLD_B)
        with patch.dict(os.environ, HORIZON_RESOURCES=str(self.resources), PARKOUR_EXPORT_DIR=str(root)):
            for selected, seconds in (("G1", 30), ("A1", 30), ("A1Forward", 30), ("G2", 0), ("S1", 30)):
                with self.subTest(selected=selected, seconds=seconds):
                    overrides = {
                        "A1": {"progress_weight": 0.0, "finish_reward": 2.25},
                        "A1Forward": {"progress_weight": 0.0},
                        "G2": {"fall_penalty": 0.75},
                        "S1": {"landing_reward": 1.5, "crouch_penalty": 0.0},
                    }.get(selected, {})
                    run, message = self.start_worker(own, ("flat-platform", digest, selected, seconds, overrides))
                    self.assertIn(studio_config.profiles()[selected]["label"], message)
                    status = own.status()
                    self.assertTrue(status["active"])
                    config = training.read_json(run / "config.json")
                    payload = rl_config.read_run(run, config)
                    self.assertEqual(payload["reward"]["coefficients"], overrides)
                    self.assertEqual(config["reward"], overrides)
                    self.assertEqual(config.get("force_forward", False), selected == "A1Forward")
                    self.assertEqual(payload["task"]["fall_below_y"], 59.0)
                    self.assertEqual(own.bound_world(run), WORLD_A)
                    self.assertIsNone(other.status()["run"])
                    budget = "Budget Unlimited" if seconds == 0 else f"Budget {seconds} seconds"
                    if seconds == 0:
                        self.assertIsNone(payload["training"]["seconds"])
                        self.assertIsNone(payload["training"]["steps"])
                    expected_items = (
                        ("Action v7", "Observation v7", "scored_deadline_v1",
                         "sb3_ppo_staged_v1", budget, "80 ticks", digest,
                         config[rl_config.IDENTITY], payload["task"]["version"],
                         payload["reward"]["version"])
                        if selected == "S1" else
                        ("Action v7", "Observation v6", "scored_deadline_v1",
                         "sb3_ppo_full_map_v2", budget, "600 ticks", digest,
                         config[rl_config.IDENTITY], payload["task"]["version"],
                         payload["reward"]["version"])
                    )
                    for expected in expected_items:
                        self.assertIn(expected, status["profile"])
                    with self.assertRaisesRegex(ValueError, "already active"):
                        other.start_studio("flat-platform", digest_b, "A1", 30)
                    self.assertIn("No stop sent", other.stop())
                    self.assertIn("Stop requested", own.stop())
                    self.wait(lambda: not own.status()["active"])
                    self.assertEqual(own.status()["run"]["status"], "stopped")
                    config["observation_version"] = 4
                    training.write_json(run / "config.json", config)
                    with redirect_stderr(StringIO()):
                        self.assertIn("configuration unavailable", own.status()["profile"])

    def test_studio_rejects_unknown_incompatible_and_invalid_export_before_spawn(self):
        target = {"x": 0, "y": 63, "z": 1}
        root, _, digest = self.studio_export(targets=None)
        own = training.Controller(self.root, self.control, WORLD_A)
        with (patch.dict(os.environ, HORIZON_RESOURCES=str(self.resources), PARKOUR_EXPORT_DIR=str(root)),
              patch.object(train_cli, "subprocess") as worker):
            for config, course_hash, expected in (
                ("../G1.yaml", digest, "Unknown Studio"),
                ("G1", digest, "needs valid authored"),
                ("S1", digest, "needs valid authored"),
                ("A1", "0" * 64, "export changed"),
                ("managed_m9a", digest, "Unknown Studio"),
            ):
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, expected):
                    own.start_studio("flat-platform", course_hash, config, 30)
            for overrides, expected in (
                ({"progress_weight": -0.5}, "nonnegative"),
                ({"landing_reward": 2.0}, "unknown reward coefficient"),
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, expected):
                    own.start_studio("flat-platform", digest, "A1", 30, overrides)
            _, _, invalid = self.studio_export(targets=[target, target])
            with self.assertRaisesRegex((ValueError, RuntimeError), "[Rr]oute"):
                own.start_studio("flat-platform", invalid, "G0", 30)
            _, _, guided = self.studio_export(targets=[target])
            profiles = studio_config.profiles()
            profiles["G1"]["observation"] = 4
            with (patch.object(studio_config, "profiles", return_value=profiles),
                  self.assertRaisesRegex(ValueError, "does not match the selected")):
                own.start_studio("flat-platform", guided, "G1", 30)
            worker.Popen.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_detached_lock_recovery_cooperative_stop_and_unique_runs(self):
        root, _, digest = self.studio_export(targets=None)
        own = training.Controller(self.root, self.control, WORLD_A)
        with patch.dict(os.environ, HORIZON_RESOURCES=str(self.resources), PARKOUR_EXPORT_DIR=str(root)):
            run, _ = self.start_worker(own, ("flat-platform", digest, "A1", 30))
            restarted = training.Controller(self.root, self.control, WORLD_A)
            self.assertTrue(restarted.status()["active"])
            with self.assertRaisesRegex(ValueError, "already active"):
                restarted.start_studio("flat-platform", digest, "A1", 30)
            self.assertIn("Stop requested", restarted.stop())
            self.wait(lambda: not restarted.status()["active"])
            self.assertEqual(restarted.status()["run"]["status"], "stopped")
            second, _ = self.start_worker(own, ("flat-platform", digest, "A0", 30))
            self.assertNotEqual(run, second)
            restarted.stop()
            self.wait(lambda: not restarted.status()["active"])
            self.assertEqual(len(restarted.refresh()["index"]["runs"]), 2)

    def test_reward_respects_heartbeat_and_ignores_partial_tail(self):
        path = self.base / "training-updates.jsonl"
        rows = [{"mean_reward": 2.0, "seconds": 2, "env_ticks": 8},
                {"mean_reward": None, "seconds": 3, "env_ticks": 16},
                {"mean_reward": 7.0, "seconds": 5, "env_ticks": 32}]
        path.write_text("\n".join(map(json.dumps, rows)) + '\n{"mean_reward":')
        state = {"ticks": 16, "seconds": 4}
        self.assertEqual(training.last_reward(self.base, state, 1),
                         {"mean": 2.0, "ticks": 8, "age": 3})

    def fixture(self, tag, *, world=None, state="stopped", course_id="six-jump"):
        run = self.root / f"run-20261107T053840.721748Z-{tag}"
        run.mkdir(parents=True)
        self.control.mkdir(exist_ok=True)
        course = json.loads((training.ROOT / "fixtures/courses/six-jump.json").read_text())
        course["id"] = course_id
        training.write_json(run / "course.json", course)
        config = {"schema": 1, "course_id": course_id,
                  "course_sha256": train_cli.sha256((run / "course.json").read_bytes()).hexdigest()}
        training.write_json(run / "config.json", config)
        (run / "worker.lock").touch()
        training.write_json(run / "state.json", {"status": state, "ticks": 400, "trained_ticks": 384,
                                                "seconds": 7, "training_successes": 0})
        if world:
            training.write_json(run / training.ASSOCIATION, {
                "run": run.name, "world_id": world, "course_sha256": config["course_sha256"],
            })
            training.write_json(self.control / f"world-{world}.json", run.name)
        training.write_json(self.control / "latest.json", run.name)
        return run

    def test_reopening_same_save_ignores_other_saves_latest_run(self):
        a = self.fixture("a", world=WORLD_A, course_id="course-a")
        b = self.fixture("b", world=WORLD_B, course_id="course-b", state="failed")
        first = training.Controller(self.root, self.control, WORLD_A)
        reopened = training.Controller(self.root, self.control, WORLD_A)
        second = training.Controller(self.root, self.control, WORLD_B)
        with redirect_stderr(StringIO()):
            self.assertEqual(first.status()["run"]["id"], training.experiment_id(a))
            self.assertEqual(reopened.status()["run"]["course_id"], "course-a")
            status = second.status()
        self.assertEqual(status["run"]["course_id"], "course-b")
        self.assertEqual(status["run"]["status"], "failed")
        self.assertEqual(status["optimized_ticks"], 384)
        training.write_json(self.control / first.world_pointer(), b.name)
        with self.assertRaisesRegex(training.ChatError, "does not match this save"):
            reopened.stop()
        self.assertFalse((b / "stop.requested").exists())

    def test_studio_status_retries_a_transient_heartbeat_replacement(self):
        run = self.fixture("retry", world=WORLD_A)
        state = training.run_status(run)
        sharing_violation = PermissionError("heartbeat replacement in progress")
        sharing_violation.winerror = 32
        for error in (FileNotFoundError(), sharing_violation):
            with self.subTest(error=error):
                with patch.object(training, "run_status", side_effect=[error, state]) as read:
                    snapshot, modified = training.read_worker_state(run)
                self.assertEqual(snapshot, state)
                self.assertEqual(modified, (run / "state.json").stat().st_mtime)
                self.assertEqual(read.call_count, 2)
        with patch.object(training, "run_status", side_effect=FileNotFoundError()) as read:
            with self.assertRaises(FileNotFoundError):
                training.read_worker_state(run)
        self.assertEqual(read.call_count, 4)

    def test_scoped_start_errors_keep_diagnostic_paths_out_of_chat(self):
        log = self.base / "long path" / "train.log"
        for error, guidance in [
            (ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle"),
             "Install the prepared Minecraft 26.3 bundle"),
            (RuntimeError(f"training worker exited during startup: {log}"),
             "Worker could not start. See the Horizon log"),
        ]:
            with self.subTest(error=error), patch.object(training.Controller, "start_studio", side_effect=error):
                with redirect_stdout(StringIO()) as chat, redirect_stderr(StringIO()) as detail:
                    self.assertEqual(training.main(["--world", WORLD_A, "start-studio", "gap", "a" * 64, "A1", "30"]), 1)
                self.assertIn(guidance, chat.getvalue())
                self.assertNotIn(str(log), chat.getvalue())
                self.assertIn(str(error), detail.getvalue())


if __name__ == "__main__":
    unittest.main()
