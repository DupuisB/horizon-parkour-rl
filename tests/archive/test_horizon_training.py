from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import horizon_training as training
import overnight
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
        self.hash = json.loads(training.PRESETS.read_text())["six-jump-smoke"]["sha256"]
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

    def start_worker(self, controller=None, *, custom=False, studio=None):
        # Real overnight launcher and lock handoff, with a bounded stand-in worker.
        worker = self.base / "worker.py"
        worker.write_text("""
from pathlib import Path
import sys
from time import monotonic, sleep
sys.path.insert(0, str(Path.cwd() / "scripts"))
import overnight
import os
import rl_config

def stand_in(run, *fds):
    if rl_config.LAUNCH_IDENTITY in os.environ:
        config = overnight.read_json(run / "config.json")
        rl_config.read_run(run, config, launched=os.environ[rl_config.LAUNCH_IDENTITY])
        assert rl_config.settings_identity(config) == os.environ[rl_config.LAUNCH_SETTINGS]
    deadline = monotonic() + 20
    while not (run / "stop.requested").exists() and monotonic() < deadline:
        sleep(0.02)
    if (run / "stop.requested").exists():
        overnight.write_json(run / "state.json", {"status":"stopped","ticks":8,"seconds":1})
    for fd in fds:
        os.close(fd)
    return 0

overnight.worker = stand_in
sys.exit(overnight.main())
""")
        def spawn(*args, **kwargs):
            child = subprocess.Popen(*args, **kwargs)
            def stop_fixture():
                if child.poll() is None:
                    (Path(args[0][4]) / "stop.requested").touch()
                    child.wait(timeout=5)
            self.addCleanup(stop_fixture)
            return child

        with patch.object(overnight, "__file__", str(worker)), patch.object(overnight, "subprocess") as process:
            process.Popen.side_effect = spawn
            process.DEVNULL = subprocess.DEVNULL
            controller = controller or self.controller
            try:
                if studio is not None:
                    message = controller.start_studio(*studio)
                elif custom:
                    message = controller.start_custom("six-jump", self.hash)
                else:
                    message = controller.start("six-jump-smoke", self.hash)
            except RuntimeError as error:
                log = max(self.root.glob("run-*/train.log"), default=None)
                if log is not None:
                    error.add_note(log.read_text(errors="replace"))
                raise
        run = self.controller.latest()
        self.assertIn(training.experiment_id(run), message)
        return run, message

    def studio_export(self, *, targets):
        course = json.loads((training.ROOT / "fixtures/courses/flat-platform.json").read_bytes())
        if targets is not None:
            course["route"] = {"version": 1, "targets": targets}
        root = self.base / "exports"
        export = root / WORLD_A / "flat-platform.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        training.write_json(export, course)
        return root, export, overnight.sha256(export.read_bytes()).hexdigest()

    def test_studio_profiles_resolve_all_components_and_keep_original_settings(self):
        from horizon_parkour import Resources

        resources = Resources(self.resources)
        _, export, _ = self.studio_export(targets=[{"x": 0, "y": 63, "z": 1}])
        for name, profile in studio_config.profiles().items():
            with self.subTest(name=name):
                named = name == "managed_named_route"
                seconds, steps, eval_every = (60, 262144, 16384) if named else (30, 1048576, 131072)
                output = self.base / f"{name}.json"
                identity = studio_config.resolve(
                    profile, output, seconds=seconds, steps=steps, eval_every=eval_every,
                    eval_samples=3, fall_below_y=None if named else 59.0,
                )
                resolved = rl_config.load(output.read_bytes(), identity)
                self.assertEqual(studio_config.components(resolved),
                                 {key: profile[key] for key in studio_config.components(resolved)})
                self.assertEqual(resolved["policy"]["gamma"], 0.995)
                self.assertEqual(resolved["training"]["seconds"], seconds)
                self.assertEqual(resolved["training"]["steps"], steps)
                if profile["action"] != 7:
                    old = overnight.parser_for_commands().parse_args([
                        "start", "--record-attempts", "--eval-every", str(eval_every), "--eval-samples", "3",
                        "--custom-profile", "six-jump-route" if profile["requires_route"] else "m9a",
                    ])
                    expected = overnight.config_for(old)
                    if not named:
                        expected.update(overnight.custom_config(old, export.read_bytes(), resources, "flat-platform"))
                    projection = rl_config.projection(resolved)
                    for key in ("ppo", "episode", "reward", "evaluation", "envs", "seed", "record_attempts"):
                        self.assertEqual(projection[key], expected[key])

    def test_studio_launch_archives_effective_versions_and_preserves_save_worker_lock(self):
        target = {"x": 0, "y": 63, "z": 1}
        root, _, digest = self.studio_export(targets=[target])
        own = training.Controller(self.root, self.control, WORLD_A)
        other = training.Controller(self.root, self.control, WORLD_B)
        with patch.dict(os.environ, HORIZON_RESOURCES=str(self.resources), PARKOUR_EXPORT_DIR=str(root)):
            for selected in ("G1", "A1"):
                with self.subTest(selected=selected):
                    run, message = self.start_worker(own, studio=("flat-platform", digest, selected, 30))
                    self.assertIn(selected, message)
                    status = own.status()
                    self.assertTrue(status["active"])
                    config = training.read_json(run / "config.json")
                    payload = rl_config.read_run(run, config)
                    self.assertEqual(payload["task"]["fall_below_y"], 59.0)
                    self.assertEqual(own.bound_world(run), WORLD_A)
                    self.assertIsNone(other.status()["run"])
                    for expected in ("Action v7", "Observation v6", "scored_deadline_v1",
                                     "sb3_ppo_full_map_v2", "30 seconds", "600 ticks", digest,
                                     config[rl_config.IDENTITY], payload["task"]["version"],
                                     payload["reward"]["version"]):
                        self.assertIn(expected, status["profile"])
                    with self.assertRaisesRegex(ValueError, "already active"):
                        other.start("six-jump-smoke", self.hash)
                    self.assertIn("No stop sent", other.stop())
                    self.assertIn("Stop requested", own.stop())
                    self.wait(lambda: not own.status()["active"])
                    self.assertEqual(own.status()["run"]["status"], "stopped")
                    # A stale or tampered projection never becomes a new effective profile.
                    config["observation_version"] = 4
                    training.write_json(run / "config.json", config)
                    with redirect_stderr(StringIO()):
                        self.assertIn("configuration unavailable", own.status()["profile"])

    def test_studio_rejects_unknown_incompatible_and_invalid_export_before_spawn(self):
        target = {"x": 0, "y": 63, "z": 1}
        root, _, digest = self.studio_export(targets=None)
        own = training.Controller(self.root, self.control, WORLD_A)
        with (patch.dict(os.environ, HORIZON_RESOURCES=str(self.resources), PARKOUR_EXPORT_DIR=str(root)),
              patch.object(overnight, "subprocess") as worker):
            for config, course_hash, expected in (
                ("../G1.yaml", digest, "Unknown Studio"),
                ("G1", digest, "needs valid authored"),
                ("A1", "0" * 64, "export changed"),
                ("managed_named_route", digest, "requires the built-in"),
            ):
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, expected):
                    own.start_studio("flat-platform", course_hash, config, 30)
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
        run, _ = self.start_worker()
        # Recreate the controller as a new client process would.
        restarted = training.Controller(self.root, self.control)
        self.assertTrue(restarted.status()["active"])
        with self.assertRaisesRegex(ValueError, "already active"):
            restarted.start("six-jump-smoke", self.hash)
        self.assertIn("Stop requested", restarted.stop())
        self.wait(lambda: not restarted.status()["active"])
        self.assertEqual(restarted.status()["run"]["status"], "stopped")
        second, _ = self.start_worker()
        self.assertNotEqual(run, second)
        restarted.stop()
        self.wait(lambda: not restarted.status()["active"])
        self.assertEqual(len(restarted.refresh()["index"]["runs"]), 2)

    def test_missing_active_directory_keeps_guard_until_worker_exits(self):
        run, _ = self.start_worker()
        moved = self.base / "moved"
        if os.name == "nt":
            # NTFS refuses a rename while a lock handle pins a file below it.
            with self.assertRaises(PermissionError):
                run.rename(moved)
            with self.assertRaisesRegex(ValueError, "already active"):
                self.controller.start("six-jump-smoke", self.hash)
            self.controller.stop()
            self.wait(lambda: not self.controller.status()["active"])
            return
        run.rename(moved)
        try:
            with self.assertRaisesRegex(ValueError, "directory is missing"):
                self.controller.stop()
            with self.assertRaisesRegex(ValueError, "already active"):
                self.controller.start("six-jump-smoke", self.hash)
        finally:
            moved.rename(run)
        self.controller.stop()
        self.wait(lambda: not self.controller.status()["active"])
        self.assertIn(self.controller.status()["run"]["status"], {"stopped", "interrupted"})

    def test_interrupted_worker_and_stale_metadata_are_safe(self):
        run = self.root / "run-20261107T053840.721748Z-example"
        run.mkdir(parents=True)
        self.control.mkdir()
        (self.control / "latest.json").write_text(json.dumps(run.name))
        (run / "worker.lock").touch()
        (run / "state.json").write_text('{"status":"running","ticks":24,"seconds":12}')
        (run / "config.json").write_text('{"schema":1,"course_id":"six-jump"}')
        shutil.copyfile(training.ROOT / "fixtures/courses/six-jump.json", run / "course.json")
        self.assertEqual(self.controller.status()["run"]["status"], "interrupted")
        self.assertIn("No stop needed", self.controller.stop())
        self.assertFalse((run / "stop.requested").exists())
        (self.control / "latest.json").write_text('"../outside"')
        with self.assertRaisesRegex(ValueError, "Invalid local training metadata"):
            self.controller.stop()

    def test_rejects_unknown_preset_and_wrong_course_fingerprint(self):
        for name, digest in (("../six-jump", self.hash), ("six-jump-smoke", "bad")):
            with self.assertRaisesRegex(ValueError, "Unknown or incompatible"):
                self.controller.start(name, digest)
        self.assertFalse(self.root.exists())

    def test_custom_start_rejects_unsafe_paths_links_and_changed_bytes(self):
        (self.base / "safe.json").write_text("{}")
        (self.base / "link.json").symlink_to(self.base / "safe.json")
        (self.base / "hard.json").hardlink_to(self.base / "safe.json")
        with patch.dict(os.environ, PARKOUR_EXPORT_DIR=str(self.base)):
            with self.assertRaisesRegex(ValueError, "Invalid export"):
                self.controller.start_custom("../safe", self.hash)
            with self.assertRaises(OSError):
                self.controller.start_custom("link", self.hash)
            with self.assertRaisesRegex(ValueError, "regular M1 course"):
                self.controller.start_custom("hard", self.hash)
            (self.base / "hard.json").unlink()
            with self.assertRaisesRegex(ValueError, "changed after verification"):
                self.controller.start_custom("safe", self.hash)
        self.assertFalse(self.root.exists())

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
                  "course_sha256": overnight.sha256((run / "course.json").read_bytes()).hexdigest()}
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

    def test_new_save_does_not_inherit_a_legacy_run_or_its_metrics(self):
        legacy = self.fixture("legacy")
        scoped = training.Controller(self.root, self.control, WORLD_A)
        status = scoped.status()
        self.assertIsNone(status["run"])
        self.assertIn("no save association", status["background"])
        self.assertIn("No stop sent", scoped.stop())
        self.assertFalse((legacy / "stop.requested").exists())
        self.assertEqual(self.controller.status()["run"]["env_ticks"], 400)
        self.assertEqual(len(scoped.refresh()["index"]["runs"]), 1)

    def test_reopening_same_save_ignores_other_saves_latest_run(self):
        a = self.fixture("a", world=WORLD_A, course_id="course-a")
        b = self.fixture("b", world=WORLD_B, course_id="course-b", state="failed")
        first = training.Controller(self.root, self.control, WORLD_A)
        reopened = training.Controller(self.root, self.control, WORLD_A)
        second = training.Controller(self.root, self.control, WORLD_B)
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

    def test_scoped_stop_targets_only_its_own_active_worker_and_reports_staleness(self):
        a = training.Controller(self.root, self.control, WORLD_A)
        b = training.Controller(self.root, self.control, WORLD_B)
        run, _ = self.start_worker(a)
        self.assertIn("belongs to another save", b.status()["background"])
        self.assertIsNone(b.status()["run"])
        self.assertIn("No stop sent", b.stop())
        self.assertFalse((run / "stop.requested").exists())
        with patch.object(training, "time", return_value=(run / "state.json").stat().st_mtime + 11):
            self.assertTrue(a.status()["stale"])
        reopened = training.Controller(self.root, self.control, WORLD_A)
        self.assertIn(training.experiment_id(run), reopened.stop())
        self.wait(lambda: not reopened.status()["active"])
        self.assertEqual(reopened.status()["run"]["status"], "stopped")
        other, _ = self.start_worker(b)
        self.assertEqual(reopened.status()["run"]["id"], training.experiment_id(run))
        self.assertIn("belongs to another save", reopened.stop())
        self.assertFalse((other / "stop.requested").exists())
        self.assertIn(training.experiment_id(other), b.stop())
        self.wait(lambda: not b.status()["active"])

    def test_same_export_name_in_two_saves_resolves_to_different_bytes(self):
        a = training.Controller(self.root, self.control, WORLD_A)
        b = training.Controller(self.root, self.control, WORLD_B)
        with patch.dict(os.environ, PARKOUR_EXPORT_DIR=str(self.base)):
            for controller, data in [(a, b"course in A"), (b, b"course in B")]:
                export = self.base / controller.world_id / "gap.json"
                export.parent.mkdir()
                export.write_bytes(data)
                with patch.object(controller, "launch", side_effect=lambda args, *_: args.course_file.read_bytes()):
                    self.assertEqual(controller.start_custom("gap", self.hash), data)
            with self.assertRaisesRegex(training.ChatError, "Export missing in this save"):
                b.start_custom("missing", self.hash)

    def test_custom_start_and_status_report_effective_m9a_from_frozen_config(self):
        if not (self.resources / "horizon-resources.json").is_file():
            self.skipTest("prepared HORIZON_RESOURCES needed for native course validation")
        controller = training.Controller(self.root, self.control, WORLD_A)
        exports = self.base / "courses"
        (exports / WORLD_A).mkdir(parents=True)
        shutil.copyfile(training.ROOT / "fixtures/courses/six-jump.json", exports / WORLD_A / "six-jump.json")
        with patch.dict(os.environ, PARKOUR_EXPORT_DIR=str(exports), HORIZON_RESOURCES=str(self.resources)):
            run, message = self.start_worker(controller, custom=True)
        config = training.read_json(run / "config.json")
        self.assertEqual(config["action_version"], 5)
        self.assertEqual(config["observation_version"], 4)
        self.assertEqual(config["reward_version"], "m1_goal_distance_v4")
        self.assertEqual(config["reward"]["away"], 0.0)
        profile = "M9a | Action v5 | Observation v4\nReward m1_goal_distance_v4"
        self.assertIn("six-jump", message)
        self.assertIn(profile, message)
        self.assertEqual(controller.status()["profile"], profile)
        controller.stop()
        self.wait(lambda: not controller.status()["active"])

    def test_studio_status_retries_a_transient_heartbeat_replacement(self):
        run = self.fixture("retry", world=WORLD_A)
        state = training.run_status(run)
        with patch.object(training, "run_status", side_effect=[FileNotFoundError(), state]) as read:
            snapshot, modified = training.read_worker_state(run)
        self.assertEqual(snapshot, state)
        self.assertEqual(modified, (run / "state.json").stat().st_mtime)
        self.assertEqual(read.call_count, 2)
        with patch.object(training, "run_status", side_effect=FileNotFoundError()) as read:
            with self.assertRaises(FileNotFoundError):
                training.read_worker_state(run)
        self.assertEqual(read.call_count, 4)

    def test_studio_duration_uses_scoped_controller_and_keeps_m9a_default(self):
        exports = self.base / "courses"
        directory = exports / WORLD_A
        directory.mkdir(parents=True)
        (directory / "gap.json").write_text("stub course")
        with patch.dict(os.environ, PARKOUR_EXPORT_DIR=str(exports)):
            with patch.object(training.Controller, "launch", autospec=True, return_value="started") as launch:
                with redirect_stdout(StringIO()):
                    self.assertEqual(training.main([
                        "--world", WORLD_A, "start-custom", "gap", self.hash, "m9a", "30",
                    ]), 0)
                controller, args, digest, *_ = launch.call_args.args
                self.assertEqual(controller.world_id, WORLD_A)
                self.assertEqual(args.seconds, 30)
                self.assertEqual(args.custom_profile, "m9a")
                self.assertEqual(args.steps, 1048576)
                self.assertEqual(digest, self.hash)
                with redirect_stdout(StringIO()) as response, redirect_stderr(StringIO()):
                    self.assertEqual(training.main([
                        "--world", WORLD_A, "start-custom", "gap", self.hash, "m9a", "601",
                    ]), 1)
                self.assertIn("15 to 600 seconds", response.getvalue())
                self.assertEqual(launch.call_count, 1)

    def test_scoped_start_errors_keep_diagnostic_paths_out_of_chat(self):
        log = self.base / "long path" / "train.log"
        for error, guidance in [
            (ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle"),
             "Install the prepared Minecraft 26.3 bundle"),
            (RuntimeError(f"training worker exited during startup: {log}"),
             "Worker could not start. See the Horizon log"),
        ]:
            with self.subTest(error=error), patch.object(training.Controller, "start", side_effect=error):
                with redirect_stdout(StringIO()) as chat, redirect_stderr(StringIO()) as detail:
                    self.assertEqual(training.main(["--world", WORLD_A, "start", "six-jump-smoke", self.hash]), 1)
                self.assertIn(guidance, chat.getvalue())
                self.assertNotIn(str(log), chat.getvalue())
                self.assertIn(str(error), detail.getvalue())


if __name__ == "__main__":
    unittest.main()
