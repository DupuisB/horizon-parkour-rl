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

    def test_eval_cache_reuses_resources_and_reloads_modified_checkpoints(self):
        checkpoint = self.base / "policy.pt"
        checkpoint.write_bytes(b"v1")
        loaded_models = []

        class FakeJointPolicy:
            @staticmethod
            def load(path):
                token = (path, path.read_bytes())
                loaded_models.append(token)
                return token

        class FakePolicyModule:
            JointPolicy = FakeJointPolicy

        cache = training.EvalCache()
        cache.policy_module = FakePolicyModule()
        first = cache.get_model(checkpoint)
        second = cache.get_model(checkpoint)
        self.assertIs(first, second)
        self.assertEqual(len(loaded_models), 1)

        checkpoint.write_bytes(b"v2-updated")
        third = cache.get_model(checkpoint)
        self.assertNotEqual(first, third)
        self.assertEqual(len(loaded_models), 2)

        resources_calls = []

        def fake_resources(path):
            resources_calls.append(path)
            return ("resources", path)

        with patch("horizon_parkour.Resources", side_effect=fake_resources):
            res_a = cache.get_resources(str(self.base))
            res_b = cache.get_resources(str(self.base / "."))
            other_dir = self.base / "other"
            other_dir.mkdir()
            res_c = cache.get_resources(str(other_dir))
        self.assertIs(res_a, res_b)
        self.assertNotEqual(res_a, res_c)
        self.assertEqual(len(resources_calls), 2)

    def test_eval_frozen_publishes_single_selected_ghost_and_uses_cache(self):
        target = {"x": 0, "y": 63, "z": 1}
        export_root, _, digest = self.studio_export(targets=[target], world=WORLD_A)
        checkpoint = self.base / "voxel.pt"
        checkpoint.write_bytes(b"weights")
        replays = self.base / "replays"
        published = []
        model_loads = []

        class FakeBatch:
            stage_count = 2

            def close(self):
                pass

        class FakeJointPolicy:
            @staticmethod
            def load(path):
                model_loads.append(path)
                return "fake-model"

        def make_mp(success):
            class FakeMp:
                LAYOUTS = ("voxel",)
                JointPolicy = FakeJointPolicy

                @staticmethod
                def batch_for(data, slots, resources, layout, record=False):
                    return FakeBatch()

                @staticmethod
                def evaluate(model, batch, samples, seed, *, on_episode=None):
                    print("stray diagnostic stdout")
                    rows = [
                        {"mode": "greedy", "status": "fell", "landings": 1, "ticks": 12},
                        {
                            "mode": "sampled",
                            "status": "success" if success else "fell",
                            "landings": 2 if success else 1,
                            "ticks": 20,
                        },
                    ]
                    if on_episode is not None:
                        for row in rows:
                            on_episode(row, [{"tick": 0}])
                    return rows, rows[1], [{"tick": 0}]

                @staticmethod
                def replay_name(label, name, role):
                    return f"{label}-{name}-{role}"

                @staticmethod
                def publish_ghost(root, replay, *args, **kwargs):
                    published.append((root, replay))

            return FakeMp

        cache = training.EvalCache()
        cache.resources_path = str(self.base.resolve())
        cache.resources = "cached-resources"
        own = training.Controller(self.root, self.control, WORLD_A)

        with patch.dict(
            os.environ,
            PARKOUR_EXPORT_DIR=str(export_root),
            PARKOUR_REPLAY_DIR=str(replays),
            PARKOUR_EVAL3_CHECKPOINT=str(checkpoint),
        ):
            cache.policy_module = make_mp(success=True)
            with redirect_stdout(StringIO()):
                first = own.eval_frozen("voxel", "flat-platform", digest, "sample", 4, cache=cache)
            self.assertEqual(len(published), 1)
            self.assertTrue(first["replay"].endswith("-first-finish"))
            self.assertIn("sampled 1/4", first["message"])

            cache.policy_module = make_mp(success=False)
            with redirect_stdout(StringIO()):
                second = own.eval_frozen("voxel", "flat-platform", digest, "greedy", 0, cache=cache)
            self.assertEqual(len(published), 2)
            self.assertTrue(second["replay"].endswith("-best"))
            self.assertIn("[greedy]: 0/1 (1/2)", second["message"])
            self.assertEqual(len(model_loads), 1)

    def test_eval_server_handles_sequential_requests_errors_and_stdout_isolation(self):
        requests = [
            "not json\n",
            json.dumps({"world": WORLD_A, "selection": "voxel", "name": "gap", "sha256": "a" * 64,
                        "mode": "greedy", "samples": True}) + "\n",
            json.dumps({"world": WORLD_A, "selection": "voxel", "name": "gap", "sha256": "a" * 64,
                        "mode": "greedy", "samples": 0}) + "\n",
            json.dumps({"world": WORLD_A, "selection": "voxel", "name": "gap", "sha256": "a" * 64,
                        "mode": "greedy", "samples": 0}) + "\n",
            json.dumps({"world": WORLD_A, "selection": "voxel", "name": "gap", "sha256": "a" * 64,
                        "mode": "greedy", "samples": 0}) + "\n",
        ]
        side_effects = [
            training.ChatError("Export gap first."),
            RuntimeError(r"C:\secret\trace.pt failed"),
            {"replay": "eval-greedy-123-best", "message": "Evaluation on gap [greedy]: 1/1 in 0.2s -> eval-greedy-123-best"},
        ]

        def fake_eval(self, selection, name, expected_hash, mode, samples, *, cache=None):
            print("noisy library print")
            outcome = side_effects.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        protocol_out = StringIO()
        stderr_out = StringIO()
        with (
            patch.object(training.Controller, "eval_frozen", fake_eval),
            redirect_stderr(stderr_out),
            redirect_stdout(stderr_out),
        ):
            training.run_eval_server(StringIO("".join(requests)), protocol_out)

        responses = [json.loads(line) for line in protocol_out.getvalue().splitlines()]
        self.assertEqual(len(responses), 5)
        self.assertFalse(responses[0]["ok"])
        self.assertFalse(responses[1]["ok"])
        self.assertEqual(responses[2], {"ok": False, "error": "Export gap first."})
        self.assertEqual(responses[3], {"ok": False, "error": "Evaluation failed. See the Horizon log for details."})
        self.assertNotIn("secret", responses[3]["error"])
        self.assertEqual(responses[4]["ok"], True)
        self.assertEqual(responses[4]["replay"], "eval-greedy-123-best")
        self.assertIn("noisy library print", stderr_out.getvalue())

    def test_eval_server_subprocess_isolates_protocol_stdout_and_exits_on_eof(self):
        env = {
            **os.environ,
            "PARKOUR_TRAIN_DIR": str(self.root),
            "PARKOUR_TRAIN_CONTROL": str(self.control),
            "PARKOUR_EXPORT_DIR": str(self.base / "exports"),
        }
        proc = subprocess.Popen(
            [sys.executable, str(training.ROOT / "scripts/horizon_training.py"), "eval-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            req = json.dumps({
                "world": WORLD_A,
                "selection": "invalid",
                "name": "missing",
                "sha256": "a" * 64,
                "mode": "greedy",
                "samples": 0,
            })
            proc.stdin.write(req + "\n")
            proc.stdin.flush()
            first_line = proc.stdout.readline()
            parsed = json.loads(first_line)
            self.assertFalse(parsed["ok"])
            self.assertIn("Export missing", parsed["error"])
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=10), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()

    def test_evaluation_model_auto_detects_layout_and_lists_discovered_checkpoints(self):
        import torch

        models_dir = self.base / "artifacts" / "models"
        models_dir.mkdir(parents=True)
        voxel_pt = models_dir / "custom_voxel.pt"
        runway_pt = self.base / "artifacts" / "exp1" / "final" / "actor.pt"
        runway_pt.parent.mkdir(parents=True)
        ignored_pt = runway_pt.parent / "resume.pt"
        torch.save({"observation_width": 1575, "voxel_encoder": "deep", "state": {}}, voxel_pt)
        torch.save({"observation_width": 197, "state": {}}, runway_pt)
        torch.save({"resume": True}, ignored_pt)

        self.assertEqual(training.evaluation_model(str(voxel_pt)), (voxel_pt.resolve(), "voxel"))
        self.assertEqual(training.evaluation_model(str(runway_pt)), (runway_pt.resolve(), "clearance_3d_runway"))

        discovered = training.discover_evaluation_models(self.base / "artifacts")
        discovered_paths = {Path(item["path"]).resolve(): item for item in discovered}
        self.assertIn(voxel_pt.resolve(), discovered_paths)
        self.assertEqual(discovered_paths[voxel_pt.resolve()]["layout"], "voxel")
        self.assertIn(runway_pt.resolve(), discovered_paths)
        self.assertEqual(discovered_paths[runway_pt.resolve()]["layout"], "clearance_3d_runway")
        self.assertNotIn(ignored_pt.resolve(), discovered_paths)

        protocol_out = StringIO()
        with patch.object(training, "discover_evaluation_models", return_value=[
            {"id": "diverse-voxel", "label": "Diverse Voxel 10k (Final)", "path": "a.pt", "layout": "voxel"}
        ]):
            training.run_eval_server(StringIO(json.dumps({"action": "list-models"}) + "\n"), protocol_out)
        response = json.loads(protocol_out.getvalue().strip())
        self.assertTrue(response["ok"])
        self.assertEqual(response["models"][0]["id"], "diverse-voxel")


if __name__ == "__main__":
    unittest.main()
