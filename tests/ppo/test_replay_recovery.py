"""Bounded foreground worker tests; no game, desktop or detached console."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import ctypes
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from horizon_parkour import Resources
from horizon_parkour.ppo import TimedPPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import best_recording
import overnight_train
from best_recording import geometry_hash
from overnight import config_for, custom_config, parser_for_commands, worker
from overnight_report import read_json, read_rows, write_json
from reconcile_recordings import inspect_run
from replay_retention import ManagedRecordings


def isolated_worker(method):
    @wraps(method)
    def run(self):
        if os.environ.get("R1A_WORKER_TEST_CHILD") == "1":
            return method(self)
        # A real worker initializes Torch once. Use the base interpreter with
        # this environment's import paths to bypass the Windows venv console
        # redirector; never open a window or touch desktop focus.
        env = {**os.environ, "R1A_WORKER_TEST_CHILD": "1", "PYTHONPATH": os.pathsep.join(sys.path)}
        result = subprocess.run(
            [sys._base_executable, str(Path(__file__).resolve()), f"ReplayRecoveryTest.{method.__name__}"],
            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        print(result.stdout, end="")
    return run


@unittest.skipUnless(os.name == "nt", "native Windows PPO integration")
class ReplayRecoveryTest(unittest.TestCase):
    def prepare(self):
        # Every invocation owns its course copy, run and worker-control paths.
        temporary = TemporaryDirectory(prefix="r1a-", dir=ROOT / ".local")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        run = root / "worker-control" / "run"
        run.mkdir(parents=True)
        (run / "worker.lock").touch()
        definition = (ROOT / "fixtures/courses/diagonal-jump.json").read_bytes()
        course = root / "course-copy.json"
        course.write_bytes(definition)
        args = parser_for_commands().parse_args([
            "start", "--course-file", str(course), "--record-attempts",
            "--seconds", "60", "--steps", "6144", "--eval-samples", "2",
            "--root", str(root / "runs"),
        ])
        config = config_for(args)
        resources = os.environ["HORIZON_RESOURCES"]
        config.update(custom_config(args, definition, Resources(resources), None))
        config.update(seconds=args.seconds, steps=args.steps, resume=None, resources=resources,
                      course_sha256=sha256(definition).hexdigest(),
                      geometry_sha256=geometry_hash(json.loads(definition)))
        (run / "course.json").write_bytes(definition)
        write_json(run / "config.json", config)
        write_json(run / "state.json", {"status": "starting"})
        return run

    @isolated_worker
    def test_persistent_1175_optimization_and_cooperative_final_checkpoint(self):
        run = self.prepare()
        original = best_recording.windows_replace
        state = overnight_train.History.state
        faults = []

        def fail_replay(source, destination, backup=None):
            if destination.name == "latest-attempt.json":
                faults.append(read_json(source)["env_ticks"])
                raise ctypes.WinError(1175)
            return original(source, destination, backup)

        def stop_after_optimization(history, *args, **kwargs):
            state(history, *args, **kwargs)
            if history.trained_ticks >= 4096:
                (run / "stop.requested").touch()

        with (run / "train.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log), \
                    patch("best_recording.windows_replace", side_effect=fail_replay), \
                    patch.object(overnight_train.History, "state", stop_after_optimization):
                result = worker(run)
        final = read_json(run / "state.json")
        self.assertEqual(result, 0, (run / "train.log").read_text())
        self.assertEqual(final["status"], "stopped")
        self.assertEqual(final["reason"], "stop requested")
        self.assertEqual(final["trained_ticks"], 4096)
        self.assertEqual(len(faults), 3)
        self.assertEqual(final["replay_publication"]["winerror"], 1175)
        self.assertEqual(final["replay_publication"]["status"], "disabled")
        updates = list(read_rows(run / "training-updates.jsonl"))
        self.assertGreater(updates[-1]["trained_ticks"], faults[-1])
        self.assertGreater(updates[-1]["optimizer_steps"], updates[0]["optimizer_steps"])
        for name in ("latest-attempt.json", "latest-best.json"):
            head = read_json(run / name)
            self.assertEqual(head["episode"], 1)
            self.assertEqual(head["trace_sha256"], sha256((run / head["trace"]).read_bytes()).hexdigest())
            self.assertEqual(head, read_json(run / f"attempts/{head['id']}.json"))
        checkpoint = final["latest_checkpoint"]
        path = run / checkpoint["checkpoint"]
        self.assertEqual(checkpoint["sha256"], sha256(path.read_bytes()).hexdigest())
        with ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
        model = TimedPPO.load(path, device="cpu")
        self.assertEqual(model.num_timesteps, 4096)
        self.assertTrue(model.policy.optimizer.state)
        self.assertIn("Optional live replay publication disabled", (run / "train.log").read_text())
        print(json.dumps({"test": "Windows persistent 1175", "fault_ticks": faults,
                          "optimized_ticks": final["trained_ticks"], "status": final["status"],
                          "optimizer_steps": [row["optimizer_steps"] for row in updates],
                          "final_checkpoint_sha256": checkpoint["sha256"],
                          "replay_publication": final["replay_publication"]}))

    @isolated_worker
    def test_required_final_checkpoint_failure_is_failed_not_completed(self):
        run = self.prepare()
        original = overnight_train.atomic_replace
        state = overnight_train.History.state

        def fail_checkpoint(source, destination):
            if destination.parent.name == "checkpoints" and "000000000000" not in destination.name:
                raise ctypes.WinError(1175)
            return original(source, destination)

        def stop_after_window(history, *args, **kwargs):
            state(history, *args, **kwargs)
            if history.trained_ticks >= 2048:
                (run / "stop.requested").touch()

        with (run / "train.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log), \
                    patch("overnight_train.atomic_replace", side_effect=fail_checkpoint), \
                    patch.object(overnight_train.History, "state", stop_after_window):
                result = worker(run)
        final = read_json(run / "state.json")
        self.assertEqual(result, 1)
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["error_kind"], "required_persistence", (run / "train.log").read_text())
        self.assertIn("required checkpoint publication failed", final["error"])
        self.assertEqual(final["latest_checkpoint"]["trained_ticks"], 0)
        self.assertEqual(len(list(read_rows(run / "checkpoints.jsonl"))), 1)
        print(json.dumps({"test": "Windows required checkpoint 1175", "status": final["status"],
                          "error_kind": final["error_kind"], "trained_ticks": final["trained_ticks"]}))

    @isolated_worker
    def test_required_state_failure_is_failed_not_optional_replay(self):
        run = self.prepare()
        original = overnight_train.write_json
        faults = []

        def fail_state(path, data, **kwargs):
            if path.name == "state.json" and data.get("trained_ticks", 0) >= 2048:
                faults.append(data["trained_ticks"])
                raise ctypes.WinError(1175)
            return original(path, data, **kwargs)

        with (run / "train.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log), \
                    patch("overnight_train.write_json", side_effect=fail_state):
                result = worker(run)
        final = read_json(run / "state.json")
        self.assertEqual(faults, [2048])
        self.assertEqual(result, 1)
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["error_kind"], "worker_failure")
        self.assertIn("1175", final["error"])
        self.assertEqual(final["replay_publication"]["status"], "healthy")
        self.assertEqual(len(list(read_rows(run / "checkpoints.jsonl"))), 1)

    @isolated_worker
    def test_required_update_journal_failure_is_failed_not_optional_replay(self):
        run = self.prepare()
        original = overnight_train.History.log

        def fail_update(history, name, **row):
            if name == "training-updates":
                raise OSError("injected required training journal failure")
            return original(history, name, **row)

        with (run / "train.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log), \
                    patch.object(overnight_train.History, "log", fail_update):
                result = worker(run)
        final = read_json(run / "state.json")
        self.assertEqual(result, 1)
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["error_kind"], "worker_failure")
        self.assertIn("required training journal", final["error"])
        self.assertEqual(final["replay_publication"]["status"], "healthy")
        self.assertFalse(list(read_rows(run / "training-updates.jsonl")))

    def test_checkpoint_boundaries_reconcile_without_promoting_files(self):
        class Model:
            num_timesteps = 0

            def save(self, path):
                path.write_bytes(b"disposable checkpoint")

        for phase, expected_name, expected_status in (
            ("temporary", "checkpoints/ticks-000000000000.tmp.zip", "temporary"),
            ("journal", "checkpoints/ticks-000000000000.zip", "checkpoint_ahead_of_state"),
        ):
            with self.subTest(phase=phase):
                run = self.prepare()
                config = read_json(run / "config.json")
                publisher = ManagedRecordings(run, read_json(run / "course.json"),
                                              config["course_sha256"], config["replay_retention"],
                                              record_attempts=True)
                with ExitStack() as stack:
                    history = overnight_train.History(run, stack, monotonic(), publisher)
                    if phase == "temporary":
                        stack.enter_context(patch("overnight_train.atomic_replace", side_effect=OSError("injected")))
                    else:
                        append = history.log

                        def fail_after_append(name, **record):
                            append(name, **record)
                            raise OSError("injected after checkpoint journal append")

                        stack.enter_context(patch.object(history, "log", side_effect=fail_after_append))
                    with self.assertRaises(overnight_train.RequiredPersistenceError):
                        history.checkpoint(Model())
                    self.assertIsNone(history.latest_checkpoint)
                findings = {}
                inspect_run(run, lambda path, status, _: findings.update({path: status}))
                self.assertEqual(findings[expected_name], expected_status)

    @isolated_worker
    def test_healthy_managed_headless_smoke(self):
        run = self.prepare()
        config = read_json(run / "config.json")
        write_json(run / "config.json", {**config, "steps": 2048})
        self.assertEqual(worker(run), 0)
        state = read_json(run / "state.json")
        self.assertEqual((state["status"], state["trained_ticks"]), ("completed", 2048))
        self.assertEqual(state["replay_publication"]["status"], "healthy")
        findings = {}
        inspect_run(run, lambda path, status, _: findings.update({path: status}))
        self.assertNotIn("corrupt", findings.values())
        self.assertEqual(findings["latest-best.json"], "complete_head")
        self.assertEqual(findings["latest-attempt.json"], "complete_head")
        self.assertEqual(sum(status == "checkpoint_journaled" for status in findings.values()), 2)


if __name__ == "__main__":
    unittest.main()
