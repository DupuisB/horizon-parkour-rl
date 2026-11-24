"""Isolated native Windows process regressions; never runs PPO or Minecraft."""
import ctypes
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import horizon_training
import overnight
import process_lock
import rl_config
from overnight_report import read_json, run_status, write_json

FIXTURE = Path(__file__).with_name("windows_worker_fixture.py")

RESOLVED_PAYLOAD = {
    "schema": 1,
    "action": {"version": 7},
    "observation": {"version": 6},
    "reward": {"version": "goal_potential_v1", "coefficients": {}},
    "task": {"version": "autonomous_parkour_v1", "max_ticks": 600, "fall_below_y": 59.0},
    "termination": {"version": "scored_deadline_v1"},
    "policy": {
        "version": "sb3_ppo_full_map_v2",
        "net_arch": [128, 128],
        "n_steps": 256,
        "batch_size": 256,
        "n_epochs": 4,
        "learning_rate": 0.0003,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.015,
    },
    "training": {
        "seed": 20261107,
        "envs": 8,
        "seconds": 60,
        "steps": 16384,
        "record_attempts": True,
        "evaluation": {
            "every_ticks": 131072,
            "every_seconds": 300,
            "sampled_episodes": 3,
            "policy_seed": 61337,
            "world_seed": 92611,
        },
    },
}


@unittest.skipUnless(os.name == "nt", "native Windows process semantics")
class WindowsWorkerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="worker lifecycle ")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        subprocess.run([sys._base_executable, "-m", "venv", "--without-pip", str(self.base / "venv")],
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        self.python = self.base / "venv/Scripts/python.exe"
        site = self.base / "venv/Lib/site-packages"
        (site / "worker_test_dependency.py").write_text("VALUE = 731\n")
        stub = site / "horizon_parkour"
        stub.mkdir()
        (stub / "__init__.py").write_text("class Resources:\n    def __init__(self, path): pass\n")
        (stub / "full_map.py").write_text(
            "class FullMapBatch:\n    def __init__(self, *a, **k): pass\n    def close(self): pass\n"
        )
        self.course = self.base / "course.json"
        shutil.copyfile(ROOT / "fixtures/courses/flat-platform.json", self.course)
        self.course_sha = sha256(self.course.read_bytes()).hexdigest()
        resolved = rl_config.resolve(RESOLVED_PAYLOAD)
        self.resolved = self.base / "resolved.json"
        self.resolved.write_bytes(resolved)
        self.config_sha = sha256(resolved).hexdigest()
        write_json(self.base / "launch.json", {
            "resolved": str(self.resolved), "config_sha": self.config_sha,
            "course": str(self.course), "course_sha": self.course_sha,
        })
        self.children = []
        self.addCleanup(self.cleanup_children)
        self.controller = horizon_training.Controller(self.base / "runs", self.base / "control")

    def cleanup_children(self):
        for child in self.children:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)

    def wait(self, check):
        deadline = monotonic() + 5
        while True:
            try:
                if check():
                    return
            except (FileNotFoundError, PermissionError):
                pass
            self.assertLess(monotonic(), deadline, "worker did not respond")
            sleep(0.01)

    def retry_read(self, operation):
        deadline = monotonic() + 5
        while True:
            try:
                return operation()
            except (FileNotFoundError, PermissionError):
                self.assertLess(monotonic(), deadline, "heartbeat read did not recover")
                sleep(0.01)

    def status(self, run):
        return self.retry_read(lambda: run_status(run))

    def stop(self):
        return self.retry_read(self.controller.stop)

    def spawn(self, *args, **kwargs):
        child = subprocess.Popen(*args, **kwargs)
        self.children.append(child)
        return child

    def launch_args(self):
        return overnight.parser_for_commands().parse_args([
            "start-config", str(self.resolved), self.config_sha,
            "--root", str(self.base / "runs"), "--course-file", str(self.course),
        ])

    def start(self, spawn=None):
        with patch.object(overnight, "__file__", str(FIXTURE)), \
                patch.object(overnight.sys, "executable", str(self.python)), \
                patch.object(overnight.sys, "prefix", str(self.base / "venv")), \
                patch.object(overnight, "subprocess") as process:
            process.DEVNULL = subprocess.DEVNULL
            process.Popen.side_effect = spawn or self.spawn
            self.controller.launch(self.launch_args(), self.course_sha, "flat-platform")
        run = self.controller.latest()
        self.wait(lambda: (run / "process.json").exists())
        return run

    def assert_inactive(self, run, status):
        self.wait(lambda: not self.status(run)["active"])
        self.assertEqual(self.status(run)["status"], status)
        for path in (run / "worker.lock", self.base / "control/active.lock"):
            with path.open("r+b") as lock:
                process_lock.flock(lock, process_lock.LOCK_EX | process_lock.LOCK_NB)

    def test_real_interpreter_no_console_environment_repeated_stop_and_duplicate(self):
        for _ in range(3):
            run = self.start()
            child = self.children[-1]
            info = read_json(run / "process.json")
            ready = read_json(run / "worker.ready")
            self.assertEqual(info["pid"], child.pid)
            self.assertEqual(ready["pid"], child.pid)
            self.assertEqual(len(ready["launch_id"]), 32)
            self.assertEqual((info["console"], info["window"]), (0, 0))
            self.assertEqual(Path(info["prefix"]), self.base / "venv")
            self.assertEqual(info["dependency"], 731)
            with self.assertRaisesRegex(ValueError, "already active"):
                self.controller.launch(self.launch_args(), self.course_sha, "flat-platform")
            self.assertIn("Stop requested", self.stop())
            self.assertEqual(child.wait(timeout=5), 0)
            self.assert_inactive(run, "stopped")
            self.assertFalse(overnight.request_stop(run))

    def test_deterministic_observer_between_parent_unlock_and_child_acquire(self):
        def hold_observer(command, **kwargs):
            run = Path(command[4])
            with (run / "worker.lock").open("r+b") as observer:
                process_lock.flock(observer, process_lock.LOCK_EX | process_lock.LOCK_NB)
                child = self.spawn(command, **kwargs)
                self.wait(lambda: (run / "contended-twice").exists())
                self.assertIsNone(child.poll())
                self.assertFalse((run / "worker.ready").exists())
                self.assertFalse((self.base / "control/latest.json").exists())
            return child
        run = self.start(hold_observer)
        for _ in range(30):
            self.assertTrue(self.status(run)["active"])
        self.stop()
        self.assertEqual(self.children[-1].wait(timeout=5), 0)
        self.assert_inactive(run, "stopped")

    def test_original_one_shot_acquisition_fails_under_the_same_observer(self):
        def hold_observer(command, **kwargs):
            run = Path(command[4])
            with (run / "worker.lock").open("r+b") as observer:
                process_lock.flock(observer, process_lock.LOCK_EX | process_lock.LOCK_NB)
                child = self.spawn(command, **kwargs)
                self.assertEqual(child.wait(timeout=5), 1)
            return child
        with patch.dict(os.environ, WORKER_TEST_MODE="one-shot"):
            with self.assertRaisesRegex(RuntimeError, "exited during startup"):
                self.start(hold_observer)
        run, = (self.base / "runs").glob("run-*")
        self.assert_inactive(run, "failed")
        self.assertFalse((run / "worker.ready").exists())
        self.assertFalse((self.base / "control/latest.json").exists())

    def test_failure_and_spoofed_readiness_preserve_previous_run_and_cancel_child(self):
        prior = self.start()
        self.stop()
        self.children[-1].wait(timeout=5)
        for mode in ("fail", "spoof"):
            with patch.dict(os.environ, WORKER_TEST_MODE=mode), \
                    patch.object(overnight, "STARTUP_SECONDS", 0.5):
                with self.assertRaisesRegex(RuntimeError if mode == "fail" else TimeoutError,
                                            "startup|acknowledge"):
                    self.start()
            self.assertEqual(self.controller.latest(), prior)
            self.assertIsNotNone(self.children[-1].poll())
            failed = max((self.base / "runs").glob("run-*"))
            self.assert_inactive(failed, "failed")
            self.assertTrue((failed / "stop.requested").exists())
        recovered = self.start()
        self.stop()
        self.children[-1].wait(timeout=5)
        self.assert_inactive(recovered, "stopped")

    def test_worker_deadline_and_stop_cancel_a_contended_handoff(self):
        for cancel in (False, True):
            run = self.base / ("cancel" if cancel else "expire")
            run.mkdir()
            overnight.write_json(run / "state.json", {"status": "starting", "ticks": 0, "seconds": 0})
            with (run / "worker.lock").open("w+b") as observer:
                process_lock.flock(observer, process_lock.LOCK_EX | process_lock.LOCK_NB)
                executable, env = overnight.windows_python()
                child = self.spawn([
                    executable, str(FIXTURE), "_windows_worker", str(run), "attempt",
                    str(monotonic() + (3 if cancel else 0.3)), sys.prefix, str(run / "worker.lock"),
                ], creationflags=subprocess.CREATE_NO_WINDOW, env=env)
                self.wait(lambda: (run / "entered").exists())
                if cancel:
                    (run / "stop.requested").touch()
                self.assertEqual(child.wait(timeout=5), 1)
            self.assertFalse((run / "worker.ready").exists())
            self.assertFalse((run / "process.json").exists())
            self.assertEqual(self.status(run)["status"], "failed")
            self.assertIn("lock handoff", self.status(run)["error"])
            self.assertFalse(self.status(run)["active"])

    def test_abrupt_termination_crash_detection_and_restart(self):
        run = self.start()
        self.wait(lambda: self.status(run).get("ticks", 0) > 1)
        self.children[-1].terminate()
        self.children[-1].wait(timeout=5)
        self.assertEqual(read_json(run / "state.json")["status"], "running")
        self.assert_inactive(run, "interrupted")
        self.assertIn("No stop needed", self.stop())
        recovered = self.start()
        self.stop()
        self.children[-1].wait(timeout=5)
        self.assert_inactive(recovered, "stopped")

    def controller_exit(self, mode):
        child = self.spawn([str(self.python), str(FIXTURE), mode, str(self.base)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(child.wait(timeout=5), 0)
        run = Path(read_json(self.base / "launched.json"))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        handle = kernel.OpenProcess(0x101001, False, read_json(run / "worker.ready")["pid"])
        self.assertTrue(handle)
        try:
            first = self.status(run)["ticks"]
            self.wait(lambda: self.status(run)["ticks"] > first + 3)
            info = read_json(run / "process.json")
            self.assertEqual((info["console"], info["window"]), (0, 0))
            self.stop()
            self.assert_inactive(run, "stopped")
            self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0)
            code = ctypes.c_ulong()
            self.assertTrue(kernel.GetExitCodeProcess(handle, ctypes.byref(code)))
            self.assertEqual(code.value, 0)
        finally:
            kernel.TerminateProcess(handle, 99)
            kernel.CloseHandle(handle)

    def test_worker_survives_controller_and_venv_launcher_exit(self):
        self.controller_exit("controller")

    def test_worker_survives_enclosing_kill_on_close_job(self):
        self.controller_exit("controller-job")

    def test_restrictive_job_fails_without_publishing_ready_or_latest(self):
        child = self.spawn([str(self.python), str(FIXTURE), "controller-restrictive-job", str(self.base)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(child.wait(timeout=5), 1)
        self.assertEqual(read_json(self.base / "launch-error.json")["winerror"], 5)
        self.assertFalse((self.base / "control/latest.json").exists())
        run, = (self.base / "runs").glob("run-*")
        self.assertFalse((run / "worker.ready").exists())
        self.assert_inactive(run, "failed")


if __name__ == "__main__":
    unittest.main()
