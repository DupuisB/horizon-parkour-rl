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


class TrainingControllerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "runs"
        self.control = self.base / "control"
        self.controller = training.Controller(self.root, self.control)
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

    def start_worker(self):
        # Real overnight launcher and lock handoff, with a bounded stand-in worker.
        worker = self.base / "worker.py"
        worker.write_text("""
from pathlib import Path
import sys
from time import monotonic, sleep
run = Path(sys.argv[2])
if sys.platform == "win32":
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import process_lock
    locks = [open(path, "r+b") for path in sys.argv[3:]]
    for lock in locks:
        process_lock.flock(lock, process_lock.LOCK_EX | process_lock.LOCK_NB)
    (run / "worker.ready").write_text("ready")
deadline = monotonic() + 4
while not (run / "stop.requested").exists() and monotonic() < deadline:
    sleep(0.02)
if (run / "stop.requested").exists():
    state = run / "stopped.tmp"
    state.write_text('{"status":"stopped","ticks":8,"seconds":1}')
    state.replace(run / "state.json")
""")
        def spawn(*args, **kwargs):
            child = subprocess.Popen(*args, **kwargs)
            self.addCleanup(child.wait, timeout=5)
            return child

        with patch.object(overnight, "__file__", str(worker)), patch.object(overnight, "subprocess") as process:
            process.Popen.side_effect = spawn
            process.DEVNULL = subprocess.DEVNULL
            message = self.controller.start("six-jump-smoke", self.hash)
        run = self.controller.latest()
        self.assertIn(training.experiment_id(run), message)
        return run

    def test_detached_lock_recovery_cooperative_stop_and_unique_runs(self):
        run = self.start_worker()
        # Recreate the controller as a new client process would.
        restarted = training.Controller(self.root, self.control)
        self.assertTrue(restarted.status()["active"])
        with self.assertRaisesRegex(ValueError, "already active"):
            restarted.start("six-jump-smoke", self.hash)
        self.assertIn("Stop requested", restarted.stop())
        self.wait(lambda: not restarted.status()["active"])
        self.assertEqual(restarted.status()["run"]["status"], "stopped")
        second = self.start_worker()
        self.assertNotEqual(run, second)
        restarted.stop()
        self.wait(lambda: not restarted.status()["active"])
        self.assertEqual(len(restarted.refresh()["index"]["runs"]), 2)

    def test_missing_active_directory_keeps_guard_until_worker_exits(self):
        run = self.start_worker()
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
            with self.assertRaisesRegex(ValueError, "Invalid exported"):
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


if __name__ == "__main__":
    unittest.main()
