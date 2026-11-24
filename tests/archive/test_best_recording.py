import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from hashlib import sha256

from best_recording import (BestRecording, OptionalReplayPublication, ReplayConflict,
                            geometry_hash, replace_head)
from overnight_report import write_json
from safe_files import open_shared_read


class BestRecordingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        (self.run / "replays").mkdir()
        self.course = json.loads((ROOT / "fixtures/courses/diagonal-jump.json").read_text())
        self.publisher = BestRecording(self.run, self.course, "test-course-fingerprint")
        self.manifest = self.run / "latest-best.json"

    def publish(self, n, *, terminal="fell", best=True):
        row = {"id": f"train-{n:08}", "stream": "training", "ticks": 1, "status": "fell",
               "route_progress": 0.25, "reward": -0.175, "env_ticks": n * 8}
        spawn = self.course["spawn"]
        trace = {"course": self.course["id"], "action_version": 7, "frames": [
            {"tick": 0, "status": "running", "position": spawn["position"], "yaw": spawn["yaw"],
             "heading": None, "action": None, "crouch": None},
            {"tick": 1, "status": terminal, "position": spawn["position"], "yaw": spawn["yaw"],
             "heading": 3, "action": [0, 0, 0, 0], "crouch": False},
        ]}

        self.publisher.publish(n, row, trace, best=best)

    def check_manifest(self):
        manifest = json.loads(self.manifest.read_text())
        trace = (self.run / manifest["trace"]).read_bytes()
        self.assertEqual(manifest["trace_sha256"], sha256(trace).hexdigest())
        self.assertEqual(json.loads(trace)["frames"][-1]["status"], manifest["outcome"])
        return manifest

    def test_atomic_replacement_and_immutable_recordings(self):
        self.publish(1)
        original = self.check_manifest()
        ready, release = Event(), Event()
        failures = []

        def delayed(path, data, **kwargs):
            if path.name == "train-00000002.json":
                ready.set()
                if not release.wait(5):
                    raise RuntimeError("test reader failed to release the writer")
            write_json(path, data, **kwargs)

        def writer():
            try:
                with patch("best_recording.write_json", side_effect=delayed):
                    self.publish(2)
            except Exception as error:
                failures.append(error)

        thread = Thread(target=writer)
        with open_shared_read(self.manifest) as old_manifest:
            thread.start()
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(self.check_manifest(), original)
                self.assertFalse((self.run / "replays/train-00000002.json").exists())
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertFalse(failures)
            self.assertEqual(json.load(old_manifest), original)
        self.assertEqual(self.check_manifest()["episode"], 2)
        self.assertEqual(sha256((self.run / original["trace"]).read_bytes()).hexdigest(),
                         original["trace_sha256"])

    def test_incomplete_invalid_and_failed_publication_keep_previous_best(self):
        self.publish(1)
        original = self.check_manifest()
        with self.assertRaisesRegex(ValueError, "invalid completed"):
            self.publish(2, terminal="running")
        self.publish(1)  # Retrying a completed transaction is also idempotent.
        self.assertEqual(self.check_manifest(), original)
        def fail_manifest(path, data, **kwargs):
            if path == self.manifest:
                raise OSError("manifest unavailable")
            write_json(path, data, **kwargs)

        with patch("best_recording.write_json", side_effect=fail_manifest):
            with self.assertRaises(OSError):
                self.publish(3)
        self.assertEqual(self.check_manifest(), original)
        # Identical orphaned bytes are verified and adopted on retry.
        self.publish(3)
        self.assertEqual(self.check_manifest()["episode"], 3)

    def test_geometry_hash_ignores_block_order_and_spawn(self):
        expected = "ba6927f1d0b972d7365a424481c0865ad7d7c612d9098cca5bbae858e9864a77"
        self.assertEqual(geometry_hash(self.course), expected)
        self.course["blocks"].reverse()
        self.course["spawn"]["yaw"] = 170.0
        self.assertEqual(geometry_hash(self.course), expected)
        self.course["blocks"][0]["id"] = "minecraft:stone"
        self.assertNotEqual(geometry_hash(self.course), expected)

    def record_all(self):
        self.publisher = BestRecording(self.run, self.course, "test-course-fingerprint", record_attempts=True)
        self.publish(1)

    def check_heads(self, latest, best):
        for name, episode in (("latest-attempt.json", latest), ("latest-best.json", best)):
            head = json.loads((self.run / name).read_bytes())
            self.assertEqual(head["episode"], episode)
            trace = self.run / head["trace"]
            self.assertEqual(head["trace_sha256"], sha256(trace.read_bytes()).hexdigest())
            self.assertEqual(head, json.loads((self.run / f"attempts/{head['id']}.json").read_bytes()))
            self.assertEqual(trace.stat().st_nlink, 1)

    @staticmethod
    def windows_error(code):
        if os.name == "nt":
            import ctypes
            return ctypes.WinError(code)
        error = OSError(f"injected WinError {code}")
        error.winerror = code
        return error

    def test_transient_windows_head_errors_recover(self):
        self.record_all()
        for n, code in ((2, 1175), (3, 32), (4, 33), (5, 2), (6, 5)):
            with self.subTest(winerror=code):
                guard = OptionalReplayPublication()
                calls = []

                def replace(source, destination):
                    calls.append(destination)
                    if len(calls) == 1:
                        raise self.windows_error(code)
                    replace_head(source, destination)

                with patch("best_recording.replace_head", side_effect=replace):
                    self.assertTrue(guard.run(lambda: self.publish(n), n))
                self.assertEqual(guard.diagnostics["retries"], 1)
                self.check_heads(n, n)

    def test_persistent_1175_preserves_heads_and_has_bounded_retries(self):
        self.record_all()
        guard = OptionalReplayPublication()
        with patch("best_recording.replace_head", side_effect=self.windows_error(1175)) as replace:
            self.assertFalse(guard.run(lambda: self.publish(2), 2))
            self.assertFalse(guard.run(lambda: self.publish(3), 3))
        self.assertEqual(replace.call_count, 3)
        self.assertEqual(guard.diagnostics["status"], "disabled")
        self.check_heads(1, 1)
        self.assertEqual(len(list((self.run / "replays").iterdir())), 2)
        # Manual retry after availability returns completes the same transaction.
        self.publish(2)
        self.check_heads(2, 2)
        self.assertEqual(len(list((self.run / "attempts").iterdir())), 2)
        self.assertEqual(len(list(self.run.iterdir())), 4)

    def test_partial_transaction_retries_after_each_commit(self):
        self.record_all()
        for n, stage in ((2, "replays"), (3, "attempts"), (4, "latest-attempt.json")):
            with self.subTest(stage=stage):
                fired = False

                def fail_after(path, data, **kwargs):
                    nonlocal fired
                    write_json(path, data, **kwargs)
                    if not fired and (path.parent.name == stage or path.name == stage):
                        fired = True
                        raise self.windows_error(1175)

                with patch("best_recording.write_json", side_effect=fail_after):
                    with self.assertRaises(OSError):
                        self.publish(n)
                self.check_heads(n if stage == "latest-attempt.json" else n - 1, n - 1)
                self.publish(n)
                self.check_heads(n, n)
                self.assertEqual(len(list((self.run / "replays").iterdir())), n)
                self.assertEqual(len(list((self.run / "attempts").iterdir())), n)

    def test_conflicting_immutable_bytes_are_never_adopted(self):
        self.record_all()
        for stage in ("replays", "attempts"):
            with self.subTest(stage=stage):
                path = self.run / stage / "train-00000002.json"
                if stage == "attempts":
                    with patch("best_recording.replace_head", side_effect=self.windows_error(1175)):
                        with self.assertRaises(OSError):
                            self.publish(2)
                path.write_bytes(b"corrupt immutable bytes\n")
                with self.assertRaises(ReplayConflict):
                    self.publish(2)
                self.assertEqual(path.read_bytes(), b"corrupt immutable bytes\n")
                self.check_heads(1, 1)
                path.unlink()

    def test_unknown_and_partial_replace_errors_are_not_retried(self):
        for code in (112, 1176, 1177, 87):
            guard = OptionalReplayPublication()
            with patch("best_recording.replace_head", side_effect=self.windows_error(code)) as replace:
                self.assertFalse(guard.run(lambda: replace(None, None), 1))
                self.assertEqual(replace.call_count, 1)

    def test_programming_errors_are_not_optional_io(self):
        with self.assertRaisesRegex(ValueError, "invalid"):
            OptionalReplayPublication().run(lambda: self.publish(1, terminal="running"), 1)

    def test_existing_multiple_link_record_is_not_adopted(self):
        self.record_all()
        with patch("best_recording.replace_head", side_effect=self.windows_error(1175)):
            with self.assertRaises(OSError):
                self.publish(2)
        path = self.run / "replays/train-00000002.json"
        extra = self.run / "extra-link"
        os.link(path, extra)
        with self.assertRaisesRegex(ReplayConflict, "multiple links"):
            self.publish(2)
        self.check_heads(1, 1)
        extra.unlink()
        self.publish(2)
        self.check_heads(2, 2)

    @unittest.skipUnless(os.name == "nt", "Windows replacement contract")
    def test_partial_windows_replace_states_preserve_previous_heads(self):
        self.record_all()
        for code in (1176, 1177):
            def partial(source, destination, backup):
                if code == 1177:
                    destination.replace(backup)
                raise self.windows_error(code)

            with patch("best_recording.windows_replace", side_effect=partial):
                guard = OptionalReplayPublication()
                self.assertFalse(guard.run(lambda: self.publish(2), 2))
            self.assertEqual(guard.diagnostics["failures"], 1)
            self.check_heads(1, 1)
        self.publish(2)
        self.check_heads(2, 2)

    @unittest.skipUnless(os.name == "nt", "Windows sharing contract")
    def test_real_windows_sharing_failure_then_recovery(self):
        self.record_all()
        from best_recording import windows_replace
        reader = (self.run / "latest-attempt.json").open()
        codes = []

        def locked_once(source, destination, backup):
            try:
                windows_replace(source, destination, backup)
            except OSError as error:
                codes.append(error.winerror)
                reader.close()
                raise

        try:
            guard = OptionalReplayPublication()
            with patch("best_recording.windows_replace", side_effect=locked_once):
                self.assertTrue(guard.run(lambda: self.publish(2), 2))
            self.assertEqual(codes, [32])
            self.check_heads(2, 2)
        finally:
            reader.close()

    @unittest.skipUnless(os.name == "nt", "Windows replacement contract")
    def test_failed_partial_state_restoration_is_not_blindly_retried(self):
        self.record_all()
        original_replace = Path.replace
        backups = []

        def partial(source, destination, backup):
            original_replace(destination, backup)
            backups.append(backup)
            raise self.windows_error(1177)

        def cannot_restore(source, destination):
            if source.name.endswith(".previous"):
                raise self.windows_error(32)
            return original_replace(source, destination)

        guard = OptionalReplayPublication()
        with patch("best_recording.windows_replace", side_effect=partial), \
                patch.object(Path, "replace", cannot_restore):
            self.assertFalse(guard.run(lambda: self.publish(2), 2))
        self.assertEqual(len(backups), 1)
        self.assertEqual(guard.diagnostics["winerror"], 1177)
        self.assertEqual(json.loads(backups[0].read_bytes())["episode"], 1)
        self.assertIn(str(backups[0]), guard.diagnostics["error"])
        original_replace(backups[0], self.run / "latest-attempt.json")
        self.check_heads(1, 1)

    def test_attempt_feed_keeps_every_episode_and_only_promotes_best(self):
        self.publisher = BestRecording(self.run, self.course, "test-course-fingerprint", record_attempts=True)
        self.publish(1)
        with self.assertRaisesRegex(ValueError, "expected a newer"):
            self.publish(3, best=False)
        self.publish(2, best=False)
        self.publish(3, best=False)
        head = self.run / "latest-attempt.json"
        self.assertEqual(json.loads(head.read_bytes())["episode"], 3)
        self.assertEqual(self.check_manifest()["episode"], 1)
        for episode in range(1, 4):
            row = json.loads((self.run / f"attempts/train-{episode:08}.json").read_bytes())
            self.assertEqual(row["episode"], episode)
            self.assertEqual(row["trace_sha256"], sha256((self.run / row["trace"]).read_bytes()).hexdigest())

        def fail_sidecar(path, data, **kwargs):
            if path.parent.name == "attempts":
                raise OSError("cannot publish attempt metadata")
            write_json(path, data, **kwargs)

        with patch("best_recording.write_json", side_effect=fail_sidecar):
            with self.assertRaisesRegex(OSError, "attempt metadata"):
                self.publish(4, best=False)
        self.assertEqual(json.loads(head.read_bytes())["episode"], 3)
