import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from hashlib import sha256

from best_recording import BestRecording, geometry_hash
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
        trace = {"course": self.course["id"], "action_version": 3, "frames": [
            {"tick": 0, "status": "running", "position": spawn["position"], "yaw": spawn["yaw"],
             "heading": None, "action": None},
            {"tick": 1, "status": terminal, "position": spawn["position"], "yaw": spawn["yaw"],
             "heading": 0, "action": [0, 0, 0, 0]},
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
        with self.assertRaisesRegex(ValueError, "newer"):
            self.publish(1)
        def fail_manifest(path, data, **kwargs):
            if path == self.manifest:
                raise OSError("manifest unavailable")
            write_json(path, data, **kwargs)

        with patch("best_recording.write_json", side_effect=fail_manifest):
            with self.assertRaises(OSError):
                self.publish(3)
        self.assertEqual(self.check_manifest(), original)
        # An orphaned trace from a failed publication cannot be replaced.
        with self.assertRaises(FileExistsError):
            self.publish(3)
        self.assertEqual(self.check_manifest(), original)

    def test_geometry_hash_ignores_block_order_and_spawn(self):
        expected = "ba6927f1d0b972d7365a424481c0865ad7d7c612d9098cca5bbae858e9864a77"
        self.assertEqual(geometry_hash(self.course), expected)
        self.course["blocks"].reverse()
        self.course["spawn"]["yaw"] = 170.0
        self.assertEqual(geometry_hash(self.course), expected)
        self.course["blocks"][0]["id"] = "minecraft:stone"
        self.assertNotEqual(geometry_hash(self.course), expected)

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
