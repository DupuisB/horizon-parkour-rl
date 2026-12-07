from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import process_lock as fcntl
import index_runs


class IndexRunsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run-20261107T053840.721748Z-example"
        self.run.mkdir()
        (self.run / "worker.lock").touch()
        (self.run / "replays").mkdir()
        (self.run / "checkpoints").mkdir()
        self.put("config.json", {"schema": 1, "seed": 72})
        self.course = {"format_version": 1, "id": "six-jump", "spawn": {"position": [0.5, 64, 0.5]}}
        self.put("course.json", self.course)
        self.put("provenance.json", {"course_sha256": sha256((self.run / "course.json").read_bytes()).hexdigest()})
        self.checkpoint = "checkpoints/ticks-000000000000.zip"
        self.trace = "replays/initial.json"
        (self.run / self.checkpoint).write_bytes(b"archived checkpoint payload")
        self.journal("checkpoints", {"trained_ticks": 0, "env_ticks": 0, "checkpoint": self.checkpoint,
                                    "sha256": sha256((self.run / self.checkpoint).read_bytes()).hexdigest()})
        self.summary = {"best_attempt": "initial", "best_attempt_status": "fell", "best_attempt_progress": 0.25,
                        "sampled": {"episodes": 15, "successes": 3, "success_rate": 0.2, "mean_reward": 99.0}}
        self.evaluation = {"trained_ticks": 0, "env_ticks": 0, "phase": "initial",
                           "summary": self.summary, "checkpoint": self.checkpoint}
        self.journal("evaluations", self.evaluation)
        self.journal("replays", {"id": "initial", "trace": self.trace, "stream": "evaluation", "roles": ["evaluation"],
                                "checkpoint": self.checkpoint, "status": "fell", "route_progress": 0.25, "ticks": 1})
        self.put(self.trace, {"course": "six-jump", "action_version": 7, "frames": [
            {"tick": 0, "position": self.course["spawn"]["position"], "status": "running",
             "yaw": 0.0, "crouch": None},
            {"tick": 1, "position": [0.5, 63.5, 1.5], "status": "fell",
             "action": [1, 0, 0, 0], "yaw": 0.0, "heading": 3, "crouch": False},
        ]})
        self.state = {"status": "running", "ticks": 24, "trained_ticks": 16, "seconds": 32.5, "max_progress": 0.7,
                      "best_checkpoint": self.checkpoint, "latest_checkpoint": {"checkpoint": self.checkpoint}}
        self.put("state.json", self.state)

    def put(self, name, value):
        (self.run / name).write_text(json.dumps(value))

    def journal(self, name, value):
        with (self.run / f"{name}.jsonl").open("a") as file:
            file.write(json.dumps(value) + "\n")

    def index(self):
        return index_runs.build_run(self.root, self.run, "test")

    def test_metrics_and_tags_use_archived_counts_and_durable_evaluation_rows(self):
        with (self.run / "worker.lock").open("r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Complete but newer row and partial tail must be excluded.
            self.journal("evaluations", {**self.evaluation, "trained_ticks": 100, "env_ticks": 100})
            with (self.run / "evaluations.jsonl").open("a") as file:
                file.write('{"trained_ticks": 110')
            run, warnings = self.index()
        self.assertEqual(warnings, [])
        self.assertEqual(run["status"], "running")
        self.assertEqual(run["env_ticks"], 24)
        self.assertEqual(run["elapsed_seconds"], 32.5)
        self.assertEqual(run["best_progress"], 0.7)
        self.assertEqual(run["started_utc"], "2026-11-07T05:38:40.721748Z")
        self.assertEqual(run["seed"], 72)
        self.assertIsNone(run["report"])
        self.assertEqual(run["latest_evaluation"]["sampled"], {"episodes": 15, "successes": 3})
        self.assertIsNone(run["latest_evaluation"]["greedy"])
        self.assertEqual(run["snapshots"][0]["tags"], ["early", "best", "latest"])
        self.assertEqual(run["snapshots"][0]["progress"], 0.25)
        self.assertEqual(self.index()[0]["status"], "interrupted")

    def test_missing_corrupt_and_unfinished_replays_do_not_become_snapshots(self):
        (self.run / self.trace).unlink()
        run, warnings = self.index()
        self.assertEqual(run["snapshots"], [])
        self.assertTrue(run["latest_checkpoint"].endswith(".zip"))
        self.assertEqual(len(warnings), 1)
        (self.run / self.trace).write_text('{"frames": [')
        self.assertEqual(self.index()[0]["snapshots"], [])
        self.put(self.trace, {"course": "six-jump", "frames": [
            {"tick": 0, "position": self.course["spawn"]["position"], "status": "running"},
            {"tick": 1, "position": [0.5, 64, 0.5], "status": "running"},
        ]})
        self.assertEqual(self.index()[0]["snapshots"], [])
        self.assertIsNotNone(run["latest_evaluation"]["sampled"])

    def test_action_version_requires_compatible_recorded_look_data(self):
        trace = json.loads((self.run / self.trace).read_text())
        for version in (3, 5, 99):
            self.put(self.trace, {**trace, "action_version": version})
            self.assertEqual(self.index()[0]["snapshots"], [])
        frames = [dict(frame) for frame in trace["frames"]]
        frames[1].update(heading=6, crouch=True)
        self.put(self.trace, {**trace, "frames": frames, "action_version": 7})
        self.assertEqual(len(self.index()[0]["snapshots"]), 1)
        frames[1].pop("crouch")
        self.put(self.trace, {**trace, "frames": frames, "action_version": 7})
        self.assertEqual(self.index()[0]["snapshots"], [])

    def test_truncated_checkpoint_is_excluded_without_reinterpreting_evaluation(self):
        (self.run / self.checkpoint).write_bytes(b"partial")
        run, warnings = self.index()
        self.assertIsNone(run["latest_checkpoint"])
        self.assertIsNone(run["best_checkpoint"])
        self.assertEqual(run["snapshots"], [])
        self.assertIn("SHA-256 mismatch", warnings[0])
        self.assertEqual(run["latest_evaluation"]["sampled"]["successes"], 3)

    def test_managed_digest_and_intentional_omission(self):
        replay_log = self.run / "replays.jsonl"
        row = json.loads(replay_log.read_text())
        self.journal("replays", {**row, "trace_sha256": "0" * 64})
        run, warnings = self.index()
        self.assertEqual(run["snapshots"], [])
        self.assertIn("archived replay SHA-256 mismatch", warnings[0])

        replay_log.unlink()
        (self.run / self.trace).unlink()
        (self.run / "evaluations.jsonl").unlink()
        self.summary["best_attempt_archived"] = False
        self.journal("evaluations", self.evaluation)
        run, warnings = self.index()
        self.assertEqual(warnings, [])
        self.assertEqual(run["snapshots"], [])
        self.assertEqual(run["latest_evaluation"]["sampled"]["successes"], 3)

    def test_rejects_outside_links_and_course_provenance_mismatch(self):
        (self.run / self.trace).unlink()
        (self.run / self.trace).symlink_to("/etc/passwd")
        self.assertEqual(self.index()[0]["snapshots"], [])
        self.put("course.json", {**self.course, "id": "other"})
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.index()


if __name__ == "__main__":
    unittest.main()
