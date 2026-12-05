"""Disposable storage tests. At most one bounded run per fixture."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import DEFAULT, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import best_recording
import overnight_report
import replay_retention
from reconcile_recordings import inspect_run
from replay_retention import ManagedRecordings, POLICY
from safe_files import open_shared_read


def setup(run):
    course_data = (ROOT / "fixtures/courses/diagonal-jump.json").read_bytes()
    course = json.loads(course_data)
    writer = ManagedRecordings(run, course, sha256(course_data).hexdigest(), POLICY, record_attempts=True)
    (run / "replays").mkdir()
    (run / "checkpoints").mkdir()
    (run / "worker.lock").touch()
    (run / "course.json").write_bytes(course_data)
    overnight_report.write_json(run / "config.json", {
        "replay_retention": POLICY, "course_sha256": writer.course_sha256,
        "geometry_sha256": writer.geometry_sha256,
    })
    overnight_report.write_json(run / "state.json", {"status": "running"})
    writer.start()
    return writer


def attempt(writer, episode, *, outcome="fell", ticks=2, best=False):
    row = {"id": f"train-{episode:08}", "stream": "training", "env_ticks": episode * ticks,
           "ticks": ticks, "status": outcome, "route_progress": 0.5, "reward": -0.1}
    spawn = writer.course["spawn"]
    frames = [{"tick": i, "position": spawn["position"], "yaw": spawn["yaw"],
               "status": outcome if i == ticks else "running",
               "action": [1, 0, 0, 0] if i else None, "heading": 0 if i else None,
               "crouch": False if i else None} for i in range(ticks + 1)]
    return writer.publish(episode, row, {"course": writer.course["id"], "action_version": 7, "frames": frames},
                          best=best)


class RetentionTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="w2h-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.writer = setup(self.run)

    @unittest.skipUnless(os.name == "nt", "Windows ReplaceFileW errors")
    def test_required_state_retries_only_intact_replacements(self):
        path = self.run / "state.json"
        replace = overnight_report.windows_replace
        intact = OSError("previous file could not be removed")
        intact.winerror = 1175
        with patch.object(overnight_report, "windows_replace", wraps=replace, side_effect=(intact, DEFAULT)) as mocked:
            overnight_report.write_json(path, {"status": "stopped"})
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(overnight_report.read_json(path)["status"], "stopped")

        partial = OSError("replacement file could not be moved")
        partial.winerror = 1176
        with patch.object(overnight_report, "windows_replace", side_effect=partial) as mocked:
            with self.assertRaises(OSError) as raised:
                overnight_report.write_json(path, {"status": "running"})
        self.assertIs(raised.exception, partial)
        self.assertEqual(mocked.call_count, 1)

    def head(self, name):
        manifest = overnight_report.read_json(self.run / f"latest-{name}.json")
        self.assertEqual(sha256((self.run / manifest["trace"]).read_bytes()).hexdigest(), manifest["trace_sha256"])
        self.assertEqual(manifest, overnight_report.read_json(self.run / "attempts" / f"{manifest['id']}.json"))
        return manifest

    def findings(self):
        rows = {}
        inspect_run(self.run, lambda name, status, _: rows.update({name: status}))
        return rows

    def test_thousands_of_attempts_protect_heads_successes_and_archive(self):
        historical = self.root / "historical"
        historical.mkdir()
        evidence = historical / "train-00000001.json"
        evidence.write_bytes(b"historical evidence")
        archive = {"frames": [{"tick": 0}]}
        digest = self.writer.archive_evaluation("eval-initial", archive, ["evaluation"])
        for episode in range(1, 2001):
            self.assertTrue(attempt(self.writer, episode, outcome="success" if episode in range(2, 8) else "fell",
                                    best=episode in (1, 1000))[0])
        files = [*self.run.glob("attempts/*"), *self.run.glob("replays/*"),
                 *self.run.glob("latest-*.json"), *self.run.glob("replay-pending/*")]
        self.assertLessEqual(len(files), POLICY["max_files"])
        self.assertLessEqual(sum(p.stat().st_size for p in files), POLICY["max_bytes"])
        self.assertLessEqual(len(list(self.run.glob("replays/train-*.json"))), 32 + 4 + 1)
        self.assertEqual(self.head("best")["episode"], 1000)
        latest = self.head("attempt")
        self.assertEqual((latest["episode"], latest["retired_through"]), (2000, 1968))
        self.assertEqual(latest["available_attempts"], 0xFFFFFFFF)
        self.assertEqual(self.writer.successes, {2, 3, 4, 5})
        for episode in self.writer.successes:
            self.assertTrue((self.run / f"replays/train-{episode:08}.json").is_file())
        for episode in (1, 6, 7, 1968):
            self.assertFalse((self.run / f"replays/train-{episode:08}.json").exists())
        self.assertEqual(digest, sha256((self.run / "replays/eval-initial.json").read_bytes()).hexdigest())
        self.assertEqual(evidence.read_bytes(), b"historical evidence")

    def test_reserve_drop_recovers_and_advertises_gap(self):
        self.assertTrue(attempt(self.writer, 1, best=True)[0])
        with patch("replay_retention.shutil.disk_usage") as usage:
            usage.return_value.free = POLICY["minimum_free_bytes"]
            self.assertEqual(attempt(self.writer, 2, best=True), (False, False))
            self.assertIsNone(self.writer.archive_evaluation("eval-low", {}, ["evaluation"]))
        self.assertEqual(self.head("best")["episode"], 1)
        self.assertTrue(attempt(self.writer, 3, best=True)[0])
        self.assertEqual(self.head("attempt")["available_attempts"], 0b101)
        self.assertEqual(self.writer.publication.diagnostics["dropped_disk_reserve"], 2)

    def test_evaluation_capacity_and_per_trace_limit(self):
        for index in range(POLICY["evaluation_recordings"]):
            self.assertIsNotNone(self.writer.archive_evaluation(f"eval-{index}", {}, ["evaluation"]))
        self.assertIsNone(self.writer.archive_evaluation("eval-overflow", {}, ["evaluation"]))
        self.assertEqual(len(list(self.run.glob("replays/eval-*.json"))), POLICY["evaluation_recordings"])
        with patch("replay_retention.encode", return_value=b"x" * (POLICY["trace_bytes"] + 1)):
            self.assertEqual(attempt(self.writer, 1, best=True), (False, False))
        self.assertEqual(self.writer.publication.diagnostics["dropped_oversize"], 1)

    def test_open_reader_can_finish_after_retirement(self):
        attempt(self.writer, 1, best=True)
        attempt(self.writer, 2)
        trace = self.run / "replays/train-00000002.json"
        expected = trace.read_bytes()
        opened, retired = Event(), Event()
        received = []

        def read():
            with open_shared_read(trace, binary=True) as file:
                opened.set()
                if retired.wait(10):
                    received.append(file.read())

        thread = Thread(target=read)
        thread.start()
        try:
            self.assertTrue(opened.wait(10))
            for episode in range(3, 36):
                self.assertTrue(attempt(self.writer, episode)[0])
            self.assertFalse((self.run / "attempts/train-00000002.json").exists())
            self.assertEqual(self.head("best")["episode"], 1)
            self.assertEqual(self.head("attempt")["episode"], 35)
        finally:
            retired.set()
            thread.join(10)
        self.assertEqual(received, [expected])

    def test_retry_after_each_immutable_and_head_boundary(self):
        for phase in ("trace", "manifest", "latest-attempt.json", "latest-best.json"):
            with self.subTest(phase=phase):
                run = self.root / phase
                run.mkdir()
                writer = setup(run)
                attempt(writer, 1, best=True)
                write = replay_retention.immutable_bytes
                head = writer.write_head
                faulted = False

                def interrupt():
                    nonlocal faulted
                    if not faulted:
                        faulted = True
                        latest = overnight_report.read_json(run / "latest-attempt.json")
                        best = overnight_report.read_json(run / "latest-best.json")
                        self.assertEqual(latest["episode"], 2 if phase.startswith("latest-") else 1)
                        self.assertEqual(best["episode"], 2 if phase == "latest-best.json" else 1)
                        error = OSError("injected sharing failure after publication")
                        error.winerror = 1175
                        raise error

                def immutable(path, data, **kwargs):
                    write(path, data, **kwargs)
                    if {"trace": "replays", "manifest": "attempts"}.get(phase) == path.parent.name:
                        interrupt()

                def replace(name, metadata):
                    head(name, metadata)
                    if phase == name:
                        interrupt()

                with patch("replay_retention.immutable_bytes", side_effect=immutable), \
                        patch.object(writer, "write_head", side_effect=replace):
                    self.assertTrue(attempt(writer, 2, best=True)[0])
                self.assertTrue(faulted)
                self.assertEqual(writer.publication.diagnostics["retries"], 1)
                for name in ("latest-best.json", "latest-attempt.json"):
                    self.assertEqual(overnight_report.read_json(run / name)["episode"], 2)

    def test_reconciliation_reports_orphans_and_corrupt_references(self):
        attempt(self.writer, 1, best=True)
        attempt(self.writer, 2)
        original = self.writer.write_head

        def crash(name, data):
            if name == "latest-attempt.json":
                raise KeyboardInterrupt
            original(name, data)

        with patch.object(self.writer, "write_head", side_effect=crash), self.assertRaises(KeyboardInterrupt):
            attempt(self.writer, 3)
        (self.run / "replays/train-00000004.json").write_bytes(b"orphan")
        (self.run / "replays/train-00000002.json").write_bytes(b"corrupt")
        before = {path: path.read_bytes() for path in self.run.rglob("*") if path.is_file()}
        findings = self.findings()
        self.assertEqual(findings["latest-best.json"], "complete_head")
        self.assertEqual(findings["latest-attempt.json"], "corrupt")
        self.assertEqual(findings["attempts/train-00000003.json"], "orphan_manifest")
        self.assertEqual(findings["replays/train-00000004.json"], "orphan_trace")
        self.assertEqual(before, {path: path.read_bytes() for path in self.run.rglob("*") if path.is_file()})

    def test_process_exit_after_temporary_trace_write(self):
        command = [sys._base_executable, __file__, "--exit-after-stage", str(self.run)]
        # Use the real interpreter and no new console window on Windows.
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        result = subprocess.run(command, timeout=15, creationflags=flags)
        self.assertEqual(result.returncode, 73)
        findings = self.findings()
        self.assertEqual(list(findings.values()), ["temporary"])
        self.assertFalse(list(self.run.glob("replays/*")))

    def test_restore_only_a_missing_head_from_verified_backup(self):
        attempt(self.writer, 1, best=True)
        head = self.run / "latest-best.json"
        expected = head.read_bytes()
        backup = self.run / "replay-pending/latest-best.json.disposable.previous"
        head.rename(backup)
        self.assertEqual(self.findings()[backup.relative_to(self.run).as_posix()], "previous_head_backup")
        self.assertFalse(head.exists())
        state = self.run / "state.json"
        overnight_report.write_json(state, {"status": "completed"})
        with self.assertRaisesRegex(ValueError, "interrupted or failed"):
            inspect_run(self.run, lambda *_: None, restore_missing_heads=True)
        overnight_report.write_json(state, {"status": "running"})
        before = state.read_bytes()
        events = []
        inspect_run(self.run, lambda *event: events.append(event), restore_missing_heads=True)
        self.assertIn(("latest-best.json", "restored_previous_head", "train-00000001"), events)
        self.assertEqual(head.read_bytes(), expected)
        self.assertFalse(backup.exists())
        self.assertEqual(state.read_bytes(), before)

    def test_torn_utf8_tail_differs_from_malformed_complete_record(self):
        path = self.run / "replays.jsonl"
        path.write_bytes(b'{"id":"valid"}\n{"text":"\xc3')
        self.assertEqual(list(overnight_report.read_rows(path)), [{"id": "valid"}])
        with path.open("ab") as file:
            file.write(b"\n")
        with self.assertRaisesRegex(ValueError, "2: malformed complete journal record"):
            list(overnight_report.read_rows(path))

    def test_report_sampling_keeps_endpoints_and_best(self):
        rows = ({"checkpoint": index} for index in range(50_001))
        sampled, best, count = overnight_report.chart_rows(rows, keep=31_337)
        self.assertEqual(count, 50_001)
        self.assertLessEqual(len(sampled), overnight_report.REPORT_ROWS)
        self.assertEqual((sampled[0]["checkpoint"], sampled[-1]["checkpoint"]), (0, 50_000))
        self.assertEqual(best["checkpoint"], 31_337)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--exit-after-stage":
        run = Path(sys.argv[2])
        original = Path.rename

        def exit_rename(path, target):
            if Path(target).parent.name == "replays":
                os._exit(73)
            return original(path, target)

        hook = patch.object(Path, "rename", exit_rename) if os.name == "nt" else patch(
            "os.link", side_effect=lambda *_: os._exit(73))
        with hook:
            best_recording.immutable_bytes(run / "replays/train-00000001.json", b'{"frames":[]}\n',
                                           staging=run / "replay-pending")
    else:
        unittest.main()
