import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from hashlib import sha256
import os
import subprocess
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from resume_archive import checkpoint_name, checkpoint_row, resume_source, resume_record, verified_checkpoint


class ResumeArchiveTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.run = self.base / "run"
        (self.run / "checkpoints").mkdir(parents=True)
        (self.run / "provenance.json").write_bytes(b"{}")
        self.path = self.run / checkpoint_name(0)
        self.path.write_bytes(b"trusted dummy bytes")
        self.row = {"checkpoint": checkpoint_name(0), "sha256": sha256(self.path.read_bytes()).hexdigest(),
                    "trained_ticks": 0, "model_ticks": 0, "env_ticks": 0, "seconds": 0}
        self.write_rows(self.row)

    def write_rows(self, *rows):
        (self.run / "checkpoints.jsonl").write_bytes(
            b"".join(json.dumps(row).encode() + b"\n" for row in rows))

    def select(self, ticks=None, trusted=True):
        return resume_source(self.run, ticks, trusted=trusted, allow_legacy=False)

    def test_trust_and_tick_selection(self):
        with self.assertRaisesRegex(ValueError, "--trust-local-archive"):
            self.select(trusted=False)
        later = dict(self.row, checkpoint=checkpoint_name(8), trained_ticks=8, model_ticks=8, env_ticks=9)
        self.write_rows(self.row, later)
        with (self.run / "checkpoints.jsonl").open("ab") as journal:
            journal.write(b'{"unpublished":')
        self.assertEqual(self.select()["row"], later)
        self.assertEqual(self.select(0)["row"], self.row)
        for tick in (-1, True, 2, 10**12):
            with self.subTest(tick=tick), self.assertRaises(ValueError):
                self.select(tick)

    def test_rejects_malformed_rows_and_overrides(self):
        invalid = [
            {"checkpoint": "../outside.zip"}, {"checkpoint": str(self.base / "outside.zip")},
            {"checkpoint": r"C:\outside.zip"}, {"checkpoint": "checkpoints/../outside.zip"},
            {"checkpoint": checkpoint_name(8)}, {"run": str(self.base)}, {"parent": str(self.base)},
            {"sha256": "bad"}, {"model_ticks": True}, {"seconds": float("nan")},
        ]
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.write_rows(dict(self.row, **fields))
                checkpoint_row(self.run)
        (self.run / "checkpoints.jsonl").write_bytes(b'{"run":1,"run":2}\n')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.select()

    def test_worker_requires_same_selection(self):
        source = self.select()
        self.write_rows(dict(self.row, seconds=1))
        with self.assertRaisesRegex(ValueError, "journal changed"):
            resume_record(source)
        self.write_rows(self.row)
        (self.run / "provenance.json").write_bytes(b'{"changed":true}')
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            resume_record(source)

    def test_checkpoint_digest_and_bytes_survive_path_replacement(self):
        run, row, _ = resume_record(self.select())
        spy = Mock(side_effect=lambda stream: stream.read())
        with verified_checkpoint(run, row) as snapshot:
            self.path.rename(self.base / "original.zip")
            self.path.write_bytes(b"replacement dummy bytes")
            self.assertEqual(spy(snapshot), b"trusted dummy bytes")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verified_checkpoint(run, row)
        spy.assert_called_once()

    def test_rejects_checkpoint_hard_link(self):
        other = self.base / "outside.zip"
        self.path.rename(other)
        os.link(other, self.path)
        with self.assertRaisesRegex(ValueError, "ordinary file without links"):
            verified_checkpoint(self.run, self.row)

    def test_rejects_archive_and_checkpoint_directory_links(self):
        outside = self.base / "outside"
        self.path.parent.rename(outside)
        link = self.path.parent
        if os.name == "nt":
            subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(outside)],
                           check=True, capture_output=True)
            self.addCleanup(link.rmdir)
        else:
            link.symlink_to(outside, target_is_directory=True)
        with self.assertRaises((OSError, ValueError)):
            verified_checkpoint(self.run, self.row)
        linked_run = self.base / "linked-run"
        if os.name == "nt":
            subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(linked_run), str(self.run)],
                           check=True, capture_output=True)
            self.addCleanup(linked_run.rmdir)
        else:
            linked_run.symlink_to(self.run, target_is_directory=True)
        with self.assertRaises((OSError, ValueError)):
            checkpoint_row(linked_run)


if __name__ == "__main__":
    unittest.main()
