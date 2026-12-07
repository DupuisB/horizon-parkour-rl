"""Exercise paired-regression benchmark identity and freeze checks."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

import campaign_regressions
from evaluate_campaign import file_digest, read_suite


COURSE = {"id": "test-regression", "blocks": [{"position": {"x": 0, "y": 60, "z": 0}}],
          "route": {"targets": []}}


class CampaignRegressionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.patch(campaign_regressions, "PROJECT", self.root)
        self.source = self.root / "original-benchmark"
        self.source.mkdir()
        self.course_file = self.source / "course.course.json"
        self.write(self.course_file, COURSE)
        self.view = self.root / "views" / "regression.json"
        self.freeze = self.root / "freeze.json"
        rows = []
        for role in ("candidate", "matched_baseline", "historical"):
            checkpoint = self.root / f"{role}.pt"
            checkpoint.write_text(role, encoding="utf-8")
            rows.append({"role": role, "path": checkpoint.name, "layout": "clearance",
                         "sha256": file_digest(checkpoint)})
        self.checkpoint = self.root / rows[0]["path"]
        self.write(self.freeze, {"frozen_utc": "2025-12-04T10:00:00+00:00", "checkpoints": rows})

    def patch(self, *args):
        handle = patch.object(*args)
        handle.start()
        self.addCleanup(handle.stop)

    def write(self, path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def pin(self, name, path):
        self.patch(campaign_regressions, "BENCHMARKS", {
            name: (path.relative_to(self.root).as_posix(), file_digest(path)),
        })

    def read(self, freeze):
        return read_suite(self.view, self.checkpoint, "clearance", file_digest(self.checkpoint), freeze)

    def test_v2_rows_preserve_identity_and_are_only_evaluated_as_regression(self):
        original = self.source / "suite.json"
        rows = [{"id": COURSE["id"], "path": self.course_file.name, "family": "wall_wrap", "difficulty": "advanced",
                 "course_sha256": file_digest(self.course_file), "challenge_jumps": [{"family": "wall_wrap", "jump": 1}]}]
        self.write(original, {"schema": 1, "split": "final", "courses": rows})
        self.pin("v2-final", original)
        campaign_regressions.publish_view("v2-final", self.view, self.freeze)
        with self.assertRaisesRegex(ValueError, "regression suite requires --freeze"):
            self.read(None)
        metadata, cases = self.read(self.freeze)
        self.assertEqual(metadata["split"], "regression")
        self.assertEqual(metadata["benchmark"]["source_sha256"], file_digest(original))
        self.assertEqual(cases[0][0]["challenge_jumps"], rows[0]["challenge_jumps"])

        view = json.loads(self.view.read_bytes())
        view["courses"][0]["family"] = "ordinary"
        self.write(self.view, view)
        with self.assertRaisesRegex(ValueError, "view differs from the pinned"):
            self.read(self.freeze)

    def test_overnight_view_rejects_changes_to_the_original_course(self):
        checksum = self.source / "MANIFEST.sha256"
        checksum.write_text(f"{file_digest(self.course_file)}  {self.course_file.name}\n", encoding="utf-8")
        self.pin("overnight-holdout", checksum)
        campaign_regressions.publish_view("overnight-holdout", self.view, self.freeze)
        metadata, cases = self.read(self.freeze)
        self.assertEqual(metadata["benchmark"]["name"], "overnight-holdout")
        self.assertEqual(cases[0][0]["course"], COURSE["id"])

        self.write(self.course_file, {**COURSE, "id": "changed"})
        with self.assertRaisesRegex(ValueError, "regression course checksum changed"):
            self.read(self.freeze)


if __name__ == "__main__":
    unittest.main()
