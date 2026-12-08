"""Exercise the split guard with real Course v1 fingerprints and manifest bytes."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

import diverse_splits as splits  # noqa: E402


def course(shift=0, material="minecraft:stone"):
    raw = json.loads((ROOT / "fixtures/courses/two-platform-gap.json").read_bytes())
    raw["id"] = "diverse-111e7-000-example"
    for block in raw["blocks"]:
        block["position"]["x"] += shift
        block["id"] = material
    raw["spawn"]["position"][0] += shift
    for endpoint in raw["goal"].values():
        endpoint["x"] += shift
    return raw


class DiverseSplitTests(unittest.TestCase):
    def test_translated_renamed_course_cannot_cross_split(self):
        train = course()
        held = course(shift=75)
        held["id"] = "renamed"
        self.assertEqual(splits.course_fingerprint(train), splits.course_fingerprint(held))
        rows = {name: [] for name in splits.SPLITS}
        for split, raw in (("train", train), ("held-out", held)):
            rows[split] = [{"fingerprint": splits.course_fingerprint(raw), "occupancy_sha256": "same"}]
        with self.assertRaisesRegex(ValueError, "train and held-out share Course v1 fingerprints"):
            splits.intersections(rows)

    def test_palette_overlap_is_reported_separately(self):
        rows = {name: [] for name in splits.SPLITS}
        for split, material in (("train", "minecraft:stone"), ("dev", "minecraft:cobblestone")):
            raw = course(material=material)
            rows[split] = [{"fingerprint": splits.course_fingerprint(raw),
                            "occupancy_sha256": splits.geometry(json.dumps(raw).encode())}]
        self.assertEqual(splits.intersections(rows)["train/dev"],
                         {"course_fingerprints": 0, "occupancy_fingerprints": 1})
        rows["train"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate Course v1 fingerprints"):
            splits.intersections(rows)

    def test_collision_retries_same_seed_and_slot(self):
        raw = json.dumps(course()).encode()
        alternate = json.dumps(course(material="minecraft:cobblestone")).encode()
        row = {"split": "dev", "generator": "v1", "seed": 70119, "slot": 0, "attempt": 0, "receipt": {}}
        seen = {splits.course_fingerprint(json.loads(raw))}
        calls = []

        def retry(attempt):
            calls.append(attempt)
            return {**row, "attempt": attempt}, raw if attempt == 1 else alternate

        accepted, definition = splits.unique_course(row, raw, seen, retry)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(definition, alternate)
        self.assertEqual([accepted[key] for key in ("seed", "slot", "attempt", "split")], [70119, 0, 2, "dev"])

    def test_manifest_rejects_wrong_role_and_tampered_course(self):
        with TemporaryDirectory() as temp, patch.object(splits, "COUNTS", {"v1": 1}):
            root = Path(temp)
            raw = json.dumps(course()).encode()
            row = {"split": "train", "generator": "v1", "seed": 70119, "slot": 0, "receipt": {}}
            row.update(splits.course_metadata(raw, row))
            path = root / "train" / row["course"]
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)

            def save():
                manifest = json.dumps(row).encode()
                (root / "train/manifest.jsonl").write_bytes(manifest)
                return {"manifest_sha256": splits.digest(manifest), "seed": 70119}

            metadata = save()
            self.assertEqual(splits.read_manifest(root, "train", metadata), [(row, raw)])
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "course metadata changed"):
                splits.read_manifest(root, "train", metadata)
            path.write_bytes(raw)
            row["split"] = "dev"
            changed = save()
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                splits.read_manifest(root, "train", metadata)
            with self.assertRaisesRegex(ValueError, "unexpected split"):
                splits.read_manifest(root, "train", changed)

    def test_sparse_and_dense_require_v2_certification(self):
        receipt = {"mechanics": [[], ["3+1", "2bc-gap3"], [], ["neo-2-aligned-dyp0"], [], [], [], ["4x1"]],
                   "sparse_route": []}
        self.assertTrue({"hard_gaps", "ceilings", "flat_aligned_neos", "dense_multi_obstacle", "frontier"}
                        <= set(splits.report_buckets("v2", receipt)))
        receipt["sparse_route"] = [{"pad": 2}]
        buckets = splits.report_buckets("v2", receipt)
        self.assertIn("sparse_route", buckets)
        self.assertNotIn("dense_multi_obstacle", buckets)
        self.assertEqual(splits.report_buckets("v1", receipt), ["v1_general"])
