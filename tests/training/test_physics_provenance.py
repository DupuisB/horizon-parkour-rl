"""Effective loose/packed resource projection at the pinned Horizon format."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from physics_provenance import (
    PACK_ENTRY, PACK_HEADER, REQUIRED_FILES, canonical_bytes, load_snapshot, physics_snapshot,
)


class PhysicsProvenanceTest(unittest.TestCase):
    NAME = "data/minecraft/damage_type/fall.json"

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name).resolve()
        self.bundle = self.scratch / "resources"
        self.loose = self.bundle / self.NAME
        self.loose.parent.mkdir(parents=True)
        self.loose.write_bytes(b"loose damage")
        for file in REQUIRED_FILES:
            (self.bundle / file).write_bytes(file.encode())

    def write_pack(self, entries, *, root=None):
        def pad(data):
            return data + bytes(-len(data) % 8)

        root = canonical_bytes(root or self.bundle)
        source = (self.bundle / "horizon-resources.json").read_bytes()
        names = b"".join(name.encode() for name in sorted(entries))
        header = PACK_HEADER.pack(b"HZDATA\0\0", 2, len(entries), len(root), len(source), len(names))
        prefix = header + pad(root) + pad(source)
        name_offset = 0
        data_offset = len(prefix) + PACK_ENTRY.size * len(entries) + len(pad(names))
        index = []
        payload = []
        for name, data in sorted(entries.items()):
            index.append(PACK_ENTRY.pack(name_offset, len(name), data_offset, len(data)))
            payload.append(data)
            name_offset += len(name)
            data_offset += len(data)
        (self.bundle / "horizon-data.bin").write_bytes(prefix + b"".join(index) + pad(names) + b"".join(payload))

    def test_snapshot_bytes_are_used_after_source_replacement(self):
        with physics_snapshot(self.bundle, scratch=self.scratch) as (root, manifest):
            self.loose.write_bytes(b"new damage")
            (self.bundle / "landing-definitions.json").write_bytes(b"new landing")
            def load(snapshot):
                self.assertIn("HORIZON_NO_DATA_FILE", os.environ)
                self.assertEqual((snapshot / self.NAME).read_bytes(), b"loose damage")
                self.assertEqual((snapshot / "landing-definitions.json").read_bytes(), b"landing-definitions.json")
            load_snapshot(load, root)
            self.assertEqual(manifest["sha256"][self.NAME], sha256(b"loose damage").hexdigest())
        self.assertFalse(root.exists())

    def test_packed_damage_overrides_loose_and_only_effective_bytes_count(self):
        with patch.dict(os.environ):
            os.environ.pop("HORIZON_NO_DATA_FILE", None)
            self.write_pack({self.NAME: b"packed damage", "assets/unrelated.json": b"a"})
            with physics_snapshot(self.bundle, scratch=self.scratch) as (root, baseline):
                self.assertEqual((root / self.NAME).read_bytes(), b"packed damage")
            self.loose.write_bytes(b"ignored loose edit")
            (self.bundle / "horizon-sprites.cache").write_bytes(b"cache")
            self.write_pack({self.NAME: b"packed damage", "assets/unrelated.json": b"b"})
            with physics_snapshot(self.bundle, scratch=self.scratch) as (_, manifest):
                self.assertEqual(manifest, baseline)
            self.write_pack({self.NAME: b"changed packed damage"})
            with physics_snapshot(self.bundle, scratch=self.scratch) as (_, manifest):
                self.assertNotEqual(manifest, baseline)

    def test_stale_or_disabled_pack_uses_loose_data(self):
        with patch.dict(os.environ):
            os.environ.pop("HORIZON_NO_DATA_FILE", None)
            self.write_pack({self.NAME: b"stale"}, root=self.scratch)
            with physics_snapshot(self.bundle, scratch=self.scratch) as (root, baseline):
                self.assertEqual((root / self.NAME).read_bytes(), b"loose damage")
            self.write_pack({self.NAME: b"packed damage"})
            os.environ["HORIZON_NO_DATA_FILE"] = "1"
            with physics_snapshot(self.bundle, scratch=self.scratch) as (_, manifest):
                self.assertEqual(manifest, baseline)

    def test_packed_path_traversal_is_rejected(self):
        with patch.dict(os.environ):
            os.environ.pop("HORIZON_NO_DATA_FILE", None)
            self.write_pack({"data/minecraft/damage_type/../../../../outside.json": b"dummy"})
            with self.assertRaisesRegex(ValueError, "invalid effective physics resource name"):
                with physics_snapshot(self.bundle, scratch=self.scratch):
                    self.fail("unsafe resource was staged")
        self.assertFalse((self.scratch / "outside.json").exists())


if __name__ == "__main__":
    unittest.main()
