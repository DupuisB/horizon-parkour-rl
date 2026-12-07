import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from merge_campaign_data import merge


def archive(path, replay, *, dev="dev", family=0):
    path.mkdir()
    config = {"layout": "clearance", "dev_manifest_sha256": dev, "physics": {"resources": {}},
              "runtime": {"source_sha256": {"_native.pyd": "native", "staged.py": "staged",
                                            "route_policy.py": "route"}},
              "label_ticks": 2, "witnesses": 1, "source_training": [{"replay_sha256": replay}]}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.save({"layout": "clearance", "observations": torch.full((2, 44), float(family)),
                "packets": torch.zeros((2, 7), dtype=torch.int64), "families": torch.full((2,), family),
                "challenges": torch.tensor([True, False])}, path / "dataset.pt")
    return path


class MergeCampaignDataTest(unittest.TestCase):
    def test_verified_archives_keep_source_order_and_label_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = merge([archive(root / "base", "1"), archive(root / "delta", "2", family=2)], root / "merged")
            tensors = torch.load(root / "merged/dataset.pt", weights_only=True)
        self.assertEqual(config["label_ticks"], 4)
        self.assertEqual(config["challenge_label_ticks"], 2)
        self.assertEqual(config["family_label_ticks"]["wall_wrap"], 2)
        self.assertEqual([0., 0., 2., 2.], tensors["observations"][:, 0].tolist())
        self.assertEqual(["1", "2"], [row["replay_sha256"] for row in config["source_training"]])

    def test_merge_rejects_a_changed_development_bank_or_duplicate_witness(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = archive(root / "base", "1")
            with self.assertRaisesRegex(ValueError, "development bank"):
                merge([base, archive(root / "wrong-dev", "2", dev="held-back")], root / "merged")
            with self.assertRaisesRegex(ValueError, "duplicate replay"):
                merge([base, archive(root / "duplicate", "1")], root / "merged")
            self.assertFalse((root / "merged").exists())


if __name__ == "__main__":
    unittest.main()
