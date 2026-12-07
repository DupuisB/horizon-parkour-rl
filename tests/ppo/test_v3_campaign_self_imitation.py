"""Check scope and evidence decisions for the sampled-success ablation."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from v3_campaign_self_imitation import annotation_only, distinct_launches, episode_jumps, pose_seed, rare_success_records, worklist


class SampledWitnessTests(unittest.TestCase):
    def test_training_scope_rejects_even_v2_training_and_relabelled_development(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            for source in ("artifacts/v2-campaign/train", "artifacts/v2-campaign/final",
                           "artifacts/night/holdout", "artifacts/v3-campaign/dev", "artifacts/v3-campaign/sealed"):
                with self.subTest(source=source):
                    row = {"id": "test-course", "family": "beam_takeoff", "split": "train",
                           "course_file": f"{source}/test.course.json", "replay_file": f"{source}/test.json"}
                    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "training-only"):
                        worklist([path], 1, 11)

    def test_pose_attempt_ranges_remain_disjoint(self):
        seeds = [pose_seed(1000, 8, 3, i, pose) for pose in range(2) for i in range(3)]
        self.assertEqual(seeds, [1000, 1009, 1018, 1027, 1036, 1045])

    def test_source_obstacle_annotations_exclude_solver_evidence(self):
        source = {"jump": 1, "family": "wall_wrap", "evidence": {"wall_clearance_ticks": [12]},
                  "sequence": [{"jump": 1, "family": "wall_wrap", "evidence": {"direct_blocked": True}}]}
        self.assertEqual(annotation_only(source), {"jump": 1, "family": "wall_wrap",
                                                   "sequence": [{"jump": 1, "family": "wall_wrap"}]})
        self.assertIn("evidence", source["sequence"][0])

    def test_launch_records_require_actual_ordered_stage_credit(self):
        trace = {"frames": [{"tick": 0, "reward_components": None},
                            {"tick": 2, "reward_components": {"landing": 1}}]}
        with patch("v3_campaign_self_imitation.verify_jumps", return_value=[{"takeoff_tick": 1, "landing_tick": 3}]):
            with self.assertRaisesRegex(ValueError, "credited native route landings"):
                episode_jumps({}, trace, 1)
        jump = {"takeoff_tick": 1, "landing_tick": 2}
        with patch("v3_campaign_self_imitation.verify_jumps", return_value=[jump]):
            self.assertEqual(episode_jumps({}, trace, 1), [jump])
        self.assertTrue(distinct_launches([jump, {"takeoff_tick": 3, "landing_tick": 4}]))
        self.assertFalse(distinct_launches([jump, {**jump, "landing_tick": 4}]))

    def test_rare_subset_uses_finish_rate_for_the_actual_start_pose(self):
        records = [{"id": "course", "pose": pose} for pose in (0, 1, 2)]
        ledger = [{"id": "course", "pose": pose, "finishes": finishes, "attempts": attempts}
                  for pose, finishes, attempts in ((0, 4, 8), (1, 2, 8), (2, 0, 0))]
        self.assertEqual(rare_success_records(records, ledger), [records[1]])
