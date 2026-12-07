"""Grounded teacher handoffs and training-only correction provenance."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from v3_campaign_approaches import approach_handoffs, packet_support, teacher_waypoints, train_rows


def frame(tick, *, grounded=True, jumped=False, status="running"):
    return {"tick": tick, "grounded": grounded, "jumped": jumped, "status": status}


class ApproachCorrectionTests(unittest.TestCase):
    def test_opening_handoff_keeps_a_real_actor_prefix(self):
        frames = [frame(0, grounded=False), frame(1), frame(2), frame(3, grounded=False, jumped=True),
                  frame(4, grounded=False), frame(5)]
        self.assertEqual(approach_handoffs(frames, 0, (0, 1, 2)), [2, 1])

    def test_post_arrival_handoff_stops_before_walkoff(self):
        frames = [frame(i) for i in range(6)] + [frame(6, grounded=False), frame(7)]
        self.assertEqual(approach_handoffs(frames, 3, (0, 1, 4)), [5, 4])

    def test_terminal_state_is_never_a_handoff(self):
        frames = [frame(0), frame(1, status="hop_timeout")]
        self.assertEqual(approach_handoffs(frames, 0), [])

    def test_packet_support_counts_ticks_and_unique_packets(self):
        coast, sprint = [0, 0, 0, 0, 0, 3], [1, 0, 1, 1, 0, 3]
        self.assertEqual(packet_support([sprint, coast, sprint], {tuple(coast)}), (2, [sprint]))

    def test_goal_cell_is_not_a_takeoff_pad(self):
        row = {"id": "two-jump", "solver_waypoints": [[[0, 62, 0]], [[2, 62, 0]], [[4, 62, 0]]]}
        _, pads = teacher_waypoints(row, '{"route":{"targets":[{"x":2,"y":62,"z":0}]}}')
        self.assertEqual(pads, [[(0, 62, 0)], [(2, 62, 0)]])

    def test_relabelled_regression_inputs_are_rejected(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.jsonl"
            for source in ("artifacts/v2-campaign/final/course.json", "artifacts/night/holdout/course.json",
                           "artifacts/v3-campaign/dev/course.json", "artifacts/v3-campaign/sealed/course.json",
                           "artifacts/v3-campaign/augment/dev/course.json"):
                with self.subTest(source=source):
                    row = {"id": "relabelled", "split": "train", "course_file": source, "replay_file": source}
                    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "training-only course_file"):
                        train_rows(path)

    def test_augmented_training_bank_can_supply_recovery_cases(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.jsonl"
            row = {"id": "training-augmentation", "split": "train",
                   "course_file": "artifacts/v3-campaign/augment/train/variant.course.json",
                   "replay_file": "artifacts/v3-campaign/augment/train/variant.json"}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(train_rows(path), [row])
