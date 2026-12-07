"""Training scope, intervention masks, and recovery accounting."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from v3_campaign_arrival_recovery import candidate_finishes, intervention_mask, outcomes, worklist


class ArrivalRecoveryTests(unittest.TestCase):
    def test_mask_drops_only_changed_controls_and_rejects_wrong_window_or_axis(self):
        frames = [{}] + [{"action": [1, 0, 0, 1], "crouch": False, "heading": 3} for _ in range(8)]
        frames[5]["heading"] = frames[6]["heading"] = 0
        trace = {"frames": frames, "excluded_imitation_ticks": [5, 6]}
        episode = {"intervention_after_landing": 1, "delay": 1,
                   "excluded_imitation_ticks": [5, 6], "profile": "yaw-left"}
        jumps = [{"landing_tick": 3}, {"landing_tick": 8}]
        self.assertEqual(intervention_mask(episode, trace, jumps), [[1, 0, 0, 1, 0, 3, 0]] * 6)
        with self.assertRaisesRegex(ValueError, "two-tick post-landing window"):
            intervention_mask({**episode, "delay": 0}, trace, jumps)
        with self.assertRaisesRegex(ValueError, "stored controls disagree"):
            intervention_mask({**episode, "profile": "yaw-right"}, trace, jumps)

    def test_outcomes_distinguish_actual_interventions_from_late_failures(self):
        episode = {"profile": "release-sprint", "intervention_after_landing": 2,
                   "excluded_imitation_ticks": [27], "landings": 4, "status": "success"}
        counts = outcomes([(episode, [{}]), ({**episode, "status": "fell", "landings": 2}, None),
                           ({**episode, "status": "fell", "landings": 3}, None),
                           ({**episode, "status": "fell", "landings": 1, "excluded_imitation_ticks": []}, None),
                           ({**episode, "excluded_imitation_ticks": []}, None)])["release-sprint"]
        self.assertEqual(dict(counts), {"attempted": 5, "arrived_at_intervention_stage": 4, "changed": 3,
                                       "recovered": 1, "failed_before_next_landing": 1,
                                       "failed_later": 1, "unchanged_finishes": 1})

    def test_training_worklist_interleaves_both_route_types_and_retains_distinct_sources(self):
        def sample(index, family, source, count):
            path = f"artifacts/v3-campaign/train/case-{index}"
            return {"id": str(index), "split": "train", "family": family, "source_template": source,
                    "canonical_geometry_sha256": str(index), "course_file": f"{path}.course.json",
                    "replay_file": f"{path}.json", "challenge": {"sequence": [{}] * count}}

        rows = [sample(0, "ordinary", "shared", 0), sample(1, "ordinary", "shared", 0),
                sample(2, "connected_strange", "connected", 2), sample(3, "wall_wrap", "single", 1)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.assertEqual([row["source_template"] for row in worklist([path], 4, 114)], ["shared", "connected"])
            bad = {**rows[0], "course_file": "artifacts/v3-campaign/dev/course.json"}
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training-only"):
                worklist([path], 4, 114)

    def test_candidate_selection_balances_profiles_and_deduplicates_arrivals(self):
        cases = ((1, "yaw-left", 1), (2, "yaw-left", 1), (3, "yaw-left", 2),
                 (4, "yaw-right", 2), (5, "release-sprint", 3))
        rows = [{"world_seed": seed, "profile": profile, "intervention_after_landing": stage}
                for seed, profile, stage in cases]
        selected = [episode["world_seed"] for episode, _ in candidate_finishes([(row, [{}]) for row in rows])]
        self.assertEqual(selected, [1, 4, 5, 3])
