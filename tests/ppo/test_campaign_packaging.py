"""Check observable freeze and Studio packaging decisions."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_campaign import file_digest
from export_campaign_ghosts import load_ghost, replay_bounds
from freeze_campaign import transfer_gates


COURSE = {"id": "ledge-test", "blocks": [{"position": {"x": 0, "y": 63, "z": -1}}],
          "goal": {"min": {"x": 0, "y": 63, "z": -1}, "max": {"x": 0, "y": 63, "z": -1}},
          "spawn": {"position": [.1, 64., -.6]}}
FRAMES = [{"position": [.1, 64., -.6], "tick": 0, "status": "running"},
          {"position": [.8, 58., -2.9], "tick": 1, "status": "fell"}]


class CampaignPackagingTests(unittest.TestCase):
    def test_studio_bounds_include_air_at_head_and_failed_route_end(self):
        self.assertEqual(replay_bounds(COURSE, FRAMES), ([-1, 57, -4], [1, 65, -1]))

    def test_reverified_ghost_loader_rejects_any_post_audit_mutation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            trace, course = root / "ghost.json", root / "ghost.course.json"
            course.write_text(json.dumps(COURSE), encoding="utf-8")
            trace.write_text(json.dumps({"checkpoint": "policy.pt", "action_version": 7, "frames": FRAMES}),
                             encoding="utf-8")
            ghost = {"trace": trace.name, "course": course.name, "trace_sha256": file_digest(trace),
                     "course_sha256": file_digest(course), "status": "fell", "verified_ticks": 1}
            self.assertEqual(load_ghost(root, {"checkpoint": "policy.pt"}, ghost)["trace_source"], trace)
            trace.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after native verification"):
                load_ghost(root, {"checkpoint": "policy.pt"}, ghost)

    def test_gates_require_retention_and_wall_or_neo_transfer(self):
        actor = {"ordinary_sampled_rate": .50, "ordinary_greedy_finishes": 19, "ordinary_pose_sampled_rate": .40,
                 "unusual_macro_sampled_rate": .35, "unusual_families_at_15_percent": 5,
                 "unusual_sampled_rates": {"low_ceiling": .82, "wall_wrap": .48, "neo_left": .08, "neo_right": .07}}
        baseline = {"unusual_macro_sampled_rate": .15}
        history = {"ordinary_sampled_rate": .51, "ordinary_greedy_finishes": 20, "ordinary_pose_sampled_rate": .42}
        self.assertTrue(all(transfer_gates(actor, baseline, history).values()))
        actor["ordinary_sampled_rate"] = .20
        actor["unusual_sampled_rates"]["wall_wrap"] = .11
        gates = transfer_gates(actor, baseline, history)
        self.assertFalse(gates["ordinary_sampled_at_least_90_percent_of_historical"])
        self.assertFalse(gates["wall_or_neo_family_finishes_at_15_percent"])


if __name__ == "__main__":
    unittest.main()
