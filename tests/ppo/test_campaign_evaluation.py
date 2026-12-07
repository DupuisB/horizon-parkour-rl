import json
from math import hypot
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from campaign_diagnostics import failure_diagnostics
from evaluate_campaign import (challenge_survival, derived_seed, evaluate_course, file_digest, metrics, pool,
                               pose_bank, read_suite)


class CampaignEvaluationTests(unittest.TestCase):
    def test_relabeling_a_regression_course_as_development_is_rejected_before_open(self):
        with TemporaryDirectory() as folder:
            suite = Path(folder) / "suite.json"
            from campaign_exposure import PROJECT

            regression = PROJECT / "artifacts/night/holdout/must-not-be-opened.course.json"
            suite.write_text(json.dumps({"schema": 1, "split": "development", "courses": [
                {"path": str(regression), "course_sha256": "0" * 64},
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sealed or regression file entered training or development"):
                read_suite(suite, None, "clearance", None, None)

    def test_seeded_pose_bank_has_stable_prefix_and_bounded_offsets(self):
        short = pose_bank(7, "test-course", 3, .15, 12.)
        full = pose_bank(7, "test-course", 8, .15, 12.)
        self.assertEqual(short, full[:4])
        self.assertEqual((0., 0., 0.), full[0])
        self.assertEqual(9, len(set(full)))
        self.assertTrue(all(hypot(x, z) <= .15 and abs(yaw) <= 12. for x, z, yaw in full))

    def test_geometry_rejected_offsets_are_replaced_without_reusing_their_seeds(self):
        raw = b'{"spawn":{"position":[0.5,64,0.5],"yaw":0}}'
        entry = {"course": "test-course", "stages": 3, "course_sha256": "course-hash"}
        args = SimpleNamespace(seed=7, offsets=2, position_radius=.15, yaw_radius=12., samples=1,
                               offset_samples=1, slots=1, ghosts="none", out=Path("unused"), layout="clearance")
        batch = SimpleNamespace(native_ticks=2, practice_starts=0, prefix_ticks=0, archive=None, close=lambda: None)
        collision = ValueError("the standing player hitbox intersects course geometry")

        def sample(_, __, count, seed, *, on_episode):
            rows = [{"mode": mode, "index": 0, "world_seed": seed, "ticks": 1, "status": "success",
                     "landings": 3} for mode in ("greedy", "sampled")]
            for row in rows:
                on_episode(row, [])
            return rows, None, None

        with (patch("evaluate_campaign.batch_for", side_effect=[batch, collision, batch, batch]),
              patch("evaluate_campaign.evaluate", side_effect=sample), patch("evaluate_campaign.log")):
            result = evaluate_course(None, None, entry, raw, None, args)
        self.assertEqual([0, 2, 3], [row["pose"] for row in result["poses"]])
        self.assertEqual(1, result["rejected_offsets"][0]["pose"])
        self.assertEqual(derived_seed(7, "course-hash", 1), result["rejected_offsets"][0]["pose_seed"])
        self.assertEqual(2, result["offset"]["sampled"]["attempts"])
        with patch("evaluate_campaign.batch_for", side_effect=collision), self.assertRaisesRegex(
                ValueError, "intersects course geometry"):
            evaluate_course(None, None, entry, raw, None, args)

    def test_conditional_survival_and_group_denominators(self):
        rows = [
            {"mode": "greedy", "landings": 0, "status": "fell", "failure": {"category": "walk_off"}},
            {"mode": "sampled", "landings": 1, "status": "fell", "failure": {"category": "undershoot"}},
            {"mode": "sampled", "landings": 3, "status": "success", "failure": None},
        ]
        canonical = metrics(rows, 3)
        self.assertEqual([2, 2, 1], [item["entered"] for item in canonical["sampled"]["survival"]])
        self.assertEqual([2, 1, 1], [item["landed"] for item in canonical["sampled"]["survival"]])
        self.assertEqual([1., .5, 1.], [item["conditional_rate"] for item in canonical["sampled"]["survival"]])
        result = pool([{"family": "spiral", "difficulty": "hard", "stages": 3, "tags": ["climb"],
                        "canonical": canonical, "offset": metrics([], 3)}])
        self.assertEqual(1, result["tags"]["climb"]["canonical"]["sampled"]["finishes"])
        self.assertEqual(0, result["family"]["spiral"]["offset"]["sampled"]["attempts"])
        self.assertIsNone(result["difficulty"]["hard"]["offset"]["sampled"]["finish_rate"])
        by_obstacle = challenge_survival([{"canonical": canonical, "offset": metrics([], 3),
                                           "challenge_jumps": [{"jump": 2, "family": "neo_left"},
                                                               {"jump": 3, "family": "wall_wrap"}]}])
        self.assertEqual({"entered": 2, "landed": 1, "conditional_rate": .5},
                         by_obstacle["neo_left"]["canonical"]["sampled"])
        self.assertEqual({"entered": 1, "landed": 1, "conditional_rate": 1.},
                         by_obstacle["wall_wrap"]["canonical"]["sampled"])
        self.assertIsNone(by_obstacle["wall_wrap"]["offset"]["sampled"]["conditional_rate"])

    def test_final_gate_checks_freeze_order_and_every_actor_before_geometry(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, matched, historical = [root / f"{role}.pt" for role in ("a", "b", "c")]
            actors = dict(candidate=candidate, matched_baseline=matched, historical=historical)
            for role, actor in actors.items():
                actor.write_text(role, encoding="utf-8")
            freeze = root / "freeze.json"
            suite = root / "suite.json"
            suite_data = {"schema": 1, "split": "final", "created_utc": "2026-12-04T13:00:00Z",
                          "courses": [{"path": "unopened.course.json", "course_sha256": "0" * 64}]}
            payload = {
                "frozen_utc": "2026-12-04T14:00:00Z",
                "checkpoints": [{"role": role, "path": actor.name, "sha256": file_digest(actor), "layout": "clearance"}
                                for role, actor in actors.items()],
            }
            freeze.write_text(json.dumps(payload), encoding="utf-8")
            suite.write_text(json.dumps(suite_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires --freeze"):
                read_suite(suite, candidate, "clearance", file_digest(candidate), None)
            with self.assertRaisesRegex(ValueError, "exact checkpoint freeze SHA-256"):
                read_suite(suite, candidate, "clearance", file_digest(candidate), freeze)
            suite_data["freeze_sha256"] = file_digest(freeze)
            suite.write_text(json.dumps(suite_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "created after"):
                read_suite(suite, candidate, "clearance", file_digest(candidate), freeze)
            payload["frozen_utc"] = "2026-12-04T12:00:00Z"
            freeze.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the freeze bound to"):
                read_suite(suite, candidate, "clearance", file_digest(candidate), freeze)
            suite_data["freeze_sha256"] = file_digest(freeze)
            suite.write_text(json.dumps(suite_data), encoding="utf-8")
            matched.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity differs for matched_baseline"):
                read_suite(suite, candidate, "clearance", file_digest(candidate), freeze)
            matched.write_text("matched_baseline", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                read_suite(suite, candidate, "clearance", file_digest(candidate), freeze)

    def test_failure_diagnostics_measure_descending_miss_after_last_landing(self):
        course = {"route": {"targets": [{"x": 3, "y": 0, "z": 0}]},
                  "goal": {part: {"x": 7, "y": 0, "z": 0} for part in ("min", "max")}}

        def frame(tick, position, *, jumped=False, landed=False, status="running"):
            return {"tick": tick, "position": position, "velocity": [.25, 0., 0.],
                    "jumped": jumped, "grounded": landed, "status": status,
                    "reward_components": {"landing": int(landed)}}

        frames = [frame(0, [.5, 1., .5]), frame(1, [3.5, 1., .5], landed=True),
                  frame(2, [4.5, 1.5, .5], jumped=True), frame(3, [6.5, 1., .5]),
                  frame(4, [6.8, .8, .5], status="fell")]
        failure = failure_diagnostics(course, frames, 1)
        self.assertEqual("undershoot", failure["category"])
        self.assertEqual(2, failure["jump"])
        self.assertEqual(.5, failure["outside_target"])
        self.assertEqual([3.5, 1., .5], failure["takeoff_position"])
        self.assertEqual("walk_off", failure_diagnostics(course, [frames[0],
                         frame(1, [.5, .7, .5], status="fell")], 0)["category"])


if __name__ == "__main__":
    unittest.main()
