"""Check observable freeze and Studio packaging decisions."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from campaign_results import ACTORS, PROTOCOL_FIELDS, bottleneck, counts, read_results
from evaluate_campaign import file_digest
from export_campaign_ghosts import choose, export, load_ghost, replay_bounds
from freeze_campaign import FAMILIES, check_v3_confirmation, evaluation_pose_keys, transfer_gates, v3_targets
from rank_v3_development import ranking_score


COURSE = {"id": "ledge-test", "blocks": [{"position": {"x": 0, "y": 63, "z": -1}}],
          "goal": {"min": {"x": 0, "y": 63, "z": -1}, "max": {"x": 0, "y": 63, "z": -1}},
          "spawn": {"position": [.1, 64., -.6]}}
FRAMES = [{"position": [.1, 64., -.6], "tick": 0, "status": "running"},
          {"position": [.8, 58., -2.9], "tick": 1, "status": "fell"}]


def make_ghost(root, checkpoint, name, role, status, *, pose=0, index=0, ticks=2):
    trace, course = root / f"{name}.json", root / f"{name}.course.json"
    frames = [FRAMES[0], {**FRAMES[1], "tick": ticks, "status": status}]
    course.write_text(json.dumps({**COURSE, "id": name}), encoding="utf-8")
    trace.write_text(json.dumps({"checkpoint": checkpoint, "course": name, "action_version": 7, "frames": frames}),
                     encoding="utf-8")
    return {"role": role, "pose": pose, "mode": "sampled", "index": index, "status": status,
            "landings": 2 if status == "success" else 0, "verified_ticks": ticks,
            "trace": trace.name, "course": course.name, "trace_sha256": file_digest(trace),
            "course_sha256": file_digest(course)}


def ghost_course(name, family, *ghosts):
    return {"course": name, "family": family, "stages": 2, "ghosts": ghosts,
            "canonical": {"sampled": {"finishes": 1, "survival": [{"entered": 2, "landed": 1}]}}}


class CampaignPackagingTests(unittest.TestCase):
    def test_v3_confirmation_rejects_tuning_banks_and_incomplete_full_audits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            full = root / "full.json"
            full.write_text(json.dumps({"courses": [
                {"id": "ledge-test", "course_sha256": "abc", "family": "ordinary", "jump_count": 2},
            ]}), encoding="utf-8")
            config = {"suite": {"split": "development", "path": str(root / "tune.json"), "sha256": file_digest(full)}}
            summary = {"courses": []}
            with self.assertRaisesRegex(ValueError, "fixed full development suite"):
                check_v3_confirmation(config, summary, full)
            config["suite"]["path"] = str(full)
            with self.assertRaisesRegex(ValueError, "must contain every course"):
                check_v3_confirmation(config, summary, full)
            summary["courses"] = [{"course": "ledge-test", "course_sha256": "abc", "family": "ordinary", "stages": 2}]
            check_v3_confirmation(config, summary, full)

    def test_final_results_reject_different_accepted_offsets_under_same_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for actor in ACTORS:
                folder = root / actor
                folder.mkdir()
                config = {field: 0 for field in PROTOCOL_FIELDS}
                config.update(samples=100, offsets=1, offset_samples=1, practice_starts=0, prefix_ticks=0,
                              training_updates=0, suite={"split": "final", "sha256": "suite",
                                                        "freeze": {"role": actor, "sha256": "freeze"}})
                course = {"course": "ledge-test", "course_sha256": "original", "poses": [
                    {"pose": 0, "seed": 5, "course_sha256": "original"},
                    {"pose": 1, "seed": 6, "course_sha256": "offset"},
                ], "canonical": {"sampled": {"attempts": 100}, "greedy": {"attempts": 1}},
                    "offset": {"sampled": {"attempts": 1}, "greedy": {"attempts": 1}}}
                (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
                (folder / "summary.json").write_text(json.dumps({"courses": [course]}), encoding="utf-8")
            read_results(root)
            course["poses"][1]["seed"] = 9
            (folder / "summary.json").write_text(json.dumps({"courses": [course]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "suite, freeze, or trial bank differs"):
                read_results(root)

    def test_v3_stop_threshold_is_strict_and_requires_every_family(self):
        families = {family: {"canonical": {"sampled": {"finish_rate": .91}, "greedy": {"finish_rate": .91}},
                             "offset": {"sampled": {"finish_rate": .81}}} for family in FAMILIES}
        summary = {"groups": {"family": families}}
        self.assertTrue(v3_targets(summary)["all_families_exceed_early_stop_target"])
        for mode, boundary in (("sampled", .85), ("greedy", .8)):
            with self.subTest(mode=mode):
                families["beam_takeoff"]["canonical"][mode]["finish_rate"] = boundary
                result = v3_targets(summary)
                self.assertFalse(result["all_families_exceed_early_stop_target"])
                self.assertTrue(result["ordinary_meets_90_percent_target"])
                families["beam_takeoff"]["canonical"][mode]["finish_rate"] = .91
        del families["neo_right"]
        with self.assertRaisesRegex(ValueError, "every route family"):
            v3_targets(summary)

    def test_paired_pose_identity_includes_proposal_seed_and_geometry(self):
        summary = {"courses": [{"course": "ledge-test", "poses": [
            {"pose": 0, "seed": 5, "course_sha256": "abc"},
            {"pose": 2, "seed": 9, "course_sha256": "def"},
        ]}]}
        self.assertEqual([("ledge-test", [(0, 5, "abc"), (2, 9, "def")])], evaluation_pose_keys(summary))

    def test_v3_ranking_uses_ordinary_target_and_weakest_family_pairs(self):
        def scores(unusual, *, ordinary=.92):
            rates = dict(zip(FAMILIES[1:], unusual, strict=True))
            rates["ordinary"] = ordinary
            return {"family_scores": {name: {"sampled": value, "greedy": value, "offset_sampled": value}
                                       for name, value in rates.items()}, "ordinary_meets_90_percent_target": ordinary >= .9,
                    "all_families_exceed_early_stop_target": False}

        uniform = ranking_score(scores([.5] * 6))
        uneven = ranking_score(scores([.1, .1, .7, .7, .7, .7]))
        low_retention = ranking_score(scores([.7] * 6, ordinary=.89))
        self.assertGreater(uniform, uneven)
        self.assertGreater(uniform, low_retention)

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

    def test_ghost_packaging_preserves_preferred_names_when_available(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = {"checkpoint": "policy.pt"}
            summary = {"courses": [
                ghost_course("ordinary", "ordinary", make_ghost(root, "policy.pt", "ordinary", "first-finish", "success")),
                ghost_course("connected", "connected_strange",
                             make_ghost(root, "policy.pt", "connected", "first-finish", "success")),
                ghost_course("beam-miss", "beam_takeoff", make_ghost(root, "policy.pt", "beam-miss", "miss-01", "fell")),
            ]}
            entries = choose(root, config, summary)
            self.assertEqual([row["name"] for row in entries],
                             ["learned-ordinary-finish", "learned-unusual-finish", "learned-remaining-failure"])
            self.assertTrue(all(row["requested_role"] == row["name"] for row in entries))

    def test_ghost_fallback_skips_duplicate_episodes_and_reports_exact_role(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint = root / "policy.pt"
            checkpoint.write_bytes(b"frozen")
            config = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint),
                      "suite": {"split": "final", "freeze": {"role": "candidate"}}}
            ordinary = make_ghost(root, str(checkpoint), "ordinary", "first-finish", "success")
            same_episode = {**make_ghost(root, str(checkpoint), "ordinary-alias", "best", "success", ticks=3),
                            "trace": "unused.json"}
            same_trace = {**ordinary, "role": "best", "index": 3}
            miss = make_ghost(root, str(checkpoint), "beam-miss", "miss-01", "fell")
            offset = make_ghost(root, str(checkpoint), "offset", "offset-finish", "success", pose=3, index=4)
            summary = {"courses": [ghost_course("ordinary", "ordinary", ordinary, same_episode, same_trace, offset),
                                   ghost_course("beam-miss", "beam_takeoff", miss)]}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            destination = root / "package"
            export(root, destination)
            entries = json.loads((destination / "manifest.json").read_bytes())["ghosts"]
            self.assertEqual(len(entries), 3)
            self.assertEqual(len({row["trace_sha256"] for row in entries}), 3)
            fallback = entries[-1]
            self.assertEqual((fallback["name"], fallback["requested_role"], fallback["role"]),
                             ("learned-policy-fallback-01", "learned-unusual-finish", "offset-finish"))
            self.assertEqual((fallback["pose"], fallback["mode"], fallback["index"]), (3, "sampled", 4))
            self.assertIn("evaluation's `offset-finish` recording from sampled attempt 4",
                          (destination / "README.md").read_text(encoding="utf-8"))

    def test_ghost_packaging_does_not_publish_an_incomplete_package(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint = root / "policy.pt"
            checkpoint.write_bytes(b"frozen")
            config = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint),
                      "suite": {"split": "final", "freeze": {"role": "candidate"}}}
            only = make_ghost(root, str(checkpoint), "ordinary", "first-finish", "success")
            summary = {"courses": [ghost_course("ordinary", "ordinary", only, {**only, "role": "best"})]}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            destination = root / "package"
            with self.assertRaisesRegex(ValueError, "expected three distinct Studio-compatible learned-policy ghosts, found 1"):
                export(root, destination)
            self.assertFalse(destination.exists())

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

    def test_sealed_table_preserves_denominators_and_reports_absolute_jump_loss(self):
        metrics = {"greedy": {"finishes": 1, "attempts": 1},
                   "sampled": {"finishes": 3, "attempts": 100,
                               "survival": [{"jump": 1, "entered": 100, "landed": 45},
                                            {"jump": 2, "entered": 45, "landed": 3}]}}
        self.assertEqual(counts(metrics), "1/1 · 3/100")
        self.assertEqual(bottleneck(metrics), "J1 45/100")


if __name__ == "__main__":
    unittest.main()
