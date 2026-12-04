import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import parkour_campaign_audit as audit  # noqa: E402


def _make_course(
    course_id: str = "sample",
    *,
    blocks: list[tuple[int, int, int, str]] | None = None,
    spawn_pos: tuple[float, float, float] = (0.5, 64.0, 0.5),
    yaw: float = 0.0,
    pitch: float = 0.0,
    goal_min: tuple[int, int, int] = (2, 64, 7),
    goal_max: tuple[int, int, int] = (3, 64, 8),
    targets: list[tuple[int, int, int]] | None = None,
) -> dict:
    if blocks is None:
        blocks = [
            (0, 63, 0, "minecraft:stone"),
            (0, 63, 1, "minecraft:stone"),
            (1, 63, 4, "minecraft:cobblestone"),
            (2, 64, 7, "minecraft:stone"),
            (2, 64, 8, "minecraft:stone"),
            (3, 64, 7, "minecraft:stone"),
            (3, 64, 8, "minecraft:stone"),
        ]
    if targets is None:
        targets = [(1, 63, 4)]
    return {
        "format_version": 1,
        "id": course_id,
        "blocks": [
            {"position": {"x": x, "y": y, "z": z}, "id": bid}
            for x, y, z, bid in blocks
        ],
        "spawn": {"position": list(spawn_pos), "yaw": yaw, "pitch": pitch},
        "goal": {
            "min": {"x": goal_min[0], "y": goal_min[1], "z": goal_min[2]},
            "max": {"x": goal_max[0], "y": goal_max[1], "z": goal_max[2]},
        },
        "route": {
            "version": 1,
            "targets": [{"x": x, "y": y, "z": z} for x, y, z in targets],
        },
    }


def _apply_d4_and_translate(
    course: dict,
    ax: int,
    az: int,
    bx: int,
    bz: int,
    shift: tuple[int, int, int],
) -> dict:
    dx, dy, dz = shift

    def t_block(x: int, y: int, z: int) -> tuple[int, int, int]:
        tx = ax * x + az * z - (1 if (ax < 0 or az < 0) else 0)
        tz = bx * x + bz * z - (1 if (bx < 0 or bz < 0) else 0)
        return tx + dx, y + dy, tz + dz

    out = copy.deepcopy(course)
    for b in out["blocks"]:
        p = b["position"]
        nx, ny, nz = t_block(p["x"], p["y"], p["z"])
        b["position"] = {"x": nx, "y": ny, "z": nz}

    sx, sy, sz = out["spawn"]["position"]
    out["spawn"]["position"] = [
        ax * sx + az * sz + dx,
        sy + dy,
        bx * sx + bz * sz + dz,
    ]
    rad = math.radians(out["spawn"]["yaw"])
    vx, vz = -math.sin(rad), math.cos(rad)
    tvx, tvz = ax * vx + az * vz, bx * vx + bz * vz
    out["spawn"]["yaw"] = math.degrees(math.atan2(-tvx, tvz))

    g0 = t_block(
        out["goal"]["min"]["x"], out["goal"]["min"]["y"], out["goal"]["min"]["z"]
    )
    g1 = t_block(
        out["goal"]["max"]["x"], out["goal"]["max"]["y"], out["goal"]["max"]["z"]
    )
    out["goal"] = {
        "min": {"x": min(g0[0], g1[0]), "y": g0[1], "z": min(g0[2], g1[2])},
        "max": {"x": max(g0[0], g1[0]), "y": g1[1], "z": max(g0[2], g1[2])},
    }

    if "route" in out:
        new_targets = []
        for t in out["route"]["targets"]:
            nx, ny, nz = t_block(t["x"], t["y"], t["z"])
            new_targets.append({"x": nx, "y": ny, "z": nz})
        out["route"]["targets"] = new_targets
    return out


class CourseFingerprintTests(unittest.TestCase):
    def test_translation_and_eight_dihedral_invariance(self) -> None:
        base = _make_course(yaw=25.0, pitch=12.5)
        base_fp = audit.course_fingerprint(base)

        # Permute block input order as well
        shuffled = copy.deepcopy(base)
        shuffled["blocks"] = list(reversed(shuffled["blocks"]))
        self.assertEqual(audit.course_fingerprint(shuffled), base_fp)

        for _, ax, az, bx, bz in audit._D4_TRANSFORMS:
            transformed = _apply_d4_and_translate(
                base, ax, az, bx, bz, shift=(17, -11, 42)
            )
            self.assertEqual(audit.course_fingerprint(transformed), base_fp)

    def test_sensitivity_to_block_id_spawn_goal_and_target_order(self) -> None:
        base = _make_course(
            blocks=[
                (0, 63, 0, "minecraft:stone"),
                (0, 63, 3, "minecraft:stone"),
                (1, 63, 6, "minecraft:stone"),
                (2, 64, 9, "minecraft:stone"),
            ],
            goal_min=(2, 64, 9),
            goal_max=(2, 64, 9),
            targets=[(0, 63, 3), (1, 63, 6)],
        )
        base_fp = audit.course_fingerprint(base)

        diff_block = copy.deepcopy(base)
        diff_block["blocks"][1]["id"] = "minecraft:cobblestone"
        self.assertNotEqual(audit.course_fingerprint(diff_block), base_fp)

        diff_spawn = copy.deepcopy(base)
        diff_spawn["spawn"]["yaw"] = 45.0
        self.assertNotEqual(audit.course_fingerprint(diff_spawn), base_fp)

        diff_goal = copy.deepcopy(base)
        diff_goal["goal"]["min"] = {"x": 1, "y": 63, "z": 6}
        diff_goal["goal"]["max"] = {"x": 1, "y": 63, "z": 6}
        self.assertNotEqual(audit.course_fingerprint(diff_goal), base_fp)

        diff_target_order = copy.deepcopy(base)
        diff_target_order["route"]["targets"].reverse()
        self.assertNotEqual(audit.course_fingerprint(diff_target_order), base_fp)

    def test_fixture_courses_fingerprint(self) -> None:
        guided_fp, _ = audit.load_course_fingerprint(
            REPO_ROOT / "fixtures" / "courses" / "six-jump-guided.json"
        )
        unguided_fp, _ = audit.load_course_fingerprint(
            REPO_ROOT / "fixtures" / "courses" / "six-jump.json"
        )
        self.assertEqual(len(guided_fp), 64)
        self.assertNotEqual(guided_fp, unguided_fp)


class SplitAuditTests(unittest.TestCase):
    def test_disjoint_splits_pass(self) -> None:
        c_train = _make_course("c_train", goal_min=(2, 64, 7), goal_max=(3, 64, 8))
        c_dev = _make_course(
            "c_dev",
            blocks=[
                (0, 63, 0, "minecraft:stone"),
                (0, 63, 4, "minecraft:stone"),
                (0, 63, 8, "minecraft:stone"),
            ],
            goal_min=(0, 63, 8),
            goal_max=(0, 63, 8),
            targets=[(0, 63, 4)],
        )
        c_final = _make_course(
            "c_final",
            blocks=[
                (0, 63, 0, "minecraft:cobblestone"),
                (2, 63, 3, "minecraft:cobblestone"),
            ],
            goal_min=(2, 63, 3),
            goal_max=(2, 63, 3),
            targets=[],
        )

        res = audit.audit_split_manifests(
            {
                "train": [{"course_id": "c_train", "template_id": "t1", "family": "f1", "course": c_train}],
                "dev": [{"course_id": "c_dev", "template_id": "t2", "family": "f2", "course": c_dev}],
                "final": [{"course_id": "c_final", "template_id": "t3", "family": "f2", "course": c_final}],
            }
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["shared_template_ids"], [])
        self.assertEqual(res["shared_fingerprints"], [])

    def test_detects_shared_template_and_rotated_fingerprint_leak(self) -> None:
        c_train = _make_course("c_train")
        c_dev_rotated = _apply_d4_and_translate(
            c_train, 0, -1, 1, 0, shift=(100, 5, -50)
        )
        c_dev_rotated["id"] = "c_dev_rotated"

        res = audit.audit_split_manifests(
            {
                "train": [{"course_id": "c_train", "template_id": "tpl_a", "family": "f1", "course": c_train}],
                "dev": [{"course_id": "c_dev_rotated", "template_id": "tpl_b", "family": "f1", "course": c_dev_rotated}],
                "final": [{"course_id": "c_final", "template_id": "tpl_a", "family": "f1", "fingerprint": "0" * 64}],
            }
        )
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["shared_template_ids"]), 1)
        self.assertEqual(res["shared_template_ids"][0]["template_id"], "tpl_a")
        self.assertEqual(len(res["shared_fingerprints"]), 1)
        self.assertEqual(res["shared_fingerprints"][0]["splits"], ["dev", "train"])


class AttemptReducerTests(unittest.TestCase):
    def test_canonical_greedy_and_sampled_per_jump_counts(self) -> None:
        rows = [
            # Candidate A, course_1 (3 stages): 1 greedy finish, 100 sampled:
            # 20 fail at jump 1 (landings=0), 30 fail at jump 2 (landings=1),
            # 10 fail at jump 3 (landings=2), 40 finish (landings=3, status=success).
            {"candidate": "cand_a", "course": "c1", "family": "gap", "split": "final", "mode": "greedy", "status": "success", "landings": 3, "stages": 3},
        ]
        for landings, status in [(0, "fell")] * 20 + [(1, "fell")] * 30 + [(2, "fell")] * 10 + [(3, "success")] * 40:
            rows.append(
                {"candidate": "cand_a", "course": "c1", "family": "gap", "split": "final", "mode": "sampled", "status": status, "landings": landings, "stages": 3}
            )
        # Candidate A, course_2 (2 stages): 1 greedy fail (landings=1), 100 sampled (50 fail at j1, 50 finish)
        rows.append({"candidate": "cand_a", "course": "c2", "family": "gap", "split": "final", "mode": "greedy", "status": "fell", "landings": 1, "stages": 2})
        for landings, status in [(0, "fell")] * 50 + [(2, "success")] * 50:
            rows.append(
                {"candidate": "cand_a", "course": "c2", "family": "gap", "split": "final", "mode": "sampled", "status": status, "landings": landings, "stages": 2}
            )

        summary = audit.reduce_attempt_rows(rows)
        cand = summary["candidates"]["cand_a"]

        c1 = cand["by_course"]["c1"]
        self.assertTrue(c1["canonical_counts_ok"])
        self.assertEqual(c1["greedy"]["attempts"], 1)
        self.assertEqual(c1["greedy"]["finishes"], 1)
        self.assertEqual(c1["sampled"]["attempts"], 100)
        self.assertEqual(c1["sampled"]["finishes"], 40)
        self.assertEqual(
            [(j["arrivals"], j["clearances"]) for j in c1["sampled"]["per_jump"]],
            [(100, 80), (80, 50), (50, 40)],
        )

        fam = cand["by_family"]["gap"]
        self.assertEqual(fam["courses"], 2)
        self.assertEqual(fam["canonical_courses"], 2)
        self.assertEqual(fam["greedy"]["attempts"], 2)
        self.assertEqual(fam["greedy"]["finishes"], 1)
        self.assertEqual(fam["sampled"]["attempts"], 200)
        self.assertEqual(fam["sampled"]["finishes"], 90)
        self.assertEqual(
            [(j["arrivals"], j["clearances"]) for j in fam["sampled"]["per_jump"]],
            [(200, 130), (130, 100), (50, 40)],
        )

    def test_cli_smoke_audit_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest_path = tmp_dir / "manifest.json"
            attempts_path = tmp_dir / "attempts.jsonl"
            out_path = tmp_dir / "report.json"

            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "splits": {
                            "train": [
                                {
                                    "course_id": "two-platform-gap",
                                    "template_id": "tpl_two",
                                    "family": "gap",
                                    "course_path": str(
                                        REPO_ROOT / "fixtures" / "courses" / "two-platform-gap.json"
                                    ),
                                }
                            ],
                            "dev": [
                                {
                                    "course_id": "diagonal-jump",
                                    "template_id": "tpl_diag",
                                    "family": "diagonal",
                                    "course_path": str(
                                        REPO_ROOT / "fixtures" / "courses" / "diagonal-jump.json"
                                    ),
                                }
                            ],
                            "final": [
                                {
                                    "course_id": "six-jump-guided",
                                    "template_id": "tpl_six",
                                    "family": "multi",
                                    "course_path": str(
                                        REPO_ROOT / "fixtures" / "courses" / "six-jump-guided.json"
                                    ),
                                }
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            attempts_path.write_text(
                "\n".join(
                    [
                        json.dumps({"candidate": "c1", "course": "six-jump-guided", "mode": "greedy", "status": "success", "landings": 6, "stages": 6}),
                        json.dumps({"candidate": "c1", "course": "six-jump-guided", "mode": "sampled", "status": "fell", "landings": 4, "stages": 6}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rc = audit.main(
                [
                    "audit-campaign",
                    "--manifest",
                    str(manifest_path),
                    "--attempts",
                    str(attempts_path),
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["split_audit"]["passed"])
            c_summary = report["evaluation"]["candidates"]["c1"]["by_course"]["six-jump-guided"]
            self.assertEqual(c_summary["family"], "multi")
            self.assertEqual(c_summary["split"], "final")
            self.assertFalse(c_summary["canonical_counts_ok"])


if __name__ == "__main__":
    unittest.main()
