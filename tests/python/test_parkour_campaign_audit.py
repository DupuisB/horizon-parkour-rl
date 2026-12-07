import copy
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "research/scripts"))

import parkour_campaign_audit as audit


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


    def test_cli_reports_matching_library_fingerprint(self) -> None:
        fixture = REPO_ROOT / "fixtures" / "courses" / "six-jump-guided.json"
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(audit.main(["fingerprint", str(fixture)]), 0)
        result, = json.loads(output.getvalue())["courses"]
        self.assertEqual(result["course_id"], "six-jump-guided")
        self.assertEqual(result["fingerprint"], audit.load_course_fingerprint(fixture)[0])


if __name__ == "__main__":
    unittest.main()
