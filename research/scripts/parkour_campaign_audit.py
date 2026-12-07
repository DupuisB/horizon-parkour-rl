#!/usr/bin/env python3
"""Compare labeled Course v1 geometry across translations, rotations, and reflections."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = 1


# 8 dihedral (D4) symmetries of the horizontal XZ plane:
# (name, ax, az, bx, bz) representing [[ax, az], [bx, bz]].
_D4_TRANSFORMS: tuple[tuple[str, int, int, int, int], ...] = (
    ("rot0", 1, 0, 0, 1),
    ("rot90", 0, -1, 1, 0),
    ("rot180", -1, 0, 0, -1),
    ("rot270", 0, 1, -1, 0),
    ("flip_x", -1, 0, 0, 1),
    ("flip_z", 1, 0, 0, -1),
    ("flip_diag", 0, 1, 1, 0),
    ("flip_antidiag", 0, -1, -1, 0),
)


def _clean_float(value: float, digits: int = 9) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _normalize_yaw_deg(yaw: float) -> float:
    wrapped = ((float(yaw) + 180.0) % 360.0) - 180.0
    cleaned = _clean_float(wrapped)
    if cleaned >= 180.0 or cleaned < -180.0:
        cleaned = -180.0
    return 0.0 if cleaned == 0.0 else cleaned


def _transform_block_xz(
    x: int, z: int, ax: int, az: int, bx: int, bz: int
) -> tuple[int, int]:
    tx = ax * x + az * z - (1 if (ax < 0 or az < 0) else 0)
    tz = bx * x + bz * z - (1 if (bx < 0 or bz < 0) else 0)
    return tx, tz


def _transform_point_xz(
    px: float, pz: float, ax: int, az: int, bx: int, bz: int
) -> tuple[float, float]:
    return ax * px + az * pz, bx * px + bz * pz


def _transform_yaw(yaw_deg: float, ax: int, az: int, bx: int, bz: int) -> float:
    # Course v1 yaw: 0 faces +Z (0, 1), +90 faces -X (-1, 0).
    rad = math.radians(float(yaw_deg))
    vx = -math.sin(rad)
    vz = math.cos(rad)
    tvx = ax * vx + az * vz
    tvz = bx * vx + bz * vz
    return _normalize_yaw_deg(math.degrees(math.atan2(-tvx, tvz)))


def canonicalize_course_geometry(course: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical translation- and D4-invariant Course v1 geometry dict."""
    if type(course.get("format_version")) is not int or course["format_version"] != 1:
        raise ValueError("Expected Course format version 1.")
    raw_blocks = course.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise ValueError("Course v1 'blocks' must be a non-empty list.")
    if "spawn" not in course or "goal" not in course:
        raise ValueError("Course v1 must include 'spawn' and 'goal'.")

    blocks = [
        (
            int(b["position"]["x"]),
            int(b["position"]["y"]),
            int(b["position"]["z"]),
            str(b["id"]),
        )
        for b in raw_blocks
    ]
    spawn = course["spawn"]
    sx, sy, sz = (float(c) for c in spawn["position"])
    yaw = float(spawn["yaw"])
    pitch = _clean_float(float(spawn["pitch"]))

    goal = course["goal"]
    gmin = goal["min"]
    gmax = goal["max"]
    gx0, gy0, gz0 = int(gmin["x"]), int(gmin["y"]), int(gmin["z"])
    gx1, gy1, gz1 = int(gmax["x"]), int(gmax["y"]), int(gmax["z"])

    route = course.get("route")
    raw_targets = route.get("targets", []) if isinstance(route, Mapping) else []
    targets = [(int(t["x"]), int(t["y"]), int(t["z"])) for t in raw_targets]

    best_serialized: str | None = None
    best_payload: dict[str, Any] | None = None

    for _, ax, az, bx, bz in _D4_TRANSFORMS:
        t_blocks = []
        for x, y, z, bid in blocks:
            tx, tz = _transform_block_xz(x, z, ax, az, bx, bz)
            t_blocks.append((tx, y, tz, bid))

        min_x = min(b[0] for b in t_blocks)
        min_y = min(b[1] for b in t_blocks)
        min_z = min(b[2] for b in t_blocks)

        norm_blocks = sorted(
            [x - min_x, y - min_y, z - min_z, bid] for x, y, z, bid in t_blocks
        )

        tsx, tsz = _transform_point_xz(sx, sz, ax, az, bx, bz)
        norm_spawn = {
            "position": [
                _clean_float(tsx - min_x),
                _clean_float(sy - min_y),
                _clean_float(tsz - min_z),
            ],
            "yaw": _transform_yaw(yaw, ax, az, bx, bz),
            "pitch": pitch,
        }

        tgx0, tgz0 = _transform_block_xz(gx0, gz0, ax, az, bx, bz)
        tgx1, tgz1 = _transform_block_xz(gx1, gz1, ax, az, bx, bz)
        norm_goal = {
            "min": [min(tgx0, tgx1) - min_x, gy0 - min_y, min(tgz0, tgz1) - min_z],
            "max": [max(tgx0, tgx1) - min_x, gy1 - min_y, max(tgz0, tgz1) - min_z],
        }

        norm_targets = []
        for tx, ty, tz in targets:
            ntx, ntz = _transform_block_xz(tx, tz, ax, az, bx, bz)
            norm_targets.append([ntx - min_x, ty - min_y, ntz - min_z])

        payload = {
            "blocks": norm_blocks,
            "spawn": norm_spawn,
            "goal": norm_goal,
            "targets": norm_targets,
        }
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)
        if best_serialized is None or serialized < best_serialized:
            best_serialized = serialized
            best_payload = payload

    assert best_payload is not None
    return best_payload


def course_fingerprint(course: Mapping[str, Any]) -> str:
    """Compute the deterministic SHA-256 geometry fingerprint of a Course v1 dict."""
    canonical = canonicalize_course_geometry(course)
    serialized = json.dumps(canonical, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_course_fingerprint(path: Path) -> tuple[str, dict[str, Any]]:
    """Load a Course v1 JSON file and return (fingerprint, course_dict)."""
    course = json.loads(path.read_text(encoding="utf-8"))
    return course_fingerprint(course), course


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprint = commands.add_parser("fingerprint", help="Compute Course v1 fingerprints")
    fingerprint.add_argument("courses", nargs="+", type=Path)
    args = parser.parse_args(argv)

    results = []
    for path in args.courses:
        try:
            digest, course = load_course_fingerprint(path)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(f"{path}: {error}")
        results.append({"path": str(path), "course_id": course.get("id"), "fingerprint": digest})
    print(json.dumps({"schema_version": SCHEMA_VERSION, "courses": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
