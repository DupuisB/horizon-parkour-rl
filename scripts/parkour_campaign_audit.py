#!/usr/bin/env python3
"""Standalone parkour campaign evidence audit library and CLI.

This module is intentionally independent of Horizon and evaluator internals.
It provides three composable capabilities:

1. Deterministic Course v1 geometry fingerprinting (`course_fingerprint`,
   `canonicalize_course_geometry`) invariant to 3D integer translation and
   the 8 horizontal dihedral (D4) symmetries of the XZ plane, sensitive to
   block IDs, labeled spawn (feet position, yaw, pitch), goal rectangle, and
   ordered route targets.
2. Split manifest auditing (`audit_split_manifests`) across `train`, `dev`,
   and `final` (or custom) splits to detect shared `template_id`s, shared
   geometry `fingerprint`s, or shared `course_id`s.
3. Evaluator attempt row reduction (`reduce_attempt_rows`) producing
   per-candidate, per-course, per-family, and per-split summaries with
   canonical greedy/sampled finish counts and explicit per-jump arrival and
   clearance counts.

Minimal JSON Schemas (schema_version = 1)
-----------------------------------------

1) Split Manifest (`manifest.json`):
{
  "schema_version": 1,
  "splits": {
    "train": [
      {
        "course_id": "c_001",
        "template_id": "tpl_gap_3",
        "family": "straight_gap",
        "course_path": "courses/train/c_001.json",   // optional if course or fingerprint given
        "course": { ... },                            // optional inline Course v1 object
        "fingerprint": "<64-hex-sha256>"              // optional if course or course_path given
      }
    ],
    "dev": [ ... ],
    "final": [ ... ]
  }
}

2) Evaluator Attempt Row (`attempts.jsonl` or JSON array):
{
  "candidate": "ckpt_0500",       // or "checkpoint"
  "course": "c_001",              // or "course_id"
  "family": "straight_gap",       // optional; resolved from manifest if omitted
  "split": "final",               // optional; resolved from manifest if omitted
  "mode": "greedy",               // "greedy" | "sampled"
  "status": "success",            // "success" indicates a canonical finish
  "finished": true,               // optional; inferred from status == "success" if omitted
  "landings": 6,                  // integer in [0, stages]
  "stages": 6                     // total jumps in course (optional if inferable)
}

3) Audit Report (`report.json`):
{
  "schema_version": 1,
  "split_audit": {
    "schema_version": 1,
    "passed": true,
    "splits": { "<split>": { "count": 0, "unique_templates": 0, "unique_fingerprints": 0, "families": {} } },
    "shared_template_ids": [],
    "shared_fingerprints": [],
    "shared_course_ids": [],
    "errors": []
  },
  "evaluation": {
    "schema_version": 1,
    "expected_greedy_attempts": 1,
    "expected_sampled_attempts": 100,
    "candidates": {
      "<candidate>": {
        "overall": { "courses": 0, "greedy": { ... }, "sampled": { ... }, "per_jump": [ ... ] },
        "by_split": { "<split>": { ... } },
        "by_family": { "<family>": { ... } },
        "by_course": {
          "<course_id>": {
            "course_id": "...", "family": "...", "split": "...", "stages": 6,
            "canonical_counts_ok": true,
            "greedy": {
              "attempts": 1, "finishes": 1, "finish_rate": 1.0,
              "per_jump": [
                {
                  "jump": 1, "arrivals": 1, "clearances": 1,
                  "arrival_rate": 1.0, "clearance_rate": 1.0,
                  "conditional_clearance_rate": 1.0
                }
              ]
            },
            "sampled": { "attempts": 100, "finishes": 85, "finish_rate": 0.85, "per_jump": [ ... ] }
          }
        }
      }
    }
  }
}
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
DEFAULT_EXPECTED_GREEDY = 1
DEFAULT_EXPECTED_SAMPLED = 100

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
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        if best_serialized is None or serialized < best_serialized:
            best_serialized = serialized
            best_payload = payload

    assert best_payload is not None
    return best_payload


def course_fingerprint(course: Mapping[str, Any]) -> str:
    """Compute the deterministic SHA-256 geometry fingerprint of a Course v1 dict."""
    canonical = canonicalize_course_geometry(course)
    serialized = json.dumps(canonical, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_course_fingerprint(path: Path) -> tuple[str, dict[str, Any]]:
    """Load a Course v1 JSON file and return (fingerprint, course_dict)."""
    course = json.loads(path.read_text(encoding="utf-8"))
    return course_fingerprint(course), course


def _resolve_course_path(raw_path: str, base_dir: Path | None) -> Path:
    path = Path(raw_path)
    if not path.is_absolute() and base_dir is not None:
        candidate = base_dir / path
        if candidate.exists():
            return candidate
    return path


def _normalize_manifest_entry(
    entry: Mapping[str, Any],
    split_name: str,
    index: int,
    base_dir: Path | None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    course_obj = entry.get("course")
    raw_path = entry.get("course_path")
    computed_fp: str | None = None

    if isinstance(course_obj, Mapping):
        computed_fp = course_fingerprint(course_obj)
    elif raw_path is not None:
        resolved = _resolve_course_path(str(raw_path), base_dir)
        if not resolved.is_file():
            errors.append(f"{split_name}[{index}]: missing course_path '{resolved}'")
        else:
            computed_fp, course_obj = load_course_fingerprint(resolved)

    given_fp = entry.get("fingerprint")
    if given_fp is not None and computed_fp is not None and str(given_fp) != computed_fp:
        errors.append(
            f"{split_name}[{index}]: fingerprint mismatch "
            f"(given={given_fp}, computed={computed_fp})"
        )

    fingerprint = computed_fp or (str(given_fp) if given_fp is not None else None)
    if fingerprint is None:
        errors.append(
            f"{split_name}[{index}]: must provide 'course', 'course_path', or 'fingerprint'"
        )

    course_id = entry.get("course_id") or entry.get("id")
    if course_id is None and isinstance(course_obj, Mapping):
        course_id = course_obj.get("id")
    if course_id is None and raw_path is not None:
        course_id = Path(str(raw_path)).stem
    if course_id is None:
        course_id = f"{split_name}_{index}"

    template_id = entry.get("template_id")
    family = entry.get("family") or "unknown"

    return (
        {
            "split": split_name,
            "course_id": str(course_id),
            "template_id": str(template_id) if template_id is not None else None,
            "family": str(family),
            "fingerprint": fingerprint,
        },
        errors,
    )


def audit_split_manifests(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit split manifests for shared template IDs, fingerprints, or course IDs."""
    errors: list[str] = []
    split_summaries: dict[str, Any] = {}
    template_index: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    fp_index: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    course_index: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    course_metadata: dict[str, dict[str, str]] = {}

    for split_name, entries in splits.items():
        families: dict[str, int] = defaultdict(int)
        unique_templates: set[str] = set()
        unique_fps: set[str] = set()
        for idx, raw_entry in enumerate(entries):
            norm, entry_errors = _normalize_manifest_entry(raw_entry, split_name, idx, base_dir)
            errors.extend(entry_errors)
            cid = norm["course_id"]
            tid = norm["template_id"]
            fp = norm["fingerprint"]
            fam = norm["family"]

            families[fam] += 1
            course_index[cid][split_name].append(cid)
            course_metadata.setdefault(cid, {"split": split_name, "family": fam})
            if tid is not None:
                unique_templates.add(tid)
                template_index[tid][split_name].append(cid)
            if fp is not None:
                unique_fps.add(fp)
                fp_index[fp][split_name].append(cid)

        split_summaries[split_name] = {
            "count": len(entries),
            "unique_templates": len(unique_templates),
            "unique_fingerprints": len(unique_fps),
            "families": dict(sorted(families.items())),
        }

    shared_templates = [
        {
            "template_id": tid,
            "splits": sorted(by_split.keys()),
            "courses_by_split": {s: sorted(cids) for s, cids in sorted(by_split.items())},
        }
        for tid, by_split in sorted(template_index.items())
        if len(by_split) > 1
    ]
    shared_fingerprints = [
        {
            "fingerprint": fp,
            "splits": sorted(by_split.keys()),
            "courses_by_split": {s: sorted(cids) for s, cids in sorted(by_split.items())},
        }
        for fp, by_split in sorted(fp_index.items())
        if len(by_split) > 1
    ]
    shared_courses = [
        {
            "course_id": cid,
            "splits": sorted(by_split.keys()),
        }
        for cid, by_split in sorted(course_index.items())
        if len(by_split) > 1
    ]

    passed = (
        not errors
        and not shared_templates
        and not shared_fingerprints
        and not shared_courses
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": passed,
        "splits": split_summaries,
        "shared_template_ids": shared_templates,
        "shared_fingerprints": shared_fingerprints,
        "shared_course_ids": shared_courses,
        "errors": errors,
        "_course_metadata": course_metadata,
    }


def _row_is_finished(row: Mapping[str, Any], stages: int | None) -> bool:
    if "finished" in row and row["finished"] is not None:
        return bool(row["finished"])
    if "status" in row and row["status"] is not None:
        return str(row["status"]) == "success"
    if stages is not None and "landings" in row:
        return int(row["landings"]) >= stages
    return False


def _summarize_mode(rows: Sequence[tuple[int, bool]], stages: int) -> dict[str, Any]:
    attempts = len(rows)
    finishes = sum(1 for _, fin in rows if fin)
    per_jump: list[dict[str, Any]] = []
    for jump in range(1, stages + 1):
        arrivals = sum(1 for landings, _ in rows if landings >= jump - 1)
        clearances = sum(1 for landings, fin in rows if landings >= jump or (jump == stages and fin))
        per_jump.append(
            {
                "jump": jump,
                "arrivals": arrivals,
                "clearances": clearances,
                "arrival_rate": (arrivals / attempts) if attempts else 0.0,
                "clearance_rate": (clearances / attempts) if attempts else 0.0,
                "conditional_clearance_rate": (clearances / arrivals) if arrivals else None,
            }
        )
    return {
        "attempts": attempts,
        "finishes": finishes,
        "finish_rate": (finishes / attempts) if attempts else 0.0,
        "per_jump": per_jump,
    }


def _aggregate_course_summaries(course_summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    max_stages = max((int(c["stages"]) for c in course_summaries), default=0)

    def agg_mode(mode_key: str) -> dict[str, Any]:
        attempts = sum(int(c[mode_key]["attempts"]) for c in course_summaries)
        finishes = sum(int(c[mode_key]["finishes"]) for c in course_summaries)
        per_jump: list[dict[str, Any]] = []
        for jump_idx in range(max_stages):
            arrivals = sum(
                int(c[mode_key]["per_jump"][jump_idx]["arrivals"])
                for c in course_summaries
                if jump_idx < len(c[mode_key]["per_jump"])
            )
            clearances = sum(
                int(c[mode_key]["per_jump"][jump_idx]["clearances"])
                for c in course_summaries
                if jump_idx < len(c[mode_key]["per_jump"])
            )
            per_jump.append(
                {
                    "jump": jump_idx + 1,
                    "arrivals": arrivals,
                    "clearances": clearances,
                    "arrival_rate": (arrivals / attempts) if attempts else 0.0,
                    "clearance_rate": (clearances / attempts) if attempts else 0.0,
                    "conditional_clearance_rate": (clearances / arrivals) if arrivals else None,
                }
            )
        return {
            "attempts": attempts,
            "finishes": finishes,
            "finish_rate": (finishes / attempts) if attempts else 0.0,
            "per_jump": per_jump,
        }

    return {
        "courses": len(course_summaries),
        "canonical_courses": sum(1 for c in course_summaries if c["canonical_counts_ok"]),
        "greedy": agg_mode("greedy"),
        "sampled": agg_mode("sampled"),
    }


def reduce_attempt_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    course_metadata: Mapping[str, Mapping[str, str]] | None = None,
    expected_greedy: int = DEFAULT_EXPECTED_GREEDY,
    expected_sampled: int = DEFAULT_EXPECTED_SAMPLED,
) -> dict[str, Any]:
    """Reduce evaluator attempt rows into per-candidate/course/family/split summaries."""
    meta_lookup = course_metadata or {}
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        candidate = str(row.get("candidate") or row.get("checkpoint") or "default")
        course_id = str(row.get("course_id") or row.get("course") or "unknown")
        grouped[candidate][course_id].append(row)

    candidates_out: dict[str, Any] = {}
    for candidate, by_course_rows in sorted(grouped.items()):
        by_course: dict[str, Any] = {}
        by_family_courses: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_split_courses: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for course_id, c_rows in sorted(by_course_rows.items()):
            meta = meta_lookup.get(course_id, {})
            family = str(
                next((r.get("family") for r in c_rows if r.get("family")), None)
                or meta.get("family")
                or "unknown"
            )
            split = str(
                next((r.get("split") for r in c_rows if r.get("split")), None)
                or meta.get("split")
                or "unknown"
            )

            explicit_stages = [int(r["stages"]) for r in c_rows if r.get("stages") is not None]
            if explicit_stages:
                stages = max(explicit_stages)
            else:
                stages = max((int(r.get("landings", 0)) for r in c_rows), default=0)

            greedy_rows: list[tuple[int, bool]] = []
            sampled_rows: list[tuple[int, bool]] = []
            for r in c_rows:
                mode = str(r.get("mode", "sampled"))
                fin = _row_is_finished(r, stages if stages > 0 else None)
                landings = int(r.get("landings", stages if fin else 0))
                if mode == "greedy":
                    greedy_rows.append((landings, fin))
                elif mode == "sampled":
                    sampled_rows.append((landings, fin))
                else:
                    raise ValueError(f"Unsupported attempt mode '{mode}' for {candidate}/{course_id}")

            greedy_summary = _summarize_mode(greedy_rows, stages)
            sampled_summary = _summarize_mode(sampled_rows, stages)
            canonical_ok = (
                greedy_summary["attempts"] == expected_greedy
                and sampled_summary["attempts"] == expected_sampled
            )
            course_summary = {
                "course_id": course_id,
                "family": family,
                "split": split,
                "stages": stages,
                "canonical_counts_ok": canonical_ok,
                "greedy": greedy_summary,
                "sampled": sampled_summary,
            }
            by_course[course_id] = course_summary
            by_family_courses[family].append(course_summary)
            by_split_courses[split].append(course_summary)

        all_courses = list(by_course.values())
        candidates_out[candidate] = {
            "overall": _aggregate_course_summaries(all_courses),
            "by_split": {
                s: _aggregate_course_summaries(cs) for s, cs in sorted(by_split_courses.items())
            },
            "by_family": {
                f: _aggregate_course_summaries(cs) for f, cs in sorted(by_family_courses.items())
            },
            "by_course": by_course,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "expected_greedy_attempts": expected_greedy,
        "expected_sampled_attempts": expected_sampled,
        "candidates": candidates_out,
    }


def _load_manifest_splits(
    manifest_path: Path | None, split_args: Sequence[str]
) -> tuple[dict[str, Sequence[Mapping[str, Any]]], Path | None]:
    if manifest_path is not None:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = raw.get("splits", raw)
        if not isinstance(splits, Mapping):
            raise ValueError(f"Invalid manifest structure in {manifest_path}")
        return splits, manifest_path.parent

    if not split_args:
        raise ValueError("Provide --manifest or at least one --split NAME=PATH")
    splits_out: dict[str, list[Mapping[str, Any]]] = {}
    for item in split_args:
        if "=" not in item:
            raise ValueError(f"Invalid --split '{item}'; expected NAME=PATH")
        name, path_str = item.split("=", 1)
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "courses" in data:
            entries = data["courses"]
        elif isinstance(data, list):
            entries = data
        else:
            raise ValueError(f"Split file '{path_str}' must be a JSON list or {{'courses': [...]}}")
        splits_out[name] = entries
    return splits_out, None


def _load_attempt_rows(path: Path) -> list[Mapping[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _emit_json(payload: Mapping[str, Any], out_path: Path | None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_fp = sub.add_parser("fingerprint", help="Compute Course v1 geometry fingerprint(s)")
    p_fp.add_argument("courses", nargs="+", type=Path)

    p_splits = sub.add_parser("audit-splits", help="Audit split manifests for leaks")
    p_splits.add_argument("--manifest", type=Path)
    p_splits.add_argument("--split", action="append", default=[], metavar="NAME=PATH")
    p_splits.add_argument("--out", type=Path)
    p_splits.add_argument("--allow-leaks", action="store_true")

    p_reduce = sub.add_parser("reduce-attempts", help="Reduce evaluator attempt rows")
    p_reduce.add_argument("--attempts", type=Path, required=True)
    p_reduce.add_argument("--manifest", type=Path)
    p_reduce.add_argument("--split", action="append", default=[], metavar="NAME=PATH")
    p_reduce.add_argument("--expected-greedy", type=int, default=DEFAULT_EXPECTED_GREEDY)
    p_reduce.add_argument("--expected-sampled", type=int, default=DEFAULT_EXPECTED_SAMPLED)
    p_reduce.add_argument("--out", type=Path)

    p_camp = sub.add_parser("audit-campaign", help="Run split audit and attempt reduction")
    p_camp.add_argument("--manifest", type=Path)
    p_camp.add_argument("--split", action="append", default=[], metavar="NAME=PATH")
    p_camp.add_argument("--attempts", type=Path, required=True)
    p_camp.add_argument("--expected-greedy", type=int, default=DEFAULT_EXPECTED_GREEDY)
    p_camp.add_argument("--expected-sampled", type=int, default=DEFAULT_EXPECTED_SAMPLED)
    p_camp.add_argument("--out", type=Path)
    p_camp.add_argument("--allow-leaks", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "fingerprint":
        results = []
        for path in args.courses:
            fp, course = load_course_fingerprint(path)
            results.append(
                {
                    "path": str(path),
                    "course_id": course.get("id"),
                    "fingerprint": fp,
                }
            )
        _emit_json({"schema_version": SCHEMA_VERSION, "courses": results}, None)
        return 0

    if args.command == "audit-splits":
        splits, base_dir = _load_manifest_splits(args.manifest, args.split)
        audit = audit_split_manifests(splits, base_dir=base_dir)
        audit.pop("_course_metadata", None)
        _emit_json(audit, args.out)
        return 0 if (audit["passed"] or args.allow_leaks) else 1

    if args.command == "reduce-attempts":
        course_meta: Mapping[str, Mapping[str, str]] | None = None
        if args.manifest is not None or args.split:
            splits, base_dir = _load_manifest_splits(args.manifest, args.split)
            audit = audit_split_manifests(splits, base_dir=base_dir)
            course_meta = audit.get("_course_metadata", {})
        rows = _load_attempt_rows(args.attempts)
        summary = reduce_attempt_rows(
            rows,
            course_metadata=course_meta,
            expected_greedy=args.expected_greedy,
            expected_sampled=args.expected_sampled,
        )
        _emit_json(summary, args.out)
        return 0

    if args.command == "audit-campaign":
        splits, base_dir = _load_manifest_splits(args.manifest, args.split)
        audit = audit_split_manifests(splits, base_dir=base_dir)
        course_meta = audit.pop("_course_metadata", {})
        rows = _load_attempt_rows(args.attempts)
        evaluation = reduce_attempt_rows(
            rows,
            course_metadata=course_meta,
            expected_greedy=args.expected_greedy,
            expected_sampled=args.expected_sampled,
        )
        report = {
            "schema_version": SCHEMA_VERSION,
            "split_audit": audit,
            "evaluation": evaluation,
        }
        _emit_json(report, args.out)
        return 0 if (audit["passed"] or args.allow_leaks) else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
