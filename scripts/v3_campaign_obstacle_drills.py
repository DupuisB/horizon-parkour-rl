"""Extract and independently verify short, train-only obstacle courses."""

import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
import json
from pathlib import Path
from random import Random

from generate_training_routes import target_yaw_deg, verify_and_build_trace
from horizon_parkour import Resources
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_json, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from safe_files import open_shared_read
from v2_campaign_alternatives import read_bound
from v2_campaign_courses import digest
from v2_campaign_obstacles import cell, point
from v3_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, ROOT, certify, challenge_evidence, challenge_sequence, row_for, v3_exclusions,
)


FAMILIES = ("connected_strange", "wall_wrap", "neo_left", "neo_right")
PLACEMENTS = {"opening": (0, 2), "interior": (1, 3)}
DEFAULT_BANKS = (DEFAULT_OUT / "train/manifest.jsonl", DEFAULT_OUT / "augment/train/manifest.jsonl")
DEFAULT_DRILLS = DEFAULT_OUT / "standalone-obstacles"
NAMESPACE = 2491854269
PARENT_FIELDS = ("id", "family", "split", "source_template", "course_file", "course_sha256", "jump_count",
                 "canonical_geometry_sha256", "solver_waypoints", "challenge")


def entry_lateral(pads, feature):
    jump = feature["jump"]
    arrival, departure = pads[jump - 1][0], pads[jump - 2][-1]
    sx, sz = feature["side_axis"]
    return (arrival[0] - departure[0]) * sx + (arrival[2] - departure[2]) * sz


def eligible(parent):
    """Keep one annotated movement and require a genuinely lateral Neo arrival for interior cases."""
    features = {entry["jump"]: entry for entry in challenge_sequence(parent.get("challenge"))}
    for jump, feature in features.items():
        family = feature["family"]
        if family not in FAMILIES or jump >= parent["jump_count"] or jump + 1 in features:
            continue
        yield {"parent_id": parent["id"], "source_jump": jump, "family": family, "placement": "opening",
               "entry_lateral_blocks": None}
        if jump == 1 or jump - 1 in features:
            continue
        lateral = entry_lateral(parent["solver_waypoints"], feature)
        if family.startswith("neo_") and lateral == 0:
            continue
        yield {"parent_id": parent["id"], "source_jump": jump, "family": family, "placement": "interior",
               "entry_lateral_blocks": lateral}


def crop(parent, course, plan):
    if plan not in eligible(parent):
        raise ValueError(f"ineligible obstacle crop from {parent['id']}")
    preceding, length = PLACEMENTS[plan["placement"]]
    jump = plan["source_jump"]
    first = jump - preceding - 1
    pads = [list(map(tuple, pad)) for pad in parent["solver_waypoints"][first:first + length + 1]]
    if len(pads) != length + 1 or any(not pad for pad in pads):
        raise ValueError(f"missing obstacle crop waypoints on {parent['id']}")
    feature = deepcopy(next(item for item in challenge_sequence(parent["challenge"]) if item["jump"] == jump))
    feature.pop("evidence", None)
    feature["jump"] = preceding + 1
    required = {item for pad in pads for item in pad} | {tuple(item) for item in feature["obstacle"]}
    keep = [block for block in course["blocks"] if cell(block["position"]) in required]
    if len(keep) != len(required):
        raise ValueError(f"parent geometry omits an obstacle crop block on {parent['id']}")
    x, y, z = pads[0][0]
    goal = point(pads[-1][0])
    if first == 0:
        spawn = course["spawn"]
    else:
        tx, _, tz = pads[0][1] if len(pads[0]) > 1 else pads[1][0]
        spawn = {"position": [x + .5, y + 1., z + .5], "yaw": target_yaw_deg(x, z, tx, tz), "pitch": 0.}
    base_id = parent["id"].removeprefix("v3-train-")
    short = {
        "format_version": 1, "id": f"v3-drill-{base_id}-{plan['placement']}-{jump:02d}",
        "blocks": keep, "spawn": spawn, "goal": {"min": goal, "max": goal},
        "route": {"version": 1, "targets": [point(pad[0]) for pad in pads[1:-1]]},
    }
    return short, pads, parent["source_template"], length, feature


def make_catalog(banks, seed, quota):
    parent_rows = {}
    hashes = {}
    for path in banks:
        with open_shared_read(path, binary=True) as handle:
            raw = handle.read()
        hashes[str(path.resolve())] = digest(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            if row["split"] != "train" or not row["source_template"].startswith("v3-train-"):
                raise ValueError(f"expected primary v3 train witnesses in {path}")
            if row.get("challenge"):
                parent_rows[row["id"]] = {key: row[key] for key in PARENT_FIELDS}

    by_kind = defaultdict(list)
    for row in sorted(parent_rows.values(), key=lambda row: row["id"]):
        for plan in eligible(row):
            by_kind[plan["family"], plan["placement"]].append(plan)

    rng = Random(seed)
    plans = []
    for family in FAMILIES:
        for placement in PLACEMENTS:
            candidates = by_kind[family, placement]
            rng.shuffle(candidates)
            if family.startswith("neo_") and placement == "interior":
                signs = {False: deque(), True: deque()}
                for plan in candidates:
                    signs[plan["entry_lateral_blocks"] > 0].append(plan)
                candidates = []
                while signs[False] or signs[True]:
                    for group in signs.values():
                        if group:
                            candidates.append(group.popleft())
            if len(candidates) < quota:
                raise ValueError(f"only {len(candidates)} eligible parents for {family}/{placement}")
            plans.extend(candidates[:quota * 12])
    parent_ids = {plan["parent_id"] for plan in plans}
    return {"parents": {key: row for key, row in parent_rows.items() if key in parent_ids}, "plans": plans,
            "manifest_sha256": hashes, "seed": seed, "quota": quota}


def exclusions():
    shapes = v3_exclusions()
    dev_sources = set()
    for path in (*DEFAULT_BANKS, DEFAULT_OUT / "dev/manifest.jsonl"):
        for row in read_rows(path):
            shapes.add(row["canonical_geometry_sha256"])
            if row["split"] == "dev":
                dev_sources.add(row["source_template"])
    return shapes, dev_sources


def current_parent(parent):
    raw = read_bound(parent["course_file"], parent["course_sha256"])
    if (parent["split"] != "train" or not parent["source_template"].startswith("v3-train-")
            or canonical_geometry(raw) != parent["canonical_geometry_sha256"]):
        raise ValueError(f"parent identity changed for {parent['id']}")
    course = json.loads(raw)
    if course["id"] != parent["id"]:
        raise ValueError(f"wrong course ID for {parent['id']}")
    return course


def generate(folder, catalog, resources):
    manifest = folder / "manifest.jsonl"
    rows = list(read_rows(manifest))
    used_ids = {row["id"] for row in rows}
    denied, dev_sources = exclusions()
    denied.update(row["canonical_geometry_sha256"] for row in rows)
    counts = Counter((row["family"], row["parent_crop"]["placement"]) for row in rows)
    groups = defaultdict(deque)
    for plan in catalog["plans"]:
        groups[plan["family"], plan["placement"]].append(plan)
    stop = folder / "stop.request"
    for size in range(1, catalog["quota"] + 1):
        for kind, plans in groups.items():
            while counts[kind] < size and plans:
                if stop.exists():
                    return
                plan = plans.popleft()
                parent = catalog["parents"][plan["parent_id"]]
                if parent["source_template"] in dev_sources:
                    raise ValueError(f"parent source also occurs in development: {parent['id']}")
                sampled = crop(parent, current_parent(parent), plan)
                course = sampled[0]
                identity = canonical_geometry(json_text(course).encode())
                if course["id"] in used_ids or identity in denied:
                    continue
                result = certify(sampled, resources)
                if result is None:
                    continue
                verified, actions = result
                row = row_for(folder, "train", kind[0], len(rows), 0, sampled, verified, actions, namespace=NAMESPACE)
                row["parent_crop"] = {**plan, "course_sha256": parent["course_sha256"],
                                      "canonical_geometry_sha256": parent["canonical_geometry_sha256"]}
                row["tags"].extend(("standalone-obstacle", kind[1]))
                rows.append(row)
                used_ids.add(row["id"])
                denied.add(identity)
                counts[kind] += 1
                write_text(manifest, "".join(json_text(item, pretty=False) for item in rows))
                print(f"{row['id']} {kind[0]} {kind[1]} {row['native_ticks']} ticks", flush=True)
    expected = {(family, placement): catalog["quota"] for family in FAMILIES for placement in PLACEMENTS}
    if counts != expected:
        raise ValueError(f"standalone campaign did not fill its quotas: {dict(counts)}")


def verify(folder, catalog, resources):
    manifest = folder / "manifest.jsonl"
    rows = list(read_rows(manifest))
    counts = Counter((row["family"], row["parent_crop"]["placement"]) for row in rows)
    expected = {(family, placement): catalog["quota"] for family in FAMILIES for placement in PLACEMENTS}
    if counts != expected or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"unexpected standalone witness counts: {dict(counts)}")
    denied, dev_sources = exclusions()
    for row in rows:
        derivation = row["parent_crop"]
        plan = {key: derivation[key] for key in ("parent_id", "source_jump", "family", "placement", "entry_lateral_blocks")}
        parent = catalog["parents"][plan["parent_id"]]
        if (plan not in catalog["plans"] or row["split"] != "train" or row["seed_namespace"] != NAMESPACE
                or derivation["course_sha256"] != parent["course_sha256"]
                or derivation["canonical_geometry_sha256"] != parent["canonical_geometry_sha256"]):
            raise ValueError(f"standalone parent changed for {row['id']}")
        course, pads, source, length, feature = crop(parent, current_parent(parent), plan)
        raw = read_bound(row["course_file"], row["course_sha256"])
        replay = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        shape = canonical_geometry(raw)
        if shape in denied or source in dev_sources or shape != row["canonical_geometry_sha256"]:
            raise ValueError(f"duplicate standalone geometry or leaked source for {row['id']}")
        denied.add(shape)
        verified = verify_and_build_trace(course, row["actions"], resources)
        rebuilt_course, rebuilt_replay, run, staged, jumps, mirrored, _ = verified
        feature["evidence"], = challenge_evidence(course, feature, verified, row["actions"], resources)
        if (raw != rebuilt_course or replay != rebuilt_replay or source != row["source_template"]
                or course["id"] != row["id"] or row["family"] != plan["family"] or length != row["jump_count"]
                or [[list(cell) for cell in pad] for pad in pads] != row["solver_waypoints"]
                or jumps != row["verified_jumps"] or len(jumps) != length or feature != row["challenge"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or mirrored != row["mirrored_ok"]):
            raise ValueError(f"native standalone replay changed for {row['id']}")
    summary = {"courses": len(rows), "manifest_sha256": digest(manifest.read_bytes()),
               "families": {family: {p: counts[family, p] for p in PLACEMENTS} for family in FAMILIES},
               "source_templates": len({row["source_template"] for row in rows}),
               "parent_manifests_sha256": catalog["manifest_sha256"],
               "neo_interior_entry_lateral_blocks": {
                   family: sorted({row["parent_crop"]["entry_lateral_blocks"] for row in rows
                                   if row["family"] == family and row["parent_crop"]["placement"] == "interior"})
                   for family in ("neo_left", "neo_right")}}
    write_json(folder / "verification.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--out", type=Path, default=DEFAULT_DRILLS)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--per-cell", type=int, default=4)
    parser.add_argument("--seed", type=int, default=NAMESPACE)
    args = parser.parse_args()
    folder = args.out.resolve()
    if not folder.is_relative_to(DEFAULT_DRILLS) or args.per_cell < 1:
        parser.error(f"provide an output directory under {DEFAULT_DRILLS} and a positive per-cell quota")
    if args.command == "generate":
        folder.mkdir(parents=True, exist_ok=True)
    catalog_path = folder / "parents.json"
    with (folder / "worker.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if catalog_path.exists():
            catalog = read_json(catalog_path)
        elif args.command == "generate":
            catalog = make_catalog(DEFAULT_BANKS, args.seed, args.per_cell)
            write_json(catalog_path, catalog, replace=False)
        else:
            parser.error("generate a parent catalog before verifying")
        resources = Resources(str(args.resources.resolve()))
        (generate if args.command == "generate" else verify)(folder, catalog, resources)


if __name__ == "__main__":
    main()
