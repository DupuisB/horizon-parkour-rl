"""Certify connected training sequences that combine a wall, Neo, and roof."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from audit_v3_connected_coverage import entry_measurement, family_of, summary
from best_recording import geometry_hash
from generate_training_routes import target_yaw_deg, verify_and_build_trace, wrap_deg
from horizon_parkour import Resources, _native
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from safe_files import open_shared_read
from v2_campaign_alternatives import read_bound
from v2_campaign_courses import challenge_sequence, jump_velocity
from v2_campaign_obstacles import COBBLESTONE, STONE, cell, point, rotate
from v3_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, certify, challenge_evidence, digest, normal_step, obstacle_step,
    rotate_cell, row_for,
)
from v3_campaign_neo_entries import MIN_LAUNCH_FORWARD, runway_evidence
from v3_campaign_wall_arrivals import approach_step


OUTPUT = DEFAULT_OUT / "connected-sequences"
NAMESPACE = 2897007059
MAX_ATTEMPTS = 32
FAMILY = "connected_strange"
ORDERS = {
    "roof_neo_wall_tail": ("low_ceiling", "neo", "wall_wrap", FAMILY),
    "wall_roof_neo_tail": ("wall_wrap", "low_ceiling", "neo", FAMILY),
    "elbow_neo_wall_roof": (FAMILY, "neo", "wall_wrap", "low_ceiling"),
    "neo_roof_elbow_wall": ("neo", "low_ceiling", FAMILY, "wall_wrap"),
}
LENGTHS_AND_GAPS = ((6, (1, 1, 1)), (7, (2, 1, 1)), (8, (3, 1, 1)), (9, (2, 2, 2)),
                    (10, (3, 2, 2)), (11, (3, 3, 2)), (12, (4, 2, 3)), (12, (2, 4, 3)))
PLAN = tuple((label, ordinal) for ordinal in range(len(LENGTHS_AND_GAPS)) for label in ORDERS)
EXPOSURES = (
    "train/manifest.jsonl", "augment/train/manifest.jsonl", "standalone-obstacles/manifest.jsonl",
    "post-arrival-walls/manifest.jsonl", "long-runway-neo/manifest.jsonl", "long-runway-neo-scale/manifest.jsonl",
    "opening-obstacles/manifest.jsonl", "dev/manifest.jsonl",
)


def layout(index):
    label, ordinal = PLAN[index]
    length, gaps = LENGTHS_AND_GAPS[ordinal]
    order = ORDERS[label]
    stages = [1]
    for gap in gaps:
        stages.append(stages[-1] + gap)
    spacing = (2, *gaps)
    row = index % len(ORDERS)
    if ordinal:
        choices = [stage for stage, family, interval in zip(stages, order, spacing, strict=True)
                   if interval > 1 and family != FAMILY]
        target = choices[(ordinal + row) % len(choices)]
    else:
        target = stages[0] if order[0] != FAMILY else None
    elevation = (-1, 0, 1)[(ordinal + row) % 3]
    direction = (-1, 1)[ordinal // 2 % 2]
    angle = "right_angle" if (ordinal + row) % 2 else "diagonal"
    return length, dict(zip(stages, order, strict=True)), target, elevation, direction, angle


def construct(index, attempt):
    label, ordinal = PLAN[index]
    length, features, target, elevation, entry_side, angle = layout(index)
    rng = np.random.default_rng(np.random.SeedSequence((NAMESPACE, index, attempt)))
    side = 1 if ordinal % 2 == 0 else -1
    lift, rotation = int(rng.integers(60, 76)), int(rng.integers(4))
    neo = "neo_left" if side > 0 else "neo_right"
    pads, annotations = [], []
    supports, obstacle, recovery_floor = set(), set(), set()
    x = y = z = 0
    for stage in range(length):
        feature = features.get(stage)
        family = neo if feature == "neo" else feature
        if family:
            shape, delta, local = obstacle_step(rng, family, ordinal % 4, False, side, False)
            if feature == "neo":
                runway = 2 + ordinal // 2 % 2
                shape = [(0, step) for step in range(runway + 1)]
                local = {(bx, by, bz + runway - 1) for bx, by, bz in local}
                recovery_floor.update(((x - 1, y, z), (x + 1, y, z), (x + entry_side * side, y, z + 1)))
        else:
            shape, delta, local = normal_step(rng, "ordinary", stage, ordinal % 4, "", False, side)
            if target is not None and stage == target - 1:
                shape, delta = approach_step(rng, angle, elevation, entry_side * side, shape)
        pad = [(x + px, y, z + pz) for px, pz in shape]
        if supports.intersection(pad):
            return None
        pads.append(pad)
        supports.update(pad)
        blocks = {(x + bx, y + by, z + bz) for bx, by, bz in local}
        obstacle.update(blocks)
        x, y, z = (base + step for base, step in zip(pad[-1], delta, strict=True))
        if family:
            annotations.append({"jump": stage + 1, "family": family, "takeoff_pad": pad, "takeoff": pad[-1],
                                "landing": (x, y, z), "side": side, "obstacle": sorted(blocks)})

    if (x, y, z) in supports or supports & recovery_floor:
        return None
    pads.append([(x, y, z)])
    supports.add((x, y, z))
    supports.update(recovery_floor)
    targets = [pad[0] for pad in pads[1:-1]]
    if (x, y + 1, z) in supports or any((px, py + dy, pz) in supports for px, py, pz in targets for dy in (1, 2)):
        return None
    if any((px, py + dy, pz) in obstacle for px, py, pz in supports for dy in (0, 1, 2)):
        return None

    def world(block):
        return rotate_cell(block, rotation, lift)

    first = pads[0][1] if len(pads[0]) > 1 else pads[1][0]
    tx, _, tz = world(first)
    yaw = wrap_deg(target_yaw_deg(0, 0, tx, tz) + float(rng.choice((-18, 0, 18))))
    off_x, off_z = rotate(float(rng.choice((-.12, 0., .12))), float(rng.choice((-.12, 0., .12))), rotation)
    course = {
        "format_version": 1, "id": f"v3-train-connected-mixed-{index + 1:02d}-j{length}",
        "blocks": sorted(({"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
                          for block in supports | obstacle), key=lambda entry: cell(entry["position"])),
        "spawn": {"position": [.5 + off_x, lift + 1., .5 + off_z], "yaw": yaw, "pitch": 0.},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(t)) for t in targets]},
    }
    for feature in annotations:
        feature["side_axis"] = list(rotate(feature["side"], 0, rotation))
        feature["forward_axis"] = list(rotate(0, 1, rotation))
        for key in ("takeoff_pad", "obstacle"):
            feature[key] = [list(world(block)) for block in feature[key]]
        for key in ("takeoff", "landing"):
            feature[key] = list(world(feature[key]))
    primary = next(feature.copy() for feature in annotations if feature["family"] == FAMILY)
    primary["sequence"] = annotations
    source = f"v3-train-connected-mixed-{label.replace('_', '-')}-{ordinal + 1:02d}"
    return course, [[world(block) for block in pad] for pad in pads], source, length, primary


def native_entry_evidence(index, sampled, verified):
    _, pads, _, _, challenge = sampled
    _, trace, _, _, jumps, _, _ = verified
    _, _, target, elevation, _, angle = layout(index)
    target_entry = None
    neo_entry = None
    for feature in challenge_sequence(challenge):
        if target is not None and feature["jump"] == target + 1:
            target_entry = entry_measurement({"verified_jumps": jumps}, feature, trace["frames"])
            target_entry.update(family=family_of(feature), jump=target + 1, planned_height=elevation, planned_angle=angle)
        if family_of(feature) == "neo":
            neo_entry = runway_evidence(pads, feature, trace, jumps)
    return {"controlled_entry": target_entry, "neo_runway": neo_entry}


def meets_native_entry(evidence):
    target, neo = evidence["controlled_entry"], evidence["neo_runway"]
    return (neo is not None and len(neo["visited_runway_supports"]) == neo["runway_blocks"] + 1
            and neo["native_launch_forward_velocity"] >= MIN_LAUNCH_FORWARD
            and (target is None or (target["height"] == target["planned_height"]
                                    and target["angle"] >= 40 and target["velocity_angle"] >= 35
                                    and abs(target["lateral_velocity"]) >= .07)))


def exposure_geometry():
    shapes, dev_sources = set(), set()
    for path in EXPOSURES:
        for row in read_rows(DEFAULT_OUT / path):
            shapes.add(row["canonical_geometry_sha256"])
            if row["split"] == "dev":
                dev_sources.add(row["source_template"])
    return shapes, dev_sources


def generate(folder, resources):
    manifest = folder / "manifest.jsonl"
    rows = list(read_rows(manifest))
    completed = {row["sample_index"] for row in rows}
    denied, dev_sources = exposure_geometry()
    denied.update(row["canonical_geometry_sha256"] for row in rows)
    stop = folder / "stop.request"
    missing = []
    for index, (profile, ordinal) in enumerate(PLAN):
        if index in completed:
            continue
        rejected = Counter()
        for attempt in range(MAX_ATTEMPTS):
            if stop.exists():
                return
            sampled = construct(index, attempt)
            if sampled is None:
                rejected["geometry"] += 1
                continue
            course, _, source, _, _ = sampled
            if source in dev_sources:
                raise ValueError(f"connected source reused in development: {source}")
            shape = canonical_geometry(json_text(course).encode())
            if shape in denied:
                rejected["duplicate"] += 1
                continue
            result = certify(sampled, resources)
            if result is None:
                rejected["native_witness"] += 1
                continue
            verified, actions = result
            evidence = native_entry_evidence(index, sampled, verified)
            if not verified[5] or not meets_native_entry(evidence):
                rejected["mirrored_or_entry_proof"] += 1
                continue
            entry = row_for(folder, "train", FAMILY, index, attempt, sampled, verified, actions, namespace=NAMESPACE)
            entry.update(connected_profile=profile, embedded_entries=evidence)
            entry["tags"].extend(("connected-mixed", profile))
            rows.append(entry)
            denied.add(shape)
            write_text(manifest, "".join(json_text(item, pretty=False) for item in rows))
            print(f"{len(rows)}/{len(PLAN)} {entry['id']} {profile} attempt {attempt + 1}: {dict(rejected)}", flush=True)
            break
        else:
            missing.append({"profile": profile, "slot": ordinal + 1, "rejections": dict(rejected)})
            print(f"unfilled {profile} slot {ordinal + 1}: {dict(rejected)}", flush=True)
    write_json(folder / "generation.json", {"accepted_courses": len(rows), "unfilled_slots": missing})
    if not rows:
        raise ValueError("no mixed connected witnesses passed the native entry gate")


def verify(folder, resources):
    manifest = folder / "manifest.jsonl"
    rows = list(read_rows(manifest))
    if not rows or len({row["sample_index"] for row in rows}) != len(rows):
        raise ValueError("expected distinct mixed connected witnesses")
    sources = {}
    for catalog in EXPOSURES:
        with open_shared_read(DEFAULT_OUT / catalog, binary=True) as handle:
            sources[catalog] = file_digest(handle, "sha256").hexdigest()
    denied, dev_sources = exposure_geometry()
    for row in rows:
        index = row["sample_index"]
        profile, _ = PLAN[index]
        sampled = construct(index, row["candidate_index"])
        if sampled is None:
            raise ValueError(f"failed to regenerate {row['id']}")
        course, pads, source, length, challenge = sampled
        raw = read_bound(row["course_file"], row["course_sha256"])
        replay = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        shape = canonical_geometry(raw)
        if (shape in denied or source in dev_sources or row["split"] != "train" or row["seed_namespace"] != NAMESPACE
                or row["family"] != FAMILY or shape != row["canonical_geometry_sha256"]
                or geometry_hash(course) != row["geometry_sha256"]):
            raise ValueError(f"overlap or inconsistent geometry in {row['id']}")
        denied.add(shape)
        verified = verify_and_build_trace(course, row["actions"], resources, min_jump_velocity=jump_velocity(challenge))
        rebuilt, trace, run, staged, jumps, mirror, _ = verified
        features = challenge_sequence(challenge)
        for entry, proof in zip(features, challenge_evidence(course, challenge, verified, row["actions"], resources),
                                strict=True):
            entry["evidence"] = proof
            if entry["family"] == FAMILY:
                challenge["evidence"] = proof
        evidence = native_entry_evidence(index, sampled, verified)
        if (rebuilt != raw or trace != replay or row["source_template"] != source or row["id"] != course["id"]
                or [[list(block) for block in pad] for pad in pads] != row["solver_waypoints"]
                or length != row["jump_count"] or len(jumps) != length or challenge != row["challenge"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or jumps != row["verified_jumps"] or not mirror or mirror != row["mirrored_ok"]
                or row["embedded_entries"] != evidence or row["connected_profile"] != profile
                or not meets_native_entry(evidence)):
            raise ValueError(f"native connected replay or entry proof changed for {row['id']}")
        print(f"replayed {row['id']} {profile}", flush=True)
    for catalog, expected in sources.items():
        with open_shared_read(DEFAULT_OUT / catalog, binary=True) as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise RuntimeError(f"connected separation catalog changed during verification: {catalog}")
    controls = [item for row in rows if (item := row["embedded_entries"]["controlled_entry"])]
    result = {**summary(rows), "manifest_sha256": digest(manifest.read_bytes()),
              "runtime_sha256": digest(Path(_native.__file__).read_bytes()), "mirrored_replays": len(rows),
              "v3_separation_catalogs_sha256": sources,
              "controlled_entry_targets": dict(Counter(item["family"] for item in controls)),
              "controlled_entry_elevations": dict(Counter(item["height"] for item in controls))}
    if controls:
        angles = [item["velocity_angle"] for item in controls]
        speeds = [abs(item["lateral_velocity"]) for item in controls]
        result["controlled_entry_native_velocity_angle"] = [min(angles), max(angles)]
        result["controlled_entry_native_lateral_speed"] = [min(speeds), max(speeds)]
    write_json(folder / "verification.json", result)
    print(json.dumps(result, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    args = parser.parse_args()
    if args.command == "generate":
        OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "worker.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        resources = Resources(str(args.resources.resolve()))
        (generate if args.command == "generate" else verify)(OUTPUT, resources)


if __name__ == "__main__":
    main()
