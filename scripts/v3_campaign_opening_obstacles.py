"""Certify narrow opening wall and low-ceiling sequences from authored spawn."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from audit_v3_opening_coverage import measure, summarize
from best_recording import geometry_hash
from generate_training_routes import verify_and_build_trace, wrap_deg
from horizon_parkour import Resources, _native
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_alternatives import read_bound
from v2_campaign_courses import challenge_sequence, jump_velocity
from v2_campaign_obstacles import COBBLESTONE, STONE, cell, point, rotate
from v3_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, certify, challenge_evidence, digest, normal_step, obstacle_step,
    rotate_cell, row_for,
)
from v3_campaign_neo_entries import exclusions


OUTPUT = DEFAULT_OUT / "opening-obstacles"
NAMESPACE = 2786759097
MAX_ATTEMPTS = 28
PROFILE = {
    "wall_roof": ("wall_wrap", "low_ceiling"),
    "roof_wall": ("low_ceiling", "wall_wrap"),
    "wall_slalom": ("wall_wrap", "wall_wrap"),
    "roof_diagonal": ("low_ceiling",),
}
PLAN = tuple((profile, item) for item in range(4) for profile in PROFILE)


def opening_step(rng, family, side, first, variant):
    shape, delta, blocks = obstacle_step(rng, family, variant, False, side, first)
    if family == "wall_wrap":
        exit_height = int(rng.choice((-1, -1, 0)))
        delta = (side, -1 if first else exit_height, delta[2])
    elif first:
        delta = (side, delta[1], delta[2])
        blocks.update((side, 3, z) for z in range(1, 4))
        if variant % 2:
            blocks.add((0, 3, 0))
    if first:
        for flank in (-1, 1):
            if family == "wall_wrap" and flank == side:
                # The low guard narrows spawn without obstructing the airborne wrap.
                blocks.add((flank, 1, 0))
                if variant % 2 == 0:
                    blocks.add((flank, 1, 1))
            else:
                depth = 2 if family == "low_ceiling" else 1
                blocks.update((flank, y, z) for y in (0, 1, 2) for z in range(depth + 1))
    return shape, delta, blocks


def construct(index, attempt):
    profile, variant = PLAN[index]
    features = PROFILE[profile]
    rng = np.random.default_rng(np.random.SeedSequence((NAMESPACE, index, attempt)))
    length = (3, 4, 5, 7)[variant]
    side = int(rng.choice((-1, 1)))
    lift, rotation = int(rng.integers(60, 76)), int(rng.integers(4))
    x = y = z = 0
    pads, annotations = [], []
    supports, obstacle = set(), set()
    for stage in range(length):
        feature = features[stage] if stage < len(features) else None
        direction = side if stage % 2 == 0 else -side
        if feature:
            shape, delta, blocks = opening_step(rng, feature, direction, stage == 0, variant)
        else:
            shape, delta, blocks = normal_step(rng, "ordinary", stage, variant, "", False, direction)
        pad = [(x + dx, y, z + dz) for dx, dz in shape]
        if supports.intersection(pad):
            return None
        pads.append(pad)
        supports.update(pad)
        blocked = {(x + bx, y + by, z + bz) for bx, by, bz in blocks}
        obstacle.update(blocked)
        x, y, z = (base + step for base, step in zip(pad[-1], delta, strict=True))
        if feature:
            annotations.append({"jump": stage + 1, "family": feature, "takeoff_pad": pad, "takeoff": pad[-1],
                                "landing": (x, y, z), "side": direction, "obstacle": sorted(blocked)})

    pads.append([(x, y, z)])
    if (x, y, z) in supports:
        return None
    supports.add((x, y, z))
    targets = [pad[0] for pad in pads[1:-1]]
    if (x, y + 1, z) in supports or any((px, py + dy, pz) in supports for px, py, pz in targets for dy in (1, 2)):
        return None
    if any((px, py + dy, pz) in obstacle for px, py, pz in supports for dy in (0, 1, 2)):
        return None

    def world(block):
        return rotate_cell(block, rotation, lift)

    off_x, off_z = rotate(float(rng.choice((-.07, 0., .07))), float(rng.choice((-.12, 0., .12))), rotation)
    course = {
        "format_version": 1, "id": f"v3-train-opening-{profile.replace('_', '-')}-{variant + 1:02d}-j{length}",
        "blocks": sorted(({"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
                          for block in supports | obstacle), key=lambda entry: cell(entry["position"])),
        "spawn": {"position": [.5 + off_x, lift + 1., .5 + off_z],
                  "yaw": wrap_deg(90 * rotation + float(rng.choice((-24, -12, 0, 12, 24)))), "pitch": 0.},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(target)) for target in targets]},
    }
    for feature in annotations:
        feature["side_axis"] = list(rotate(feature["side"], 0, rotation))
        feature["forward_axis"] = list(rotate(0, 1, rotation))
        for key in ("takeoff_pad", "obstacle"):
            feature[key] = [list(world(block)) for block in feature[key]]
        for key in ("takeoff", "landing"):
            feature[key] = list(world(feature[key]))
    opening = annotations[0].copy()
    if len(annotations) > 1:
        opening["sequence"] = annotations
    source = f"v3-train-opening-{profile.replace('_', '-')}-{variant + 1:02d}"
    return course, [[world(block) for block in pad] for pad in pads], source, length, opening


def opening_evidence(sampled, verified):
    course, _, source, length, challenge = sampled
    _, trace, _, _, jumps, _, _ = verified
    return measure({"id": course["id"], "source_template": source, "verified_jumps": jumps,
                    "jump_count": length, "challenge": challenge}, course, trace)


def meets_clearance(evidence, *, takeoff_required=True):
    spawn = evidence["spawn_clearance"][:2]
    launch = evidence["takeoff_clearance"][:2]
    narrow_spawn = all(distance is not None and distance <= .30 for distance in spawn)
    narrow_launch = any(distance is not None and distance <= .30 for distance in launch)
    return narrow_spawn and (narrow_launch or not takeoff_required)


def exposure_geometry():
    denied, dev_sources = exclusions()
    denied.update(row["canonical_geometry_sha256"] for row in read_rows(DEFAULT_OUT / "long-runway-neo/manifest.jsonl"))
    return denied, dev_sources


def generate(folder, resources):
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    completed = {row["sample_index"] for row in entries}
    denied, dev_sources = exposure_geometry()
    denied.update(row["canonical_geometry_sha256"] for row in entries)
    stop = folder / "stop.request"
    missing = []
    for index, (profile, variant) in enumerate(PLAN):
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
            course, _, source, _, feature = sampled
            if source in dev_sources:
                raise ValueError(f"opening source reused in development: {source}")
            shape = canonical_geometry(json_text(course).encode())
            if shape in denied:
                rejected["duplicate"] += 1
                continue
            result = certify(sampled, resources)
            if result is None:
                rejected["native_witness"] += 1
                continue
            verified, actions = result
            evidence = opening_evidence(sampled, verified)
            if not meets_clearance(evidence, takeoff_required=feature["family"] == "low_ceiling"):
                rejected["lateral_clearance"] += 1
                continue
            entry = row_for(folder, "train", feature["family"], index, attempt, sampled, verified, actions,
                            namespace=NAMESPACE)
            entry.update(opening_profile=profile, opening_evidence=evidence)
            entry["tags"].extend(("narrow-opening", profile))
            entries.append(entry)
            denied.add(shape)
            write_text(manifest, "".join(json_text(item, pretty=False) for item in entries))
            print(f"{len(entries)} courses, {entry['id']} attempt {attempt + 1}, rejections {dict(rejected)}", flush=True)
            break
        else:
            missing.append({"profile": profile, "variant": variant + 1, "rejections": dict(rejected)})
            print(f"unfilled {profile} variant {variant + 1}: {dict(rejected)}", flush=True)
    write_json(folder / "generation.json", {"accepted_courses": len(entries), "unfilled_slots": missing})
    if not entries:
        raise ValueError("no opening obstacle witnesses met the lateral-clearance thresholds")


def verify(folder, resources):
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    if not entries or len({row["sample_index"] for row in entries}) != len(entries):
        raise ValueError("expected distinct opening obstacle witnesses")
    groups = defaultdict(list)
    denied, dev_sources = exposure_geometry()
    for row in entries:
        index = row["sample_index"]
        profile, _ = PLAN[index]
        sampled = construct(index, row["candidate_index"])
        if sampled is None:
            raise ValueError(f"failed to regenerate {row['id']}")
        course, pads, source, length, opening = sampled
        raw = read_bound(row["course_file"], row["course_sha256"])
        replay = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        shape = canonical_geometry(raw)
        if (shape in denied or source in dev_sources or row["split"] != "train" or row["seed_namespace"] != NAMESPACE
                or row["family"] != opening["family"] or shape != row["canonical_geometry_sha256"]
                or geometry_hash(course) != row["geometry_sha256"]):
            raise ValueError(f"overlap or inconsistent opening geometry in {row['id']}")
        denied.add(shape)
        verified = verify_and_build_trace(course, row["actions"], resources, min_jump_velocity=jump_velocity(opening))
        rebuilt, trace, run, staged, jumps, mirror, _ = verified
        features = challenge_sequence(opening)
        for item, result in zip(features, challenge_evidence(course, opening, verified, row["actions"], resources),
                                strict=True):
            item["evidence"] = result
        opening["evidence"] = features[0]["evidence"]
        evidence = opening_evidence(sampled, verified)
        if (rebuilt != raw or trace != replay or row["source_template"] != source or row["id"] != course["id"]
                or [[list(block) for block in pad] for pad in pads] != row["solver_waypoints"]
                or length != row["jump_count"] or len(jumps) != length or opening != row["challenge"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or jumps != row["verified_jumps"] or mirror != row["mirrored_ok"] or row["opening_evidence"] != evidence
                or row["opening_profile"] != profile
                or not meets_clearance(evidence, takeoff_required=opening["family"] == "low_ceiling")):
            raise ValueError(f"native opening replay or clearance changed for {row['id']}")
        groups[profile].append(evidence)
        print(f"replayed {row['id']}", flush=True)
    summary = {"courses": len(entries), "profiles": {profile: summarize(rows) for profile, rows in groups.items()},
               "manifest_sha256": digest(manifest.read_bytes()), "runtime_sha256": digest(Path(_native.__file__).read_bytes())}
    write_json(folder / "verification.json", summary)
    print(json.dumps(summary), flush=True)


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
