"""Build paired, native-verified Neo courses with longer post-landing approaches."""

import argparse
from collections import Counter, defaultdict
import json
from math import atan2, degrees
from pathlib import Path

import numpy as np

from best_recording import geometry_hash
from generate_training_routes import target_yaw_deg, verify_and_build_trace, wrap_deg
from horizon_parkour import Resources, _native
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_alternatives import read_bound
from v2_campaign_obstacles import COBBLESTONE, STONE, cell, point, rotate
from v3_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, certify, challenge_evidence, digest, normal_step, obstacle_step,
    rotate_cell, row_for,
)
from v3_campaign_wall_arrivals import approach_step, arrival_evidence, known_geometry, projection


OUTPUT = DEFAULT_OUT / "long-runway-neo"
NAMESPACE = 2338815107
SCALE_OUTPUT = DEFAULT_OUT / "long-runway-neo-scale"
SCALE_NAMESPACE = 2650275597
MAX_ATTEMPTS = 24
MIN_LAUNCH_FORWARD = .19
FAMILIES = ("neo_left", "neo_right")
# Arrival class, relative input direction, runway distance in blocks, arrival elevation.
PAIR_PLAN = (
    ("opposed_fast", -1, 2, 1), ("flank_fast", 1, 2, 0), ("oblique", -1, 2, -1),
    ("opposed_fast", -1, 3, 0), ("flank_fast", 1, 3, 1), ("oblique", 1, 3, 0),
    ("opposed_fast", -1, 2, -1), ("opposed_fast", -1, 3, 1),
)
SCALE_PLAN = tuple(
    ("diagonal" if wave % 2 else "opposed_fast", 1 if wave == 3 else -1, runway, elevation)
    for wave in range(5) for runway in (2, 3) for elevation in (-1, 0, 1)
)


def construct(index, family, attempt, *, expanded=False):
    plan, namespace = (SCALE_PLAN, SCALE_NAMESPACE) if expanded else (PAIR_PLAN, NAMESPACE)
    arrival_class, incoming, runway, height = plan[index]
    rng = np.random.default_rng(np.random.SeedSequence((namespace, index, attempt)))
    side = 1 if family == "neo_left" else -1
    length = 4 + index % (4 if expanded else 2)
    obstacle_stage = 1 + int(rng.integers(min(3, length - 2) if expanded else 2))
    lift, rotation = int(rng.integers(60, 76)), int(rng.integers(4))
    ordinary_steps = [normal_step(rng, family, stage, index % 4, "", False, 1) for stage in range(length)]
    _, neo_delta, wall = obstacle_step(rng, family, index % 4, False, 1, False)
    x = y = z = 0
    pads = []
    supports, recovery_floor, obstacle = set(), set(), set()
    for stage, (shape, delta, _) in enumerate(ordinary_steps):
        if stage == obstacle_stage:
            shape = [(0, step) for step in range(runway + 1)]
            delta = neo_delta
            obstacle.update((x + bx, y + by, z + bz + runway - 1) for bx, by, bz in wall)
            recovery_floor.update(((x - 1, y, z), (x + 1, y, z), (x + incoming, y, z + 1)))
        elif stage == obstacle_stage - 1:
            profile = arrival_class if arrival_class in ("oblique", "diagonal") else "right_angle"
            shape, delta = approach_step(rng, profile, height, incoming, shape)
        elif stage == length - 1 and side < 0:
            # Matched mirrored approaches with a distinct final jump, so the two
            # geometry hashes stay separate while their source template is shared.
            delta = (delta[0], delta[1], 3 if delta[2] == 2 else 2)
        pad = [(x + px, y, z + pz) for px, pz in shape]
        if supports.intersection(pad):
            return None
        pads.append(pad)
        supports.update(pad)
        x, y, z = (base + offset for base, offset in zip(pad[-1], delta, strict=True))
    if (x, y, z) in supports:
        return None
    pads.append([(x, y, z)])
    supports.add((x, y, z))
    if supports & recovery_floor:
        return None
    supports.update(recovery_floor)
    targets = [pad[0] for pad in pads[1:-1]]
    if (x, y + 1, z) in supports or any((tx, ty + dy, tz) in supports for tx, ty, tz in targets for dy in (1, 2)):
        return None
    if any((px, py + dy, pz) in obstacle for px, py, pz in supports for dy in (0, 1, 2)):
        return None

    def world(position):
        px, py, pz = position
        return rotate_cell((px * side, py, pz), rotation, lift)

    off_x, off_z = rotate(side * float(rng.choice((-.10, 0., .10))), float(rng.choice((-.12, 0., .12))), rotation)
    ahead = pads[0][1] if len(pads[0]) > 1 else pads[1][0]
    tx, _, tz = world(ahead)
    yaw = wrap_deg(target_yaw_deg(0, 0, tx, tz) + side * float(rng.choice((-12, 0, 12))))
    bank_id = "neo-entry-scale" if expanded else "neo-entry"
    course = {
        "format_version": 1, "id": f"v3-train-{bank_id}-{index + 1:02d}-{family.removeprefix('neo_')}-j{length}",
        "blocks": sorted(({"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
                          for block in supports | obstacle), key=lambda entry: cell(entry["position"])),
        "spawn": {"position": [.5 + off_x, lift + 1., .5 + off_z], "yaw": yaw, "pitch": 0.},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(target)) for target in targets]},
    }
    neo_pad = pads[obstacle_stage]
    challenge = {
        "jump": obstacle_stage + 1, "family": family, "takeoff_pad": [list(world(block)) for block in neo_pad],
        "takeoff": list(world(neo_pad[-1])), "landing": list(world(pads[obstacle_stage + 1][0])),
        "side": side, "obstacle": [list(world(block)) for block in sorted(obstacle)],
        "side_axis": list(rotate(side, 0, rotation)), "forward_axis": list(rotate(0, 1, rotation)),
    }
    source = f"v3-train-{bank_id}-{arrival_class.replace('_', '-')}-{index + 1:02d}"
    return course, [[world(block) for block in pad] for pad in pads], source, length, challenge


def runway_evidence(pads, feature, trace, jumps):
    arrival = arrival_evidence(pads, feature, trace, jumps)
    side, forward = feature["side_axis"], feature["forward_axis"]
    departure = jumps[feature["jump"] - 1]["takeoff_tick"]
    approach = trace["frames"][arrival["native_arrival_tick"]:departure]
    traversed = []
    for bx, by, bz in feature["takeoff_pad"]:
        for frame in approach:
            x, y, z = frame["position"]
            dx, dz = x - bx - .5, z - bz - .5
            if (frame["grounded"] and abs(y - by - 1.) < 1e-6
                    and abs(projection(dx, dz, forward)) <= .5 and abs(projection(dx, dz, side)) < .8):
                traversed.append([bx, by, bz])
                break
    launch_x, _, launch_z = trace["frames"][departure]["velocity"]
    return {
        **arrival, "runway_blocks": len(feature["takeoff_pad"]) - 1, "visited_runway_supports": traversed,
        "native_yaw_toward_flank_degrees": -feature["side"] * arrival["native_yaw_relative_to_wall_degrees"],
        "native_approach_ticks": departure - arrival["native_arrival_tick"],
        "native_launch_forward_velocity": projection(launch_x, launch_z, forward),
    }


def meets_entry_profile(index, evidence, *, expanded=False):
    profile, direction, runway, _ = (SCALE_PLAN if expanded else PAIR_PLAN)[index]
    yaw = direction * evidence["native_yaw_toward_flank_degrees"]
    velocity = direction * evidence["native_lateral_velocity"]
    if profile == "diagonal":
        forward = evidence["native_forward_velocity"]
        velocity_angle = degrees(atan2(velocity, forward))
        entry = 25 <= yaw <= 70 and .07 <= velocity <= .21 and forward >= .08 and 24 <= velocity_angle <= 66
    elif profile == "oblique":
        entry = 15 <= yaw <= 70 and .05 <= velocity < .14
    else:
        entry = yaw >= 45 and velocity >= .14
    return (entry and evidence["runway_blocks"] == runway and len(evidence["visited_runway_supports"]) == runway + 1
            and evidence["native_approach_ticks"] >= 8 and evidence["native_launch_forward_velocity"] >= MIN_LAUNCH_FORWARD)


def exclusions(*, expanded=False):
    denied, dev_sources = known_geometry()
    paths = [DEFAULT_OUT / "post-arrival-walls/manifest.jsonl"]
    if expanded:
        paths.extend((OUTPUT / "manifest.jsonl", DEFAULT_OUT / "opening-obstacles/manifest.jsonl"))
    denied.update(row["canonical_geometry_sha256"] for path in paths for row in read_rows(path))
    return denied, dev_sources


def generate(folder, resources, *, expanded=False):
    plan, namespace = (SCALE_PLAN, SCALE_NAMESPACE) if expanded else (PAIR_PLAN, NAMESPACE)
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    complete = {row["pair_index"] for row in entries}
    denied, dev_sources = exclusions(expanded=expanded)
    denied.update(row["canonical_geometry_sha256"] for row in entries)
    stop = folder / "stop.request"
    missing = []
    for index, (profile, _, runway, _) in enumerate(plan):
        if index in complete:
            continue
        rejected = Counter()
        for attempt in range(MAX_ATTEMPTS):
            if stop.exists():
                return
            pair = []
            shapes = set()
            for family in FAMILIES:
                sampled = construct(index, family, attempt, expanded=expanded)
                if sampled is None:
                    rejected["geometry"] += 1
                    break
                course, pads, source, _, feature = sampled
                if source in dev_sources:
                    raise ValueError(f"Neo source reused in development: {source}")
                shape = canonical_geometry(json_text(course).encode())
                if shape in denied or shape in shapes:
                    rejected["duplicate"] += 1
                    break
                result = certify(sampled, resources)
                if result is None:
                    rejected["native_witness"] += 1
                    break
                verified, actions = result
                if expanded and not verified[5]:
                    rejected["mirrored_witness"] += 1
                    break
                evidence = runway_evidence(pads, feature, verified[1], verified[4])
                if not meets_entry_profile(index, evidence, expanded=expanded):
                    rejected["arrival_profile"] += 1
                    print(f"pair {index + 1} attempt {attempt + 1} {family} misses {profile}: "
                          f"yaw {evidence['native_yaw_toward_flank_degrees']:+.0f} "
                          f"lateral {evidence['native_lateral_velocity']:+.3f} "
                          f"launch {evidence['native_launch_forward_velocity']:.3f} "
                          f"cells {len(evidence['visited_runway_supports'])}", flush=True)
                    break
                pair.append((family, sampled, verified, actions, evidence))
                shapes.add(shape)
            if len(pair) != len(FAMILIES):
                continue
            for family, sampled, verified, actions, evidence in pair:
                slot = 2 * index + FAMILIES.index(family)
                entry = row_for(folder, "train", family, slot, attempt, sampled, verified, actions, namespace=namespace)
                entry.update(pair_index=index, arrival_profile=profile, neo_entry=evidence)
                entry["tags"].extend(("long-runway-neo", profile))
                if expanded:
                    entry["tags"].append("long-runway-neo-scale")
                entries.append(entry)
            denied.update(shapes)
            write_text(manifest, "".join(json_text(item, pretty=False) for item in entries))
            print(f"{len(entries)} courses, pair {index + 1} {profile} distance {runway}, "
                  f"attempt {attempt + 1}, rejections {dict(rejected)}", flush=True)
            break
        else:
            missing.append({"pair": index + 1, "profile": profile, "rejections": dict(rejected)})
            if expanded:
                print(f"unfilled pair {index + 1} {profile}: {dict(rejected)}", flush=True)
    write_json(folder / "generation.json", {"accepted_courses": len(entries), "unfilled_pairs": missing})
    if not entries:
        raise ValueError("no Neo source pair met its native entry profile")


def verify(folder, resources, *, expanded=False):
    plan, namespace = (SCALE_PLAN, SCALE_NAMESPACE) if expanded else (PAIR_PLAN, NAMESPACE)
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    if not entries or len({row["sample_index"] for row in entries}) != len(entries):
        raise ValueError("expected distinct long-runway Neo witnesses")
    groups = defaultdict(list)
    denied, dev_sources = exclusions(expanded=expanded)
    for row in entries:
        index, family = row["pair_index"], row["family"]
        profile, _, _, height = plan[index]
        if row["sample_index"] != 2 * index + FAMILIES.index(family):
            raise ValueError(f"incorrect source geometry slot for {row['id']}")
        sampled = construct(index, family, row["candidate_index"], expanded=expanded)
        if sampled is None:
            raise ValueError(f"failed to regenerate {row['id']}")
        course, pads, source, length, feature = sampled
        raw = read_bound(row["course_file"], row["course_sha256"])
        recorded = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        shape = canonical_geometry(raw)
        if (shape in denied or source in dev_sources or row["split"] != "train" or row["seed_namespace"] != namespace
                or shape != row["canonical_geometry_sha256"] or geometry_hash(course) != row["geometry_sha256"]):
            raise ValueError(f"overlap or inconsistent geometry in {row['id']}")
        denied.add(shape)
        verified = verify_and_build_trace(course, row["actions"], resources)
        rebuilt, trace, run, staged, jumps, mirror, _ = verified
        feature["evidence"], = challenge_evidence(course, feature, verified, row["actions"], resources)
        evidence = runway_evidence(pads, feature, trace, jumps)
        if (rebuilt != raw or trace != recorded or row["source_template"] != source or row["id"] != course["id"]
                or [[list(block) for block in pad] for pad in pads] != row["solver_waypoints"]
                or length != row["jump_count"] or len(jumps) != length or feature != row["challenge"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or jumps != row["verified_jumps"] or mirror != row["mirrored_ok"] or row["neo_entry"] != evidence
                or row["arrival_profile"] != profile or evidence["entry_elevation_blocks"] != height
                or (expanded and not mirror) or not meets_entry_profile(index, evidence, expanded=expanded)):
            raise ValueError(f"native Neo replay or entry profile changed for {row['id']}")
        groups[source].append(row)
        print(f"replayed {row['id']} {profile}", flush=True)
    if any(sorted(entry["family"] for entry in rows) != list(FAMILIES)
           or len({entry["pair_index"] for entry in rows}) != 1
           or len({entry["candidate_index"] for entry in rows}) != 1 for rows in groups.values()):
        raise ValueError("each Neo source must have one left and one right geometry from the same recipe")

    profiles = defaultdict(list)
    for row in entries:
        profiles[row["arrival_profile"]].append(row["neo_entry"])
    summary = {
        "courses": len(entries), "paired_sources": len(groups), "manifest_sha256": digest(manifest.read_bytes()),
        "runtime_sha256": digest(Path(_native.__file__).read_bytes()),
        "profiles": {profile: {"courses": len(rows), **{
            key: [min(row[key] for row in rows), max(row[key] for row in rows)] for key in (
                "runway_blocks", "native_lateral_velocity", "native_yaw_toward_flank_degrees",
                "native_launch_forward_velocity", "native_approach_ticks",
            )}, "elevations": dict(Counter(row["entry_elevation_blocks"] for row in rows))}
                     for profile, rows in profiles.items()},
    }
    if expanded:
        summary["mirrored_replays"] = sum(row["mirrored_ok"] for row in entries)
        for profile, rows in profiles.items():
            forward = [row["native_forward_velocity"] for row in rows]
            angles = [degrees(atan2(row["native_lateral_velocity"], row["native_forward_velocity"])) for row in rows]
            summary["profiles"][profile]["native_forward_velocity"] = [min(forward), max(forward)]
            summary["profiles"][profile]["native_velocity_angle_degrees"] = [min(angles), max(angles)]
        summary["coverage"] = {
            profile: {str(runway): {str(height): sum(row["runway_blocks"] == runway
                                                    and row["entry_elevation_blocks"] == height for row in rows)
                                     for height in (-1, 0, 1)} for runway in (2, 3)}
            for profile, rows in profiles.items()
        }
    write_json(folder / "verification.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--expanded", action="store_true", help="use the separately seeded 30-pair bank")
    args = parser.parse_args()
    folder = SCALE_OUTPUT if args.expanded else OUTPUT
    if args.command == "generate":
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        resources = Resources(str(args.resources.resolve()))
        (generate if args.command == "generate" else verify)(folder, resources, expanded=args.expanded)


if __name__ == "__main__":
    main()
