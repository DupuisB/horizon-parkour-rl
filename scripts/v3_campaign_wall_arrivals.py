"""Generate verified wall wraps approached from a prior ordered landing."""

import argparse
from collections import Counter, defaultdict
import json
from math import atan2, degrees, hypot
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
from v3_campaign_obstacle_drills import exclusions


OUTPUT = DEFAULT_OUT / "post-arrival-walls"
NAMESPACE = 2261583779
FAMILY = "wall_wrap"
ANGLE_QUOTAS = {"right_angle": 16, "diagonal": 8, "oblique": 8}
ELEVATIONS = (-1, 0, 1)
MAX_ATTEMPTS = 60
SLOT_PLAN = tuple((profile, height, ordinal) for ordinal in range(max(ANGLE_QUOTAS.values()))
                  for profile, count in ANGLE_QUOTAS.items() for height in ELEVATIONS if ordinal < count)


def approach_step(rng, profile, height, direction, shape):
    if profile == "right_angle":
        turn = (-direction) % 4
        return [rotate(x, z, turn) for x, z in shape], (direction * int(rng.choice((2, 3))), height, 0)
    if profile == "diagonal":
        length = int(rng.choice((2, 2, 3))) if height < 1 else 2
        return shape, (direction * length, height, length)
    dx, dz = ((1, 2), (1, 3), (2, 3))[int(rng.integers(3))]
    return shape, (direction * dx, height, dz)


def construct(index, rng):
    profile, height, ordinal = SLOT_PLAN[index]
    signs = (-1, 1)
    approach_sign, wrap_side = signs[ordinal % 2], signs[ordinal // 2 % 2]
    length = 4 + (ordinal // 4 + ANGLE_QUOTAS[profile] // 8 + height) % 4
    wall_index = 1 + int(rng.integers(length - 2))
    wall_variant = int(rng.integers(3 if approach_sign == wrap_side else 4))
    landing_elevation = int(rng.choice((-1, -1, 0)))
    lift, rotation = int(rng.integers(60, 76)), int(rng.integers(4))
    pads = []
    supports, obstacle = set(), set()
    x = y = z = 0
    for stage in range(length):
        if stage == wall_index:
            shape, delta, local_wall = obstacle_step(rng, FAMILY, wall_variant, False, wrap_side, False)
            delta = (delta[0], landing_elevation, delta[2])
            obstacle.update((x + bx, y + by, z + bz) for bx, by, bz in local_wall)
        else:
            shape, delta, _ = normal_step(rng, FAMILY, stage, ordinal % 4, "", False, wrap_side)
            if stage == wall_index - 1:
                shape, delta = approach_step(rng, profile, height, approach_sign, shape)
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
    targets = [pad[0] for pad in pads[1:-1]]
    if (x, y + 1, z) in supports or any((tx, ty + dy, tz) in supports for tx, ty, tz in targets for dy in (1, 2)):
        return None
    if any((px, py + dy, pz) in obstacle for px, py, pz in supports for dy in (0, 1, 2)):
        return None

    def world(position):
        return rotate_cell(position, rotation, lift)

    off_x, off_z = rotate(float(rng.choice((-.14, 0., .14))), float(rng.choice((-.12, 0., .12))), rotation)
    ahead = pads[0][1] if len(pads[0]) > 1 else pads[1][0]
    tx, _, tz = world(ahead)
    yaw = wrap_deg(target_yaw_deg(0, 0, tx, tz) + float(rng.choice((-25, -12, 0, 12, 25))))
    course = {
        "format_version": 1, "id": f"v3-train-wall-arrival-{index + 1:03d}-j{length}",
        "blocks": sorted(({"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
                          for block in supports | obstacle), key=lambda entry: cell(entry["position"])),
        "spawn": {"position": [.5 + off_x, lift + 1., .5 + off_z], "yaw": yaw, "pitch": 0.},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(target)) for target in targets]},
    }
    wall_pad = pads[wall_index]
    challenge = {
        "jump": wall_index + 1, "family": FAMILY, "takeoff_pad": [list(world(block)) for block in wall_pad],
        "takeoff": list(world(wall_pad[-1])), "landing": list(world(pads[wall_index + 1][0])),
        "side": wrap_side, "obstacle": [list(world(block)) for block in sorted(obstacle)],
        "side_axis": list(rotate(wrap_side, 0, rotation)), "forward_axis": list(rotate(0, 1, rotation)),
    }
    source = f"v3-train-wall-arrival-{profile.replace('_', '-')}-{index + 1:03d}"
    return course, [[world(block) for block in pad] for pad in pads], source, length, challenge


def blueprint(index, attempt):
    seed = np.random.SeedSequence((NAMESPACE, index, attempt))
    return construct(index, np.random.default_rng(seed))


def projection(x, z, axis):
    return x * axis[0] + z * axis[1]


def arrival_evidence(pads, challenge, trace, jumps):
    stage = challenge["jump"] - 1
    previous_departure, arrival = pads[stage - 1][-1], pads[stage][0]
    dx, dy, dz = (end - start for start, end in zip(previous_departure, arrival, strict=True))
    side_axis, forward_axis = challenge["side_axis"], challenge["forward_axis"]
    lateral, forward = projection(dx, dz, side_axis), projection(dx, dz, forward_axis)
    landing_tick = jumps[stage - 1]["landing_tick"]
    frame = trace["frames"][landing_tick]
    vx, _, vz = frame["velocity"]
    velocity_side, velocity_forward = projection(vx, vz, side_axis), projection(vx, vz, forward_axis)
    yaw = target_yaw_deg(0, 0, *forward_axis)
    return {
        "entry_angle_degrees": degrees(atan2(abs(lateral), forward)), "entry_lateral_blocks": lateral,
        "entry_elevation_blocks": dy, "wall_exit_elevation_blocks": challenge["landing"][1] - challenge["takeoff"][1],
        "native_arrival_tick": landing_tick, "native_horizontal_speed": hypot(vx, vz),
        "native_lateral_velocity": velocity_side, "native_forward_velocity": velocity_forward,
        "native_yaw_relative_to_wall_degrees": wrap_deg(frame["yaw"] - yaw),
    }


def known_geometry():
    denied, dev_sources = exclusions()
    denied.update(row["canonical_geometry_sha256"] for row in read_rows(DEFAULT_OUT / "standalone-obstacles/manifest.jsonl"))
    return denied, dev_sources


def generate(folder, resources):
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    existing = {row["sample_index"] for row in entries}
    denied, dev_sources = known_geometry()
    denied.update(row["canonical_geometry_sha256"] for row in entries)
    stop = folder / "stop.request"
    missing = []
    for index, (profile, height, _) in enumerate(SLOT_PLAN):
        if index in existing:
            continue
        for attempt in range(MAX_ATTEMPTS):
            if stop.exists():
                return
            sampled = blueprint(index, attempt)
            if sampled is None:
                continue
            course, pads, source, _, challenge = sampled
            if source in dev_sources:
                raise ValueError(f"source template shared with development: {source}")
            identity = canonical_geometry(json_text(course).encode())
            if identity in denied:
                continue
            result = certify(sampled, resources)
            if result is None:
                continue
            verified, actions = result
            arrival = arrival_evidence(pads, challenge, verified[1], verified[4])
            entry = row_for(folder, "train", FAMILY, index, attempt, sampled, verified, actions, namespace=NAMESPACE)
            entry["arrival_profile"] = profile
            entry["wall_arrival"] = arrival
            entry["tags"].extend(("post-arrival-wall", profile))
            entries.append(entry)
            denied.add(identity)
            write_text(manifest, "".join(json_text(item, pretty=False) for item in entries))
            print(f"{len(entries)}/{len(SLOT_PLAN)} {entry['id']} {profile} elevation {height:+d} "
                  f"wall J{challenge['jump']} arriving at {arrival['native_horizontal_speed']:.3f} blocks/tick", flush=True)
            break
        else:
            missing.append((index, profile, height))
    if missing:
        raise ValueError(f"unfilled post-arrival wall slots after {MAX_ATTEMPTS} attempts: {missing}")


def verify(folder, resources):
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    if {row["sample_index"] for row in entries} != set(range(len(SLOT_PLAN))) or len(entries) != len(SLOT_PLAN):
        raise ValueError("the wall-arrival bank does not fill every planned angle and elevation slot")
    denied, dev_sources = known_geometry()
    ids = set()
    profiles = defaultdict(list)
    for row in entries:
        index = row["sample_index"]
        profile, height, _ = SLOT_PLAN[index]
        sampled = blueprint(index, row["candidate_index"])
        if sampled is None:
            raise ValueError(f"failed to regenerate {row['id']}")
        course, pads, source, length, challenge = sampled
        raw = read_bound(row["course_file"], row["course_sha256"])
        replay = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        shape = canonical_geometry(raw)
        if (shape in denied or source in dev_sources or course["id"] in ids or row["split"] != "train"
                or row["seed_namespace"] != NAMESPACE or row["family"] != FAMILY or row["arrival_profile"] != profile
                or shape != row["canonical_geometry_sha256"] or geometry_hash(course) != row["geometry_sha256"]):
            raise ValueError(f"overlap or inconsistent course identity in {row['id']}")
        denied.add(shape)
        ids.add(course["id"])
        verified = verify_and_build_trace(course, row["actions"], resources)
        rebuilt, trace, run, staged, jumps, mirror, _ = verified
        challenge["evidence"], = challenge_evidence(course, challenge, verified, row["actions"], resources)
        arrival = arrival_evidence(pads, challenge, trace, jumps)
        if (raw != rebuilt or trace != replay or row["id"] != course["id"] or row["source_template"] != source
                or [[list(block) for block in pad] for pad in pads] != row["solver_waypoints"]
                or row["jump_count"] != length or len(jumps) != length or row["challenge"] != challenge
                or jumps != row["verified_jumps"] or run["ticks"] != row["native_ticks"]
                or staged["ticks"] != row["staged_native_ticks"] or mirror != row["mirrored_ok"]
                or row["wall_arrival"] != arrival or arrival["entry_elevation_blocks"] != height):
            raise ValueError(f"native wall witness changed for {row['id']}")
        profiles[profile].append(arrival)
        if len(ids) % 12 == 0:
            print(f"verified {len(ids)}/{len(entries)}", flush=True)

    def span(rows, key):
        values = [row[key] for row in rows]
        return [min(values), max(values)]

    summary = {
        "courses": len(entries), "manifest_sha256": digest(manifest.read_bytes()),
        "runtime_sha256": digest(Path(_native.__file__).read_bytes()),
        "wall_jumps": dict(sorted(Counter(row["challenge"]["jump"] for row in entries).items())),
        "profiles": {profile: {
            "courses": len(rows), "elevation_counts": dict(Counter(row["entry_elevation_blocks"] for row in rows)),
            **{key: span(rows, key) for key in ("entry_angle_degrees", "entry_lateral_blocks",
                                               "native_horizontal_speed", "native_lateral_velocity",
                                               "native_yaw_relative_to_wall_degrees", "wall_exit_elevation_blocks")},
        } for profile, rows in profiles.items()},
    }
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
