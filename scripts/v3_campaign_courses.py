"""Generate continuously verified Action v7 witnesses for the v3 train and dev splits."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np

from best_recording import geometry_hash
from generate_training_routes import (
    DEFAULT_RESOURCES, ROOT, solve_course_witness, verify_and_build_trace, wrap_deg,
)
from horizon_parkour import Resources, _native
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_json, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_courses import (
    DEFAULT_HISTORICAL, SPLITS, challenge_sequence, digest, entries_for,
    historical_geometry, jump_velocity, publish_file, stamp, suite_row,
)
from v2_campaign_obstacles import COBBLESTONE, FAMILIES, STONE, cell, point, rotate, solve, verify_challenge


DEFAULT_OUT = ROOT / "artifacts/v3-campaign"
NAMESPACES = {"train": 3548301747, "dev": 2058922981}
COURSE_FAMILIES = ("ordinary", *FAMILIES)
QUOTAS = {
    "train": {"ordinary": 600, **dict.fromkeys(FAMILIES, 300)},
    "dev": {"ordinary": 36, **dict.fromkeys(FAMILIES, 16)},
}
SUPPLEMENT = {"ordinary": 128, **dict.fromkeys(FAMILIES, 80)}
RECIPES = {
    "train": {
        "ordinary": ("rolling-steps", "broken-zigzag", "staircase-weave", "long-landings"),
        "low_ceiling": ("double-lintel", "alternating-lintels", "stepped-lintel", "wide-lintel"),
        "wall_wrap": ("entrance-fin", "inside-fin", "slalom-fins", "approach-fins"),
        "neo": ("diagonal-post", "level-post", "descending-wing", "ascending-wing"),
        "beam_takeoff": ("canopied-runway", "anchored-runway", "elbow-runway", "long-canopy"),
        "connected_strange": ("lintel-elbow-fin", "elbow-fin-lintel", "fin-elbow-lintel", "lintel-fin-elbow"),
    },
    "dev": {
        "ordinary": ("sidestep-terraces", "deep-sweep", "sawtooth-rise", "long-approaches"),
        "low_ceiling": ("entry-twin-roof", "offset-twin-roof", "double-wing-roof", "trailing-roof"),
        "wall_wrap": ("opening-step-wall", "off-axis-wall", "paired-wall", "side-entry-wall"),
        "neo": ("swept-double-post", "staggered-post", "descending-gate", "ascending-gate"),
        "beam_takeoff": ("high-lip-awning", "forked-awning", "offset-awning", "long-awning"),
        "connected_strange": ("fin-roof-spur", "roof-spur-fin", "spur-fin-roof", "spur-roof-fin"),
    },
}
TURN_RECIPES = {
    "ordinary": ("turning-terraces", "broken-corners", "right-angle-steps", "long-corner-approaches"),
    "low_ceiling": ("angular-lintels", "angular-triple-roof", "angled-roof-entry", "turning-lintels"),
    "wall_wrap": ("close-opening-wall", "turning-fin", "double-entry-slalom", "wall-lined-turn"),
    "neo": ("right-angle-post", "return-angle-post", "stepped-angle-post", "inside-corner-post"),
    "beam_takeoff": ("corner-lip-awning", "offset-lip-awning", "angular-awning", "extended-lip-awning"),
    "connected_strange": ("elbow-neo-roof", "beam-elbow-fin", "fin-neo-elbow", "roof-beam-elbow"),
}


def challenge_plan(family, variant, length, index, is_dev):
    if family == "ordinary":
        return {}
    if family == "connected_strange":
        sequences = (
            ("low_ceiling", family, "wall_wrap"), (family, "wall_wrap", "low_ceiling"),
            ("wall_wrap", family, "low_ceiling"), ("low_ceiling", "wall_wrap", family),
        ) if not is_dev else (
            ("wall_wrap", "low_ceiling", family), ("low_ceiling", family, "wall_wrap"),
            (family, "wall_wrap", "low_ceiling"), (family, "low_ceiling", "wall_wrap"),
        )
        first = index // 4 % (length - 4)
        stride = 2 if length >= 8 and index // 4 % 2 == 0 else 1
        first = min(first, length - 2 - 2 * stride)
        return {first + stride * offset: feature for offset, feature in enumerate(sequences[variant])}
    if family == "low_ceiling":
        first = (index // 4 + variant) % (length - 3)
        return {first: family, first + 1 + index // 4 % 2: family}
    if family == "wall_wrap" and variant in (0, 2):
        return {0: family, **({2 + index // 4 % (length - 3): family} if variant == 2 else {})}
    if family.startswith("neo_"):
        first = 0 if variant == 1 and index // 4 % 2 == 0 else 1 + index // 4 % (length - 2)
        return {first: family}
    return {(index // 4 + variant) % (length - 1): family}


def supplement_plan(family, variant, length, index, plan, side):
    if family == "wall_wrap":
        return {0: family, 2 + index // 4 % (length - 3): family} if variant == 2 else {0: family}
    if family == "low_ceiling" and variant == 1:
        return {0: family, 2: family, length - 2: family}
    if family == "connected_strange":
        neo = "neo_left" if side > 0 else "neo_right"
        sequence = (
            (family, neo, "low_ceiling"), ("beam_takeoff", family, "wall_wrap"),
            ("wall_wrap", neo, family), ("low_ceiling", "beam_takeoff", family),
        )[variant]
        return dict(zip(plan, sequence, strict=True))
    return plan


def normal_step(rng, family, stage, variant, next_feature, is_dev, side):
    dx = int(rng.choice((-2, -1, 0, 0, 1, 2)))
    dy = int(rng.choice((-1, 0, 0, 0, 1)))
    dz = int(rng.choice((2, 3)))
    shape = [(0, 0)]
    if next_feature.startswith("neo_"):
        dx = side * ((1, 0, -1, 1) if not is_dev else (-1, 1, 1, -1))[variant]
        dy = (0, 0, -1, 1)[variant]
    else:
        if rng.random() < (0.62 if variant == 3 else 0.38):
            shape.append((0, 1))
        if len(shape) == 2 and rng.random() < (0.30 if variant == 3 else 0.15):
            shape.append((side, 1) if is_dev and variant != 3 else (0, 2))
    if family == "ordinary":
        if variant == 1:
            dx = side * (1 if stage % 3 != 2 else -2) if not is_dev else side * (2 if stage % 4 < 2 else -2)
        elif variant == 2:
            dy = (0, 1, -1, 0)[stage % 4] if not is_dev else (1, -1, 1, 0)[stage % 4]
        elif variant == 0 and is_dev:
            dx = side * (-1, 0, 2)[stage % 3]
    return shape, (dx, dy, dz), set()


def obstacle_step(rng, family, variant, is_dev, side, first):
    shape = [(0, 0), (0, 1)]
    blocks = set()
    if family == "low_ceiling":
        dz = int(rng.choice((2, 3)))
        start = 0 if variant == 2 else 1
        blocks.update((0, 3, z) for z in range(start, 4 + int(variant == 3)))
        if is_dev or variant in (1, 3):
            blocks.update((side, 3, z) for z in range(2, 4))
        if is_dev and variant == 2:
            blocks.add((-side, 3, 2))
        return shape, (0, -1, dz), blocks
    if family == "wall_wrap":
        footprint = [(0, 3), (-side, 3)]
        if is_dev or variant in (1, 3):
            footprint.append((-side, 2))
        if variant == 3 or (is_dev and first):
            footprint.extend([(-side, 1), (-side, 0)])
        blocks.update((x, y, z) for x, z in footprint for y in range(4))
        return shape, (side, -1, 4), blocks
    if family.startswith("neo_"):
        footprint = [(0, 2)]
        if variant in (2, 3) or (is_dev and variant != 1):
            footprint.append((-side, 2))
        if is_dev and variant == 1:
            footprint.append((-side, 3))
        blocks.update((x, y, z) for x, z in footprint for y in range(4))
        return shape, (0, -1, int(rng.choice((3, 4)))), blocks
    if family == "beam_takeoff":
        cells = 4 + int(variant == 3)
        elbow = variant == 2 or is_dev and variant == 1
        shape = [(0, 0), (side, 0)] + [(side, z) for z in range(1, cells)] if elbow else [
            (0, z) for z in range(cells)
        ]
        x = shape[-1][0]
        if variant != 1 or is_dev:
            blocks.update((x, 3, z) for z in range(cells - 2))
        if is_dev or variant == 1:
            blocks.add((x, 4, cells - 1))
        if is_dev and variant == 1:
            blocks.add((x - side, 3, 1))
        return shape, (0, int(rng.choice((0, -1))), int(rng.choice((4, 5)))), blocks
    if is_dev and variant in (0, 2):
        shape.extend(((side, 1), (2 * side, 1), (2 * side, 2)))
    else:
        shape.extend(((side, 1), (side, 2)))
    return shape, (0, int(rng.choice((0, 1))), int(rng.choice((2, 3)))), blocks


def rotate_cell(position, turn, lift=0):
    x, y, z = position
    rx, rz = rotate(x, z, turn)
    return rx, y + lift, rz


def construct(split, family, index, rng):
    """Construct a single source template before verification, with its native search waypoints."""
    is_dev = split == "dev"
    kind = "neo" if family.startswith("neo_") else family
    extra = split == "train" and index >= QUOTAS[split][family]
    ordinal = index - QUOTAS[split][family] if extra else index
    recipes = TURN_RECIPES[kind] if extra else RECIPES[split][kind]
    variant = ordinal % len(recipes)
    source = f"v3-{split}-{recipes[variant]}-{ordinal // len(recipes) + 1:03d}"
    length = 6 + (ordinal + ordinal // 4) % (9 if family == "ordinary" else 7)
    plan = challenge_plan(family, variant, length, ordinal, is_dev)
    lift, rotation = int(rng.integers(58, 79)), int(rng.integers(4))
    side = 1 if family == "neo_left" else -1 if family == "neo_right" else int(rng.choice((-1, 1)))
    if extra:
        plan = supplement_plan(family, variant, length, ordinal, plan, side)
    x = y = z = 0
    pads, challenges = [], []
    supports, obstacle = set(), set()
    for stage in range(length):
        feature = plan.get(stage)
        step_side = -side if feature == "wall_wrap" and stage > 0 and plan.get(0) == feature else side
        extra_turn = extra and stage > 0 and (stage % 4 == 2 or (feature is not None and stage % 2 == 1))
        turn = side % 4 if extra_turn else 0
        if feature:
            shape, delta, blocks = obstacle_step(rng, feature, variant, is_dev, step_side, stage == 0)
            if extra and feature == "wall_wrap" and stage == 0:
                blocks.update((-step_side, by, bz) for by in range(4) for bz in (0, 1))
            if extra and feature == "beam_takeoff":
                beam_x, beam_lip = shape[-1]
                blocks.add((beam_x, 4, beam_lip))
                if variant == 3:
                    blocks.add((beam_x, 4, beam_lip + 1))
        else:
            shape, delta, blocks = normal_step(rng, family, stage, variant, plan.get(stage + 1, ""), is_dev, side)
        if extra_turn:
            shape = [rotate(px, pz, turn) for px, pz in shape]
            blocks = {rotate_cell(block, turn) for block in blocks}
            delta = rotate_cell(delta, turn)
        pad = [(x + px, y, z + pz) for px, pz in shape]
        blocked = {(x + bx, y + by, z + bz) for bx, by, bz in blocks}
        if extra and (supports & set(pad) or obstacle & set(pad)):
            return None
        pads.append(pad)
        supports.update(pad)
        obstacle.update(blocked)
        x, y, z = [coord + step for coord, step in zip(pad[-1], delta)]
        if feature:
            challenges.append({
                "jump": stage + 1, "family": feature, "takeoff_pad": pad,
                "takeoff": pad[-1], "landing": (x, y, z), "side": step_side, "obstacle": sorted(blocked),
                **({"turn": turn} if extra else {}),
            })
    if extra and (x, y, z) in supports:
        return None
    pads.append([(x, y, z)])
    supports.add((x, y, z))
    if any((px, py + dy, pz) in obstacle for px, py, pz in supports for dy in (0, 1, 2)):
        return None
    if (x, y + 1, z) in supports:
        return None
    targets = [pad[0] for pad in pads[1:-1]]
    if any((px, py + dh, pz) in supports for px, py, pz in targets for dh in (1, 2)):
        return None

    def world(position):
        return rotate_cell(position, rotation, lift)

    side_offset = float(rng.choice((-0.20, -0.10, 0.0, 0.10, 0.20)))
    if plan.get(0, "").startswith("neo_"):
        side_offset = side * float(rng.choice((0.12, 0.15, 0.20)))
    off_x, off_z = rotate(side_offset, float(rng.choice((-0.16, 0, 0.16))), rotation)
    angles = (-35, -18, 0, 18, 35) if is_dev else (-27, -12, 0, 12, 27)
    course = {
        "format_version": 1,
        "id": f"v3-{split}-{family.replace('_', '-')}-{index + 1:04d}-j{length}",
        "blocks": sorted((
            {"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
            for block in supports | obstacle
        ), key=lambda block: cell(block["position"])),
        "spawn": {"position": [0.5 + off_x, lift + 1.0, 0.5 + off_z],
                  "yaw": wrap_deg(90 * rotation + float(rng.choice(angles))), "pitch": 0.0},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(target)) for target in targets]},
    }
    for challenge in challenges:
        direction = (rotation + challenge.pop("turn", 0)) % 4
        challenge["side_axis"] = list(rotate(challenge["side"], 0, direction))
        challenge["forward_axis"] = list(rotate(0, 1, direction))
        for name in ("takeoff_pad", "obstacle"):
            challenge[name] = [list(world(block)) for block in challenge[name]]
        for name in ("takeoff", "landing"):
            challenge[name] = list(world(challenge[name]))
    primary = next((challenge.copy() for challenge in challenges if challenge["family"] == family), None)
    if len(challenges) > 1:
        primary["sequence"] = challenges
    return course, [[world(block) for block in pad] for pad in pads], source, length, primary


def certify(sampled, resources):
    """Find and verify one complete native trajectory for a sampled course."""
    course, waypoints, _, length, challenge = sampled
    try:
        if challenge is None:
            actions, _ = solve_course_witness(course, waypoints, resources)
        else:
            actions = solve(course, waypoints, challenge, resources)
    except ValueError as error:
        if str(error) != "the standing player hitbox intersects course geometry":
            raise
        return None
    if actions is None:
        return None
    try:
        verified = verify_and_build_trace(course, actions, resources, min_jump_velocity=jump_velocity(challenge))
        evidence = challenge_evidence(course, challenge, verified, actions, resources)
        for entry, result in zip(challenge_sequence(challenge), evidence, strict=True):
            entry["evidence"] = result
        if challenge is not None:
            selected = next(entry for entry in challenge_sequence(challenge) if entry["jump"] == challenge["jump"])
            challenge["evidence"] = selected["evidence"]
    except (AssertionError, ValueError):
        return None
    if len(verified[4]) != length or len(actions) != verified[2]["ticks"]:
        return None
    return verified, actions


def challenge_evidence(course, challenge, verified, actions, resources):
    return [verify_challenge(course, entry, verified[1], verified[4], actions, resources)
            for entry in challenge_sequence(challenge)]


def v3_exclusions():
    """Reserve earlier geometries, including both regression suites, from v3 generation."""
    prior = ROOT / "artifacts/v2-campaign"
    excluded = {
        row["canonical_geometry_sha256"]
        for split in ("train", "dev", "final") for row in entries_for(prior / split)
    }
    legacy = DEFAULT_HISTORICAL if DEFAULT_HISTORICAL.exists() else None
    excluded.update(historical_geometry(legacy))
    for holdout in (ROOT / "artifacts/night/holdout").glob("*.course.json"):
        excluded.add(canonical_geometry(holdout.read_bytes()))
    return excluded


def row_for(folder, split, family, index, attempt, sampled, verified, actions, *, namespace=None):
    _, waypoints, source, length, challenge = sampled
    raw_course, trace, run, staged, jumps, mirrored, _ = verified
    course = json.loads(raw_course)
    course_id = course["id"]
    replay_path, course_path = folder / f"{course_id}.json", folder / f"{course_id}.course.json"
    replay_bytes = json_text(trace, pretty=False).encode()
    publish_file(replay_path, replay_bytes)
    publish_file(course_path, raw_course)
    difficulty = "advanced" if length > 8 or challenge is not None else "intermediate"
    row = {
        "id": course_id, "split": split, "family": family, "source_template": source,
        "difficulty": difficulty, "tags": [family, f"{length}-jumps"],
        "seed_namespace": NAMESPACES[split] if namespace is None else namespace,
        "sample_index": index, "candidate_index": attempt,
        "course_file": course_path.relative_to(ROOT).as_posix(),
        "replay_file": replay_path.relative_to(ROOT).as_posix(),
        "course_sha256": digest(raw_course), "replay_sha256": digest(replay_bytes),
        "geometry_sha256": geometry_hash(course), "canonical_geometry_sha256": canonical_geometry(raw_course),
        "jump_count": length, "native_ticks": run["ticks"], "staged_native_ticks": staged["ticks"],
        "status": run["status"], "completed_targets": run["completed_targets"],
        "goal_landings": run["goal_landings"], "verified_jumps": jumps, "mirrored_ok": mirrored,
        "fall_below_y": min(point["position"]["y"] for point in course["blocks"]) - 4.0,
        "actions": actions, "solver_waypoints": waypoints,
    }
    if challenge is not None:
        row["challenge"] = challenge
        row["tags"].extend(f"{entry['family']}-jump-{entry['jump']}" for entry in challenge_sequence(challenge))
    return row


def snapshots(folder, split, entries):
    sorted_entries = sorted(entries, key=lambda row: (row["sample_index"], COURSE_FAMILIES.index(row["family"])))
    write_text(folder / "manifest.jsonl", "".join(json_text(row, pretty=False) for row in sorted_entries))
    write_json(folder / "suite.json", {
        "schema": 1, "split": SPLITS[split], "created_utc": stamp(), "courses": [suite_row(row) for row in sorted_entries],
    })


def verification_tasks(folder, split, excluded, manifest):
    entries = list(read_rows(manifest)) if manifest else entries_for(folder)
    if not entries:
        raise ValueError(f"no v3 witness rows to verify in {manifest or folder}")
    geometry = {row["canonical_geometry_sha256"] for row in entries}
    sources = {row["source_template"] for row in entries}
    ids = {row["id"] for row in entries}
    slots = {(row["family"], row["sample_index"]) for row in entries}
    if len(entries) != len(geometry) or len(entries) != len(ids) or len(entries) != len(slots):
        raise ValueError(f"duplicate IDs, source slots or canonical geometry in {manifest or folder}")
    for row in entries:
        if row["split"] != split or row["seed_namespace"] != NAMESPACES[split]:
            raise ValueError(f"unexpected v3 split provenance for {row['id']}")
        if not all((ROOT / row[key]).resolve().parent == folder for key in ("course_file", "replay_file")):
            raise ValueError(f"witness paths escape the {split} corpus for {row['id']}")
    if geometry & excluded:
        raise ValueError("v3 splits overlap prior experiments under canonical geometry")
    peers = entries_for(folder.parent / ("train" if split == "dev" else "dev"))
    if geometry.intersection(row["canonical_geometry_sha256"] for row in peers) or sources.intersection(
            row["source_template"] for row in peers):
        raise ValueError("v3 splits overlap by canonical geometry or source template")
    if manifest is None:
        suite = read_json(folder / "suite.json")
        if (suite["schema"] != 1 or suite["split"] != SPLITS[split]
                or suite["courses"] != [suite_row(row) for row in entries]):
            raise ValueError("the v3 geometry suite disagrees with the witness manifest")
    return entries


def verify_one(row):
    raw, replay = ((ROOT / row[key]).read_bytes() for key in ("course_file", "replay_file"))
    if digest(raw) != row["course_sha256"] or digest(replay) != row["replay_sha256"]:
        raise ValueError(f"course or replay bytes differ for {row['id']}")
    course = json.loads(raw)
    seed = (row["seed_namespace"], COURSE_FAMILIES.index(row["family"]), row["sample_index"], row["candidate_index"])
    generated = construct(row["split"], row["family"], row["sample_index"],
                          np.random.default_rng(np.random.SeedSequence(seed)))
    challenge = row.get("challenge")
    verified = verify_and_build_trace(course, row["actions"], worker_resources,
                                      min_jump_velocity=jump_velocity(challenge))
    rebuilt, trace, run, staged, jumps, mirrored, _ = verified
    if (raw != rebuilt or trace != json.loads(replay) or jumps != row["verified_jumps"]
            or len(jumps) != row["jump_count"] or run["ticks"] != row["native_ticks"]
            or staged["ticks"] != row["staged_native_ticks"] or mirrored != row["mirrored_ok"]
            or canonical_geometry(raw) != row["canonical_geometry_sha256"]
            or geometry_hash(course) != row["geometry_sha256"]):
        raise ValueError(f"native replay evidence differs for {row['id']}")
    if generated is None:
        raise ValueError(f"source layout did not regenerate for {row['id']}")
    source_course, waypoints, source, length, source_challenge = generated
    results = challenge_evidence(course, source_challenge, verified, row["actions"], worker_resources)
    generated_challenges = challenge_sequence(source_challenge)
    for entry, evidence in zip(generated_challenges, results, strict=True):
        entry["evidence"] = evidence
    if source_challenge is not None:
        source_challenge["evidence"] = next(entry["evidence"] for entry in generated_challenges
                                            if entry["jump"] == source_challenge["jump"])
    if (source != row["source_template"] or source_course != course or length != row["jump_count"]
            or json.loads(json.dumps(waypoints)) != row["solver_waypoints"] or source_challenge != challenge):
        raise ValueError(f"course or annotated witness differs from its source for {row['id']}")
    return row["id"]


def verify(folder, split, workers, resource_path, excluded, manifest):
    entries = verification_tasks(folder, split, excluded, manifest)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(resource_path, set())) as pool:
        for index, course_id in enumerate(pool.map(verify_one, entries), 1):
            if index % 16 == 0 or index == len(entries):
                print(f"{split}: replayed {index}/{len(entries)} witnesses through {course_id}", flush=True)
    results = {
        "split": split,
        "witnesses": len(entries),
        "source_templates": len({row["source_template"] for row in entries}),
        "excluded_prior_geometries": len(excluded),
        "families": dict(Counter(row["family"] for row in entries)),
        "canonical_manifest_sha256": digest("".join(json_text(row, pretty=False) for row in entries).encode()),
        "runtime_sha256": digest(Path(_native.__file__).read_bytes()),
        "completed_utc": stamp(),
    }
    name = f"verification-{results['canonical_manifest_sha256'][:12]}.json"
    write_json(folder / name, results)
    print(f"{split}: verified {len(entries)} witnesses, report {folder / name}", flush=True)


def init_worker(resource_path, excluded, stop=None):
    global worker_resources, worker_excluded, worker_stop
    worker_resources = Resources(str(resource_path))
    worker_excluded = excluded
    worker_stop = stop


def search(split, family, index, first_attempt, attempts):
    for attempt in range(first_attempt, first_attempt + attempts):
        if worker_stop.exists():
            return None
        seed = (NAMESPACES[split], COURSE_FAMILIES.index(family), index, attempt)
        sampled = construct(split, family, index, np.random.default_rng(np.random.SeedSequence(seed)))
        if sampled is None or canonical_geometry(json_text(sampled[0]).encode()) in worker_excluded:
            continue
        evidence = certify(sampled, worker_resources)
        if evidence is not None:
            return attempt, sampled, evidence
    return None


def generate(folder, split, families, count, attempts, workers, resource_path, excluded, supplement):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "generation.lock").open("a+b") as worker_lock:
        flock(worker_lock, LOCK_EX | LOCK_NB)
        generate_locked(folder, split, families, count, attempts, workers, resource_path, excluded, supplement)


def generate_locked(folder, split, families, count, attempts, workers, resource_path, excluded, supplement):
    entries = entries_for(folder)
    occupied = {(row["family"], row["sample_index"]) for row in entries}
    starts = {family: QUOTAS[split][family] if supplement else 0 for family in families}
    counts = {family: count or (SUPPLEMENT if supplement else QUOTAS[split])[family] for family in families}
    gaps = folder / "missing.json"
    retry = {(row["family"], row["sample_index"]): row["next_attempt"]
             for row in read_json(gaps)} if gaps.exists() else {}
    slots = [(family, offset + starts[family]) for offset in range(max(counts.values())) for family in families
             if offset < counts[family]]
    jobs = deque((family, index, retry.get((family, index), 0)) for family, index in slots
                 if (family, index) not in occupied)
    if not jobs:
        if entries:
            snapshots(folder, split, entries)
        return

    known = excluded | {row["canonical_geometry_sha256"] for row in entries}
    peers = folder.parent / ("train" if split == "dev" else "dev")
    peers_manifest = peers / "manifest.jsonl"
    own_index, peer_index = folder / "canonical-live.txt", peers / "canonical-live.txt"
    own_shapes = {row["canonical_geometry_sha256"] for row in entries}
    known.update(row["canonical_geometry_sha256"] for row in entries_for(peers))
    peer_stamp = peer_index.stat().st_mtime_ns if peer_index.exists() else None
    if peer_stamp is not None:
        known.update(peer_index.read_text().splitlines())
    write_text(own_index, "".join(f"{shape}\n" for shape in sorted(own_shapes)))
    stop = folder / "stop.request"
    dirty = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(resource_path, known, stop)) as pool:
        pending = {}
        while pending or jobs:
            if stop.exists():
                jobs.clear()
            while jobs and len(pending) < workers:
                family, index, first = jobs.popleft()
                future = pool.submit(search, split, family, index, first, attempts)
                pending[future] = family, index, first
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                family, index, first = pending.pop(future)
                result = future.result()
                if result is None:
                    if stop.exists():
                        continue
                    print(f"{split}/{family}/{index + 1}: exhausted attempts {first + 1}–{first + attempts}", flush=True)
                    retry[family, index] = first + attempts
                    continue
                attempt, sampled, (verified, actions) = result
                shape = canonical_geometry(verified[0])
                with (folder.parent / "v3-courses.lock").open("a+b") as publish_lock:
                    flock(publish_lock, LOCK_EX)
                    live_path = peer_index if peer_index.exists() else peers_manifest
                    if live_path.exists():
                        mtime = live_path.stat().st_mtime_ns
                        if peer_stamp != mtime:
                            if live_path == peer_index:
                                known.update(peer_index.read_text().splitlines())
                            else:
                                known.update(row["canonical_geometry_sha256"] for row in entries_for(peers))
                            peer_stamp = mtime
                    if shape in known:
                        jobs.append((family, index, attempt + 1))
                        continue
                    row = row_for(folder, split, family, index, attempt, sampled, verified, actions)
                    entries.append(row)
                    known.add(shape)
                    own_shapes.add(shape)
                    write_text(own_index, "".join(f"{shape}\n" for shape in sorted(own_shapes)))
                    retry.pop((family, index), None)
                    dirty += 1
                    if dirty >= (1 if split == "dev" else 8) or len(entries) <= 8:
                        snapshots(folder, split, entries)
                        dirty = 0
                print(f"{row['id']} {row['source_template']} {row['native_ticks']} ticks, candidate {attempt + 1}", flush=True)
    snapshots(folder, split, entries)
    print(f"{split}: {len(entries)} native witnesses {dict(Counter(row['family'] for row in entries))}", flush=True)
    if retry:
        write_json(gaps, [{"family": family, "sample_index": index, "next_attempt": first}
                          for (family, index), first in sorted(retry.items())])
    else:
        gaps.unlink(missing_ok=True)
    if stop.exists():
        print(f"{split}: stopped after publishing all completed witnesses", flush=True)
        return
    missing = sum(slot in retry for slot in slots)
    if missing:
        raise RuntimeError(f"{missing} course slots exhausted native search; see {gaps}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("generate", "verify"), default="generate")
    parser.add_argument("--split", choices=tuple(NAMESPACES), required=True)
    parser.add_argument("--family", choices=("all", *COURSE_FAMILIES), default="all")
    parser.add_argument("--count", type=int, help="override the per-family quota")
    parser.add_argument("--supplement", action="store_true", help="generate the supplemental training-only recipes")
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--manifest", type=Path, help="verify an immutable copy of a published witness manifest")
    args = parser.parse_args()
    if (not args.out.resolve().is_relative_to(DEFAULT_OUT) or min(args.attempts, args.workers) < 1
            or args.count is not None and args.count < 1
            or args.supplement and (args.split != "train" or args.command != "generate")):
        parser.error("provide a v3 campaign output directory and positive worker, attempt and count limits")
    folder = args.out.resolve() / args.split
    resources = args.resources.resolve()
    excluded = v3_exclusions()
    if folder.parent != DEFAULT_OUT:
        excluded.update(row["canonical_geometry_sha256"] for split in NAMESPACES
                        for row in entries_for(DEFAULT_OUT / split))
    if args.command == "verify":
        verify(folder, args.split, args.workers, resources, excluded, args.manifest)
        return
    families = COURSE_FAMILIES if args.family == "all" else (args.family,)
    generate(folder, args.split, families, args.count, args.attempts, args.workers, resources, excluded, args.supplement)


if __name__ == "__main__":
    main()
