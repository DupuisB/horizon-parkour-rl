"""Generate and independently replay native Action v7 campaign courses."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from best_recording import geometry_hash
from generate_training_routes import (
    ALL_GAP_SPECS, DEFAULT_RESOURCES, ROOT, sample_course,
    solve_course_witness, verify_and_build_trace,
)
from horizon_parkour import Resources
from multicourse_policy import geometry as canonical_geometry
from overnight_report import json_text, read_rows, write_bytes, write_json, write_text
from process_lock import LOCK_EX, flock
from v2_campaign_obstacles import FAMILIES, construct, construct_reserved_ordinary, solve, verify_challenge


DEFAULT_OUT = ROOT / "artifacts/v2-campaign"
DEFAULT_HISTORICAL = ROOT / "artifacts/night/runs/joint-refine-rehearsal/config.json"
SPLITS = {"train": "training", "dev": "development", "final": "final"}
NAMESPACES = {"train": 1520952533, "dev": 3561489549, "final": 961047057}
ORDINARY_SOURCES = {
    "train": ("slalom", "spiral_left", "spiral_right", "mixed"),
    "dev": ("straight_weave", "switchback"),
}
ORDINARY_LENGTHS = {
    "train": (4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
    "dev": (4, 6, 8, 10, 12, 5, 7, 9, 11, 13),
}
COUNTS = {
    "train": {"ordinary": 168, **dict.fromkeys(FAMILIES, 24)},
    "dev": {"ordinary": 38, **dict.fromkeys(FAMILIES, 4)},
    "final": {"ordinary": 6, **dict.fromkeys(FAMILIES, 2)},
}
WORLD_SEED = 42
MAX_CANDIDATES = 60


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(raw):
    return sha256(raw).hexdigest()


def entries_for(folder):
    return list(read_rows(folder / "manifest.jsonl"))


def historical_geometry(path):
    if path is None:
        return set()
    recorded = json.loads(path.read_bytes())["training"]
    return {row["geometry_sha256"] for row in recorded}


def sample_ordinary(split, index, rng):
    if split == "final":
        return construct_reserved_ordinary(split, index, rng)
    if split == "dev" and index >= 26:
        return construct_reserved_ordinary(split, index - 26, rng)
    templates = ORDINARY_SOURCES[split]
    lengths = ORDINARY_LENGTHS[split]
    template = templates[index % len(templates)]
    source = f"ordinary-{template.replace('_', '-')}"
    length = lengths[index % len(lengths)]
    course_id = f"v2-{split}-ordinary-{index + 1:03d}-j{length}"
    sampled = sample_course(course_id, rng, length, dict.fromkeys(ALL_GAP_SPECS, 0), template)
    if sampled is None:
        return None
    course, waypoints, _, _, _, _ = sampled
    return course, waypoints, source, length, None


def suite_row(row):
    return {
        "id": row["id"], "path": Path(row["course_file"]).name,
        **{field: row[field] for field in (
            "course_sha256", "canonical_geometry_sha256", "source_template",
            "family", "difficulty", "tags", "jump_count",
        )},
        **({"challenge_jump": row["challenge"]["jump"],
            "challenge_jumps": [{"jump": entry["jump"], "family": entry["family"]}
                                for entry in challenge_sequence(row["challenge"])]} if "challenge" in row else {}),
    }


def snapshots(folder, split, entries):
    lines = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in entries)
    write_text(folder / "manifest.jsonl", lines)
    if split != "final" or Counter(row["family"] for row in entries) == COUNTS[split]:
        path = folder / "suite.json"
        suite = {
            "schema": 1, "split": SPLITS[split],
            "courses": [suite_row(row) for row in entries],
        }
        if split == "final":
            suite["freeze_sha256"] = json.loads((folder / "course-freeze.json").read_bytes())["freeze_sha256"]
        if path.exists():
            previous = json.loads(path.read_bytes())
            previous.pop("created_utc")
            if previous == suite:
                return
            if split == "final":
                raise ValueError("the published final suite differs from its committed course entries")
        write_json(path, {**suite, "created_utc": stamp()})


def publish_file(path, contents):
    if path.exists():
        # Recover after either file was written before its manifest entry became visible.
        if path.read_bytes() != contents:
            raise ValueError(f"different bytes already published at {path}")
    else:
        write_bytes(path, contents, replace=False)


def publish(folder, split, family, index, attempt, source, length, verified, actions, challenge):
    raw_course, trace, run, staged, jumps, mirrored, _ = verified
    course = json.loads(raw_course)
    course_id = course["id"]
    canonical = canonical_geometry(raw_course)
    with (folder.parent / "courses.lock").open("a+b") as lock:
        flock(lock, LOCK_EX)
        entries = entries_for(folder)
        peers = [row for other in ("train", "dev") if other != split
                 for row in entries_for(folder.parent / other)]
        if any(row["source_template"] == source for row in peers):
            raise ValueError(f"source template {source} spans campaign splits")
        if any(row["canonical_geometry_sha256"] == canonical for row in entries + peers):
            return False
        if sum(row["family"] == family for row in entries) != index:
            raise RuntimeError(f"concurrent generator already published {split}/{family}/{index}")
        replay_path = folder / f"{course_id}.json"
        course_path = folder / f"{course_id}.course.json"
        replay_bytes = json_text(trace, pretty=False).encode("utf-8")
        publish_file(replay_path, replay_bytes)
        publish_file(course_path, raw_course)
        difficulty = "introductory" if length <= 5 else "intermediate" if length <= 8 else "advanced"
        if challenge is not None:
            difficulty = "advanced" if length >= 8 else "intermediate"
        row = {
            "id": course_id, "split": split, "family": family, "source_template": source,
            "difficulty": difficulty, "tags": [family, f"{length}-jumps"],
            "seed_namespace": NAMESPACES[split], "sample_index": index, "candidate_index": attempt,
            "course_file": course_path.relative_to(ROOT).as_posix(),
            "replay_file": replay_path.relative_to(ROOT).as_posix(),
            "course_sha256": digest(raw_course), "replay_sha256": digest(replay_bytes),
            "geometry_sha256": geometry_hash(course), "canonical_geometry_sha256": canonical,
            "jump_count": length, "native_ticks": run["ticks"], "staged_native_ticks": staged["ticks"],
            "status": run["status"], "completed_targets": run["completed_targets"],
            "goal_landings": run["goal_landings"], "verified_jumps": jumps, "mirrored_ok": mirrored,
            "fall_below_y": min(point["position"]["y"] for point in course["blocks"]) - 4.0,
            "actions": actions,
        }
        if challenge is not None:
            row["challenge"] = challenge
            row["tags"].extend(f"{entry['family']}-jump-{entry['jump']}" for entry in challenge_sequence(challenge))
        snapshots(folder, split, [*entries, row])
    print(f"{course_id} {source} {run['ticks']} ticks, candidate {attempt + 1}", flush=True)
    return True


def generate(folder, split, family, count, resources, historical):
    existing = entries_for(folder)
    start = sum(row["family"] == family for row in existing)
    for index in range(start, count):
        for attempt in range(MAX_CANDIDATES):
            seed = (NAMESPACES[split], index, attempt)
            if family != "ordinary":
                seed = (*seed, FAMILIES.index(family) + 1)
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            if family != "ordinary":
                sampled = construct(split, family, index, rng)
            else:
                sampled = sample_ordinary(split, index, rng)
            if sampled is None:
                continue
            course, waypoints, source, length, challenge = sampled
            if historical and canonical_geometry(json_text(course).encode("utf-8")) in historical:
                continue
            if challenge is None:
                actions, _ = solve_course_witness(course, waypoints, resources)
            else:
                actions = solve(course, waypoints, challenge, resources)
            if actions is None:
                continue
            try:
                verified = verify_and_build_trace(course, actions, resources, min_jump_velocity=jump_velocity(challenge))
                if challenge is not None:
                    for entry in challenge_sequence(challenge):
                        entry["evidence"] = verify_challenge(course, entry, verified[1], verified[4], actions, resources)
                    selected = next(entry for entry in challenge_sequence(challenge) if entry["jump"] == challenge["jump"])
                    challenge["evidence"] = selected["evidence"]
            except (AssertionError, ValueError):
                continue
            if len(verified[4]) != length or len(actions) != verified[2]["ticks"]:
                continue
            if publish(folder, split, family, index, attempt, source, length, verified, actions, challenge):
                break
        else:
            raise RuntimeError(f"{split}/{family}/{index + 1}: exhausted native search candidates")


def challenge_sequence(challenge):
    return [] if challenge is None else challenge.get("sequence", [challenge])


def jump_velocity(challenge):
    return -np.inf if any(entry["family"] == "low_ceiling" for entry in challenge_sequence(challenge)) else 0.30


def validate_freeze(path):
    """Read only checkpoint identities until all three frozen checkpoint files are authenticated."""
    raw = path.read_bytes()
    manifest = json.loads(raw)
    frozen = datetime.fromisoformat(manifest["frozen_utc"])
    if frozen.utcoffset() is None or frozen >= datetime.now(timezone.utc):
        raise ValueError("the policy freeze must have a past UTC timestamp")
    actors = manifest["checkpoints"]
    expected = {"candidate", "matched_baseline", "historical"}
    if len(actors) != len(expected) or {actor["role"] for actor in actors} != expected:
        raise ValueError("the freeze must identify the candidate, matched baseline and historical actors")
    if len({actor["sha256"] for actor in actors}) != len(expected):
        raise ValueError("the freeze must contain distinct checkpoint digests")
    for actor in actors:
        with (path.parent / actor["path"]).open("rb") as checkpoint:
            actual = file_digest(checkpoint, "sha256").hexdigest()
        if actual != actor["sha256"]:
            raise ValueError(f"frozen checkpoint bytes differ for {actor['role']}")
    return {"freeze_sha256": digest(raw), "frozen_utc": manifest["frozen_utc"]}


def verify(folder, resources, historical):
    entries = entries_for(folder)
    counts = Counter(row["family"] for row in entries)
    if not counts:
        raise ValueError(f"no published courses in {folder}")
    shapes = {row["canonical_geometry_sha256"] for row in entries}
    if len(shapes) != len(entries) or len({row["id"] for row in entries}) != len(entries):
        raise ValueError(f"duplicate canonical geometry or course ID in {folder}")
    sources = {row["source_template"] for row in entries}
    for split in ("train", "dev"):
        if folder.name == split:
            continue
        peers = entries_for(folder.parent / split)
        if shapes.intersection(row["canonical_geometry_sha256"] for row in peers):
            raise ValueError(f"canonical geometry overlaps the {split} split")
        if sources.intersection(row["source_template"] for row in peers):
            raise ValueError(f"source templates overlap the {split} split")
    if shapes & historical:
        raise ValueError("canonical geometry overlaps the historical rehearsal training set")
    suite = json.loads((folder / "suite.json").read_bytes())
    if (suite["schema"] != 1 or suite["split"] != SPLITS[folder.name]
            or suite["courses"] != [suite_row(row) for row in entries]):
        raise ValueError("geometry suite does not match the witness manifest")
    if folder.name == "final" and counts != COUNTS["final"]:
        raise ValueError("the final suite does not fill all committed quotas")
    if folder.name == "final":
        binding = json.loads((folder / "course-freeze.json").read_bytes())
        if (suite["freeze_sha256"] != binding["freeze_sha256"]
                or datetime.fromisoformat(suite["created_utc"]) <= datetime.fromisoformat(binding["frozen_utc"])):
            raise ValueError("the final suite freeze identity or chronology differs")
    for row in entries:
        course_file = ROOT / row["course_file"]
        replay_file = ROOT / row["replay_file"]
        raw, replay = course_file.read_bytes(), replay_file.read_bytes()
        if digest(raw) != row["course_sha256"] or digest(replay) != row["replay_sha256"]:
            raise ValueError(f"course file or replay digest differs for {row['id']}")
        rebuilt_course, trace, run, staged, jumps, mirrored, _ = verify_and_build_trace(
            json.loads(raw), row["actions"], resources, min_jump_velocity=jump_velocity(row.get("challenge")),
        )
        if (rebuilt_course != raw or trace != json.loads(replay) or jumps != row["verified_jumps"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or mirrored != row["mirrored_ok"] or canonical_geometry(raw) != row["canonical_geometry_sha256"]):
            raise ValueError(f"native evidence differs for {row['id']}")
        for entry in challenge_sequence(row.get("challenge")):
            evidence = verify_challenge(json.loads(raw), entry, trace, jumps, row["actions"], resources)
            if evidence != entry["evidence"]:
                raise ValueError(f"native challenge evidence differs for {row['id']}")
    lengths = dict(sorted(Counter(row["jump_count"] for row in entries).items()))
    sequence_count = sum(len(challenge_sequence(row.get("challenge"))) > 1 for row in entries)
    print(f"{folder.name}: verified {len(entries)} courses {dict(counts)}, lengths {lengths}, "
          f"multi-obstacle {sequence_count}, historical comparison {len(historical)} geometries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    parser.add_argument("--family", choices=("all", "ordinary", "obstacles", *FAMILIES))
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--historical-training", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT) or (args.count is not None and args.count < 1):
        parser.error("provide a workspace output directory and a positive course count")
    folder = out / args.split
    if args.split == "final":
        if args.freeze is None or args.count is not None or args.family not in (None, "all"):
            parser.error("the reserved final suite requires --freeze and uses its committed quotas")
        binding = validate_freeze(args.freeze.resolve(strict=True))
        marker = folder / "course-freeze.json"
        if args.command == "generate":
            folder.mkdir(parents=True, exist_ok=True)
            publish_file(marker, json_text(binding).encode("utf-8"))
        elif json.loads(marker.read_bytes()) != binding:
            raise ValueError("the final course suite is bound to a different checkpoint freeze")
    resources = Resources(str(args.resources.resolve()))
    historical_path = args.historical_training
    if historical_path is None and DEFAULT_HISTORICAL.is_file():
        historical_path = DEFAULT_HISTORICAL
    historical = historical_geometry(historical_path)
    if args.command == "verify":
        verify(folder, resources, historical)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        selection = args.family or ("all" if args.split == "final" else "ordinary")
        if selection == "all":
            families = ("ordinary", *FAMILIES)
        elif selection == "obstacles":
            families = FAMILIES
        else:
            families = (selection,)
        counts = {family: COUNTS[args.split][family] if args.count is None else args.count for family in families}
        if len(families) == 1:
            generate(folder, args.split, families[0], counts[families[0]], resources, historical)
        else:
            for index in range(1, max(counts.values()) + 1):
                for family in families:
                    if index <= counts[family]:
                        generate(folder, args.split, family, index, resources, historical)
        with (folder.parent / "courses.lock").open("a+b") as lock:
            flock(lock, LOCK_EX)
            snapshots(folder, args.split, entries_for(folder))


if __name__ == "__main__":
    main()
