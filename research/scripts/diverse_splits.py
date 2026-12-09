"""Freeze and independently replay seed-separated V1 and V2 Course v1 splits."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys

import diverse_parkour as v1
import diverse_parkour_v2 as v2
from diverse_v2_oracle import OPEN_HARD, require_quotas
from generate_training_routes import DEFAULT_RESOURCES, ROOT
from horizon_parkour import ACTION_VERSION, Resources
from multicourse_policy import geometry
from parkour_campaign_audit import course_fingerprint
from parkour_course_oracle import require_coverage
from parkour_feasibility import PIN
from parkour_native_search import WORLD_SEED


SPLITS = ("train", "dev", "held-out")
COUNTS = {"v1": 140, "v2": 48}
SEEDS = (70119, 70120, 70121)
FLAT_NEOS = {"neo-1-aligned-dyp0", "neo-2-aligned-dyp0"}
IDENTITY = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_resources = None


def digest(raw):
    return sha256(raw).hexdigest()


def source_id(version, seed, slot):
    prefix = "diverse" if version == "v1" else "diverse-v2"
    return f"{prefix}-{seed:x}-{slot:03d}-"


def report_buckets(version, receipt):
    if version == "v1":
        return ["v1_general"]
    mechanics = {label for stage in receipt["mechanics"] for label in stage}
    hard = mechanics.intersection(OPEN_HARD.values())
    ceilings = {label for label in mechanics if label in ("2bc-gap3", "3bc-gap3")}
    flat = mechanics & FLAT_NEOS
    sparse = bool(receipt["sparse_route"])
    dense = 8 <= len(receipt["mechanics"]) <= 12 and not sparse
    buckets = {"v2", *hard, *ceilings, *flat}
    if hard:
        buckets.add("hard_gaps")
    if ceilings:
        buckets.add("ceilings")
    if flat:
        buckets.add("flat_aligned_neos")
    if dense:
        buckets.add("dense_multi_obstacle")
    if sparse:
        buckets.add("sparse_route")
    if mechanics.intersection(("4+0", "3+1")) or flat or dense or sparse:
        buckets.add("frontier")
    return sorted(buckets)


def course_metadata(raw, row):
    definition = json.loads(raw)
    version, slot, seed = (row[key] for key in ("generator", "slot", "seed"))
    identity = definition["id"]
    if not IDENTITY.fullmatch(identity) or not identity.startswith(source_id(version, seed, slot)):
        raise ValueError(f"course ID does not match the seed and quota slot: {identity}")
    return {
        "id": identity, "course": f"courses/{version}/{identity}.json",
        "sha256": digest(raw), "fingerprint": course_fingerprint(definition),
        "occupancy_sha256": geometry(raw), "buckets": report_buckets(version, row["receipt"]),
    }


def intersections(rows):
    exact = {split: {row["fingerprint"] for row in rows[split]} for split in SPLITS}
    occupancy = {split: {row["occupancy_sha256"] for row in rows[split]} for split in SPLITS}
    for split in SPLITS:
        if len(exact[split]) != len(rows[split]):
            raise ValueError(f"{split} contains duplicate Course v1 fingerprints")
    overlaps = {}
    for left, right in combinations(SPLITS, 2):
        common = exact[left] & exact[right]
        if common:
            raise ValueError(f"{left} and {right} share Course v1 fingerprints: {sorted(common)}")
        overlaps[f"{left}/{right}"] = {
            "course_fingerprints": 0, "occupancy_fingerprints": len(occupancy[left] & occupancy[right]),
        }
    return overlaps


def init_replay(path):
    global _resources
    _resources = Resources(str(path))


def replay_job(job):
    root, split, row = job
    raw = (root / split / row["course"]).read_bytes()
    verifier = v1.verify_row if row["generator"] == "v1" else v2.verify_row
    return verifier(row, raw, _resources)


def summarise(rows, receipts):
    first = [receipt for row, receipt in zip(rows, receipts, strict=True) if row["generator"] == "v1"]
    second = [receipt for row, receipt in zip(rows, receipts, strict=True) if row["generator"] == "v2"]
    require_coverage(first)
    first_stats = v1.progress(first, len(first), Counter(), {
        gap for row in rows if row["generator"] == "v1" for gap in v1.gap_cells(row["plan"])
    })
    v1.require_gap_coverage(first_stats)
    require_quotas(second)
    second_stats = v2.statistics(second, len(second))
    hard = second_stats["quota_counts"]
    buckets = Counter(bucket for row in rows for bucket in row["buckets"])
    if not all(hard.get(label) for label in OPEN_HARD.values()) or not buckets["dense_multi_obstacle"]:
        raise ValueError("the split must include every V2 hard gap and dense 8–12 jump courses")
    return {
        "count": len(rows), "v1": len(first), "v2": len(second), "replayed": len(receipts),
        "buckets": dict(buckets), "v1_axes": first_stats["coverage"],
        "v1_gap_elevation_cells": first_stats["verified_gap_cells"], "v2_certification": second_stats,
        "unique_occupancies": len({row["occupancy_sha256"] for row in rows}),
    }


def read_frozen(root):
    raw = (root / "frozen.json").read_bytes()
    frozen = json.loads(raw)
    if (frozen["schema"] != 1 or frozen["action_version"] != ACTION_VERSION
            or frozen["horizon_commit"] != PIN or frozen["replay_world_seed"] != WORLD_SEED
            or set(frozen["splits"]) != set(SPLITS)
            or len({row["seed"] for row in frozen["splits"].values()}) != len(SPLITS)
            or set(frozen["intersections"]) != {f"{left}/{right}" for left, right in combinations(SPLITS, 2)}
            or any(row["course_fingerprints"] != 0 for row in frozen["intersections"].values())):
        raise ValueError("invalid split freeze")
    return frozen, digest(raw)


def read_manifest(root, split, metadata):
    raw = (root / split / "manifest.jsonl").read_bytes()
    if digest(raw) != metadata["manifest_sha256"]:
        raise ValueError(f"{split} manifest digest changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    slots = Counter((row["generator"], row["slot"]) for row in rows)
    if slots != Counter((version, slot) for version, count in COUNTS.items() for slot in range(count)):
        raise ValueError(f"{split} manifest does not fill the generator slots exactly once")
    courses = []
    for row in rows:
        version, identity = row["generator"], row["id"]
        path = Path(row["course"])
        if (row["split"] != split or row["seed"] != metadata["seed"]
                or path.parts != ("courses", version, f"{identity}.json")
                or not IDENTITY.fullmatch(identity)):
            raise ValueError(f"unexpected split, seed, or course path: {row['course']}")
        definition = (root / split / path).read_bytes()
        if any(row[key] != value for key, value in course_metadata(definition, row).items()):
            raise ValueError(f"course metadata changed: {row['course']}")
        courses.append((row, definition))
    return courses


def replay_dataset(root, rows, metadata, resources, workers):
    overlaps = intersections(rows)
    jobs = [(root, split, row) for split in SPLITS for row in rows[split]]
    with ProcessPoolExecutor(workers, initializer=init_replay, initargs=(resources,)) as pool:
        receipts = iter(pool.map(replay_job, jobs))
        stats = {
            split: {**metadata[split], **summarise(rows[split], [next(receipts) for _ in rows[split]])}
            for split in SPLITS
        }
    return {
        "schema": 1, "horizon_commit": PIN, "action_version": ACTION_VERSION, "replay_world_seed": WORLD_SEED,
        "splits": stats, "intersections": overlaps,
    }


def unique_course(row, raw, seen, retry):
    """Keep the quota slot and RNG namespace when a certified candidate repeats."""
    while True:
        enriched = {**row, **course_metadata(raw, row)}
        if enriched["fingerprint"] not in seen:
            seen.add(enriched["fingerprint"])
            return enriched, raw
        next_row, raw = retry(row["attempt"] + 1)
        if next_row is None:
            raise ValueError(f"fingerprint collision exhausted {row['split']} {row['generator']} slot {row['slot']}")
        row = {**next_row, **{key: row[key] for key in ("split", "generator", "seed")}}


def freeze(batches, root, resources, workers):
    metadata = {}
    rows = {}
    seen = set()
    ready = set()
    root.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        folder = root / split
        folder.mkdir()
        rows[split] = []
        seeds = set()
        replacements = []
        for version, count in COUNTS.items():
            source = batches / split / version
            summary = json.loads((source / "summary.json").read_bytes())
            if (summary["fast"] or summary["action_version"] != ACTION_VERSION or summary["published"] != count
                    or summary.get("horizon_commit", PIN) != PIN):
                raise ValueError(f"expected a full pinned {version} batch of {count}: {source}")
            seed = summary["seed"]
            seeds.add(seed)
            slots = v1.Bank().slots(count, seed, fast=False) if version == "v1" else v2.batch_slots(count)
            for original in v1.load_manifest(source):
                raw = (source / original["course"]).read_bytes()
                if digest(raw) != original["sha256"]:
                    raise ValueError(f"source course bytes changed: {original['course']}")
                ordinal = original["slot"]

                def retry(attempt):
                    if version == "v1":
                        if version not in ready:
                            v1.initialise(resources)
                        ready.add(version)
                        return v1.generate_slot((seed, ordinal, slots[ordinal], False), start_attempt=attempt)[:2]
                    if version not in ready:
                        v2.initialise(resources, True)
                    ready.add(version)
                    return v2.generate_slot((slots[ordinal], seed, ordinal, False), start_attempt=attempt)[:2]

                row, raw = unique_course({**original, "split": split, "generator": version, "seed": seed},
                                         raw, seen, retry)
                if row["attempt"] != original["attempt"]:
                    replacements.append({"generator": version, "slot": ordinal, "from": original["attempt"],
                                         "to": row["attempt"]})
                target = folder / row["course"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                rows[split].append(row)
        if len(seeds) != 1:
            raise ValueError(f"{split} must use the same seed in V1 and V2")
        manifest = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                            for row in rows[split])
        (folder / "manifest.jsonl").write_bytes(manifest)
        metadata[split] = {"seed": seeds.pop(), "manifest_sha256": digest(manifest),
                           "fingerprint_replacements": replacements}
        # Exercise the exact reader used by training and evaluation before certifying.
        read_manifest(root, split, metadata[split])
    if len({row["seed"] for row in metadata.values()}) != len(SPLITS):
        raise ValueError("split seeds must be disjoint")
    frozen = replay_dataset(root, rows, metadata, resources, workers)
    v1.write_json(root / "frozen.json", frozen)
    return frozen


def verify(root, expected, resources, workers):
    if expected and expected.read_bytes() != (root / "frozen.json").read_bytes():
        raise ValueError("frozen provenance differs from the expected receipt")
    frozen, _ = read_frozen(root)
    metadata = {split: {key: row[key] for key in ("manifest_sha256", "seed", "fingerprint_replacements")}
                for split, row in frozen["splits"].items()}
    rows = {split: [row for row, _ in read_manifest(root, split, metadata[split])] for split in SPLITS}
    receipt = replay_dataset(root, rows, metadata, resources, workers)
    if json.loads(json.dumps(receipt)) != frozen:
        raise ValueError("independent replay differs from the frozen receipt")
    return frozen


def generate(batches, seeds, resources, workers):
    for split, seed in zip(SPLITS, seeds, strict=True):
        for version, tool in (("v1", "diverse_parkour"), ("v2", "diverse_parkour_v2")):
            folder = batches / split
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"{version}.log").open("xb") as log:
                subprocess.run([sys.executable, str(ROOT / "research/run.py"), tool, "generate",
                                "--out", str(folder / version), "--seed", str(seed),
                                "--count", str(COUNTS[version]), "--resources", str(resources),
                                "--workers", str(workers)], check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "freeze", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=Path, help="source batch tree (generate writes it, freeze reads it)")
    parser.add_argument("--seeds", type=int, nargs=3, default=SEEDS, metavar="SEED")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--expect", type=Path, help="require this byte-identical freeze receipt on verify")
    args = parser.parse_args()
    if (ACTION_VERSION != 7 or args.workers < 1 or min(args.seeds) < 0
            or len(set(args.seeds)) != len(SPLITS)):
        parser.error("Action v7, positive workers, and three distinct nonnegative seeds are required")
    if args.command == "verify":
        frozen = verify(args.out, args.expect, args.resources, args.workers)
    else:
        batches = args.batches or args.out.with_name(f"{args.out.name}-batches")
        if args.command == "generate":
            if args.out.exists() or batches.exists():
                parser.error("generation requires new output and batch directories")
            generate(batches, args.seeds, args.resources, args.workers)
        frozen = freeze(batches, args.out, args.resources, args.workers)
    for split in SPLITS:
        stats = frozen["splits"][split]
        print(f"{split:8} seed {stats['seed']}, {stats['v1']} V1 + {stats['v2']} V2, {stats['replayed']} replays")
    print(json.dumps(frozen["intersections"], sort_keys=True))


if __name__ == "__main__":
    main()
