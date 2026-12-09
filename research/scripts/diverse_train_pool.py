"""Build and independently replay a train-only pool against the frozen benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
from random import Random

from diverse_ppo import DEFAULT_FREEZE, DEFAULT_V3_SUITE, benchmark_identities, exclusion_sets, load_train_witnesses
from diverse_splits import (ACTION_VERSION, COUNTS, DEFAULT_RESOURCES, PIN, ROOT, WORLD_SEED, course_metadata,
                            digest, init_replay, replay_job, v1, v2)
from diverse_parkour_generator import palettes, rotate_actions, transform
from horizon_parkour import Resources
from multicourse_policy import geometry
from parkour_campaign_audit import course_fingerprint
from parkour_course_oracle import Rejected
from staged_training import positive
from train_report import write_json


DEFAULT_RECEIPT = ROOT / "research/data/diverse_plr_scale_train_v1.json"
DEFAULT_SEEDS = tuple(range(70124, 70130))
VARIANTS = {
    "4x1": ("hard-4x1-dyp0-corner1", "hard-4x1-dyp0-corner2"),
    "neo-1-aligned-dyp0": ("neo-1-aligned-dyp0-r3", "neo-1-aligned-dyp0-r4"),
}
VARIANTS_PER_MECHANIC = 2


def slot_valid(row):
    version, ordinal = row["generator"], row["slot"]
    if "variant" not in row:
        return version in COUNTS and 0 <= ordinal < COUNTS[version]
    if version != "v2" or not COUNTS["v2"] <= ordinal < COUNTS["v2"] + len(VARIANTS) * VARIANTS_PER_MECHANIC:
        return False
    mechanic = tuple(VARIANTS)[(ordinal - COUNTS["v2"]) // VARIANTS_PER_MECHANIC]
    return row["variant"]["mechanic"] == mechanic and mechanic in row["buckets"]


def boundary_report(courses, benchmarks):
    train_fingerprints, train_occupancies = exclusion_sets({"train": courses})
    result = {}
    for split, cases in benchmarks.items():
        fingerprints, occupancies = exclusion_sets({split: cases})
        result[split] = {"course_fingerprints": len(train_fingerprints & fingerprints),
                         "occupancy_fingerprints": len(train_occupancies & occupancies)}
    return result


def statistics(courses, benchmarks):
    rows = [row for row, _ in courses]
    return {
        "count": len(rows), "unique_fingerprints": len({row["fingerprint"] for row in rows}),
        "unique_occupancies": len({row["occupancy_sha256"] for row in rows}),
        "by_seed": dict(sorted(Counter(str(row["seed"]) for row in rows).items())),
        "by_generator": dict(sorted(Counter(row["generator"] for row in rows).items())),
        "buckets": dict(sorted(Counter(bucket for row in rows for bucket in row["buckets"]).items())),
        "intersections": boundary_report(courses, benchmarks),
    }


def load_pool(pool, freeze_sha, v3_sha, benchmarks, expected=DEFAULT_RECEIPT):
    receipt_bytes = expected.read_bytes()
    if digest((pool / "receipt.json").read_bytes()) != digest(receipt_bytes):
        raise ValueError("local training pool differs from the expected receipt")
    receipt = json.loads(receipt_bytes)
    manifest = (pool / "manifest.jsonl").read_bytes()
    if (receipt["schema"] != 1 or receipt["horizon_commit"] != PIN or receipt["action_version"] != ACTION_VERSION
            or receipt["replay_world_seed"] != WORLD_SEED or receipt["freeze_sha256"] != freeze_sha
            or receipt["v3_suite_sha256"] != v3_sha or receipt["manifest_sha256"] != digest(manifest)):
        raise ValueError("training pool provenance differs from the frozen benchmark")
    profile = receipt.get("profile")
    if profile is None:
        validate_slot = slot_valid
    elif profile == "diverse-voxel-10k":
        from diverse_voxel_pool import pool_10k_statistics, slot_10k_valid

        validate_slot = slot_10k_valid
    else:
        raise ValueError(f"unknown training pool profile: {profile}")
    courses = []
    slots = set()
    for line in manifest.splitlines():
        row = json.loads(line)
        identity, seed, version, ordinal = (row[key] for key in ("id", "seed", "generator", "slot"))
        slot = (seed, version, ordinal)
        path = Path(row["course"])
        if (row["split"] != "train" or str(seed) not in receipt["sources"] or not validate_slot(row) or slot in slots
                or path.parts != ("courses", version, f"{identity}.json")):
            raise ValueError(f"invalid training pool row: {identity}")
        raw = (pool / path).read_bytes()
        if any(row[key] != value for key, value in course_metadata(raw, row).items()):
            raise ValueError(f"training pool course changed: {identity}")
        slots.add(slot)
        courses.append((row, raw))
    stats = pool_10k_statistics(courses, benchmarks) if profile else statistics(courses, benchmarks)
    if (stats != receipt["pool"] or (profile is None and not 940 <= len(courses) <= 1128)
            or receipt["replayed"] != len(courses) or stats["unique_fingerprints"] != len(courses)
            or any(any(counts.values()) for counts in stats["intersections"].values())):
        raise ValueError("training pool is incomplete, duplicated, or overlaps evaluation")
    return courses, receipt, digest(receipt_bytes)


def batch_candidates(batches, seed, version):
    folder = batches / str(seed) / version
    summary = json.loads((folder / "summary.json").read_bytes())
    rows = v1.load_manifest(folder)
    if (summary["seed"] != seed or summary["action_version"] != ACTION_VERSION or summary["fast"]
            or summary.get("horizon_commit", PIN) != PIN or summary["requested"] != COUNTS[version]
            or summary["published"] != len(rows)
            or len({row["slot"] for row in rows}) != len(rows)):
        raise ValueError(f"unexpected certified generator batch: {folder}")
    for row in rows:
        path = Path(row["course"])
        if (len(path.parts) != (3 if version == "v1" else 2) or path.parts[0] != "courses"
                or ".." in path.parts or path.suffix != ".json"):
            raise ValueError(f"unexpected source course path: {path}")
        raw = (folder / path).read_bytes()
        if digest(raw) != row["sha256"] or not 0 <= row["slot"] < COUNTS[version]:
            raise ValueError(f"invalid generator candidate: {row['course']}")
        row = {**row, "seed": seed, "generator": version, "split": "train"}
        yield {**row, **course_metadata(raw, row)}, raw


def replay_pool(pool, courses, resources, workers):
    jobs = ((pool.parent, pool.name, row) for row, _ in courses)
    with ProcessPoolExecutor(workers, initializer=init_replay, initargs=(resources,)) as executor:
        return sum(1 for _ in executor.map(replay_job, jobs))


def runway_variant(seed, ordinal, mechanic, bank, resources, fingerprints, occupancies):
    """Widen contiguous rows of a certified approach while retaining its takeoff lip."""
    rng = Random(f"diverse-scale-runway:{seed}:{ordinal}")
    options = []
    for template in VARIANTS[mechanic]:
        approach = bank[template].plan.pads[0][:-1]
        for first in range(len(approach)):
            for end in range(first + 1, len(approach) + 1):
                for side in (-1, 1):
                    for width in (1, 2):
                        options.append((template, first, end, side, width))
    rng.shuffle(options)
    for attempt, (template, first, end, side, width) in enumerate(options):
        recipe = bank[template]
        runway, landing = recipe.plan.pads
        wings = tuple((x + side * offset, y, z) for x, y, z in runway[first:end] for offset in range(1, width + 1))
        identity = f"diverse-v2-{seed:x}-{ordinal:03d}-wide-{mechanic}"
        plan = replace(recipe.plan, name=identity, pads=((runway[0], *wings, *runway[1:]), landing))
        mirror = bool(rng.getrandbits(1))
        plan = transform(plan, rng.randrange(4), mirror, (rng.randint(-12, 12), 0, rng.randint(-12, 12)))
        actions = rotate_actions(recipe.actions, mirror)
        course = palettes(plan, rng)
        raw = v1.course_bytes(course)
        if course_fingerprint(course) in fingerprints or geometry(raw) in occupancies:
            continue
        try:
            receipt = v2.certify(course, plan, actions, resources)
            v2.publication_shortcuts(course, plan, actions, receipt, resources)
        except Rejected:
            continue
        row = {"seed": seed, "slot": ordinal, "generator": "v2", "split": "train", "attempt": attempt,
               "plan": asdict(plan), "actions": actions, "omitted": [], "receipt": v2.serialise(receipt),
               "variant": {"mechanic": mechanic, "template": template, "first_row": first,
                           "row_count": end - first, "side": side, "width": width}}
        row.update(course_metadata(raw, row))
        if not slot_valid(row):
            raise ValueError(f"runway variant did not retain its certified mechanic: {identity}")
        return row, raw
    raise ValueError(f"no certified unseen runway variant for {mechanic} at seed {seed} slot {ordinal}")


def publish_course(out, row, raw):
    dest = out / row["course"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)


def build_pool(args, base, freeze_sha, v3_sha, benchmarks):
    base_seed = base[0][0]["seed"]
    excluded_seeds = {row["seed"] for split in ("dev", "held-out") for row, _ in benchmarks[split]}
    if (len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0
            or set(args.seeds).intersection({base_seed, *excluded_seeds})):
        raise ValueError("training generation seeds must be distinct from the frozen splits")
    args.out.mkdir(parents=True, exist_ok=False)
    fingerprints, occupancies = exclusion_sets(benchmarks)
    accepted, rejected = [], []
    sources = {}
    seen = set()
    for seed in (base_seed, *sorted(args.seeds)):
        sources[str(seed)] = {}
        for version in COUNTS:
            candidates = ([pair for pair in base if pair[0]["generator"] == version] if seed == base_seed
                          else list(batch_candidates(args.batches, seed, version)))
            counts = Counter(candidates=len(candidates))
            for row, raw in candidates:
                fingerprint, occupancy = row["fingerprint"], row["occupancy_sha256"]
                reasons = [reason for reason, collides in (
                    ("eval_fingerprint", fingerprint in fingerprints), ("eval_occupancy", occupancy in occupancies),
                    ("train_fingerprint", fingerprint in seen),
                ) if collides]
                if reasons:
                    rejected.append({"id": row["id"], "fingerprint": fingerprint, "occupancy_sha256": occupancy,
                                     "reasons": reasons})
                    counts.update(reasons)
                    continue
                seen.add(fingerprint)
                counts["accepted"] += 1
                publish_course(args.out, row, raw)
                accepted.append((row, raw))
            sources[str(seed)][version] = dict(counts)
    resources = Resources(str(args.resources))
    bank = v2.recipes()
    variant_occupancies = occupancies | {row["occupancy_sha256"] for row, _ in accepted}
    for seed in sorted(args.seeds):
        ordinal = COUNTS["v2"]
        for mechanic in VARIANTS:
            for _ in range(VARIANTS_PER_MECHANIC):
                row, raw = runway_variant(seed, ordinal, mechanic, bank, resources, fingerprints | seen, variant_occupancies)
                seen.add(row["fingerprint"])
                variant_occupancies.add(row["occupancy_sha256"])
                publish_course(args.out, row, raw)
                accepted.append((row, raw))
                ordinal += 1
        sources[str(seed)]["v2_runway_variants"] = {"accepted": ordinal - COUNTS["v2"]}
    stats = statistics(accepted, benchmarks)
    if not 940 <= stats["count"] <= 1128 or any(any(counts.values()) for counts in stats["intersections"].values()):
        raise ValueError(f"training pool failed size or boundary check: {stats}")
    manifest = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                        for row, _ in accepted)
    (args.out / "manifest.jsonl").write_bytes(manifest)
    receipt = {"schema": 1, "horizon_commit": PIN, "action_version": ACTION_VERSION, "replay_world_seed": WORLD_SEED,
               "freeze_sha256": freeze_sha, "v3_suite_sha256": v3_sha, "manifest_sha256": digest(manifest),
               "sources": sources, "pool": stats, "rejected": rejected,
               "replayed": replay_pool(args.out, accepted, args.resources, args.workers)}
    write_json(args.out / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--v3-suite", type=Path, default=DEFAULT_V3_SUITE)
    parser.add_argument("--batches", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--workers", type=positive, default=8)
    parser.add_argument("--expect", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    base, frozen, freeze_sha = load_train_witnesses(args.dataset, DEFAULT_FREEZE)
    benchmarks = benchmark_identities(args.dataset, frozen, args.v3_suite)
    v3_sha = digest(args.v3_suite.read_bytes())
    if args.verify_only:
        courses, receipt, _ = load_pool(args.out, freeze_sha, v3_sha, benchmarks, args.expect)
        if replay_pool(args.out, courses, args.resources, args.workers) != receipt["replayed"]:
            raise ValueError("independent witness replay count changed")
    else:
        if args.batches is None:
            parser.error("building the pool requires --batches")
        receipt = build_pool(args, base, freeze_sha, v3_sha, benchmarks)
    print(json.dumps({**receipt["pool"], "replayed": receipt["replayed"],
                      "manifest_sha256": receipt["manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
