"""Generate and independently replay a balanced, approximately 10,000-course train pool."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from diverse_ppo import DEFAULT_FREEZE, DEFAULT_V3_SUITE, benchmark_identities, exclusion_sets, load_train_witnesses
from diverse_splits import ACTION_VERSION, DEFAULT_RESOURCES, PIN, ROOT, SEEDS, WORLD_SEED, course_metadata, digest, v1, v2
from diverse_train_pool import load_pool, publish_course, replay_pool, statistics
from multicourse_policy import geometry
from parkour_probe_cases import course_json
from run_voxel_campaign import keep_awake
from staged_training import positive
from train_report import write_json


RECEIPT = ROOT / "research/data/diverse_voxel_train_10k_v1.json"
PROFILE = "diverse-voxel-10k"
V1_TARGET = 6_700
V1_SEEDS = range(81000, 81120)
V2_SEEDS = range(82000, 82140)
V1_SLOTS, V2_SLOTS = 140, 54
# Preserve the original short hard-course seeds and broaden subsequent continuations.
LONG_HARD_FROM_SEED = 82024
OPENINGS = {
    "4+0": (v2.OPEN_FOUR, "hard-4x0-dyp0-r3"),
    "3+1": (v2.RISE_THREE, "hard-3x0-dyp1-r3", "hard-3x0-dyp1-r4"),
    "4x1": ("hard-4x1-dyp0-corner1", "hard-4x1-dyp0-corner2"),
    "2bc-gap3": (v2.TUNNEL_TWO,),
    "3bc-gap3": (v2.TUNNEL_THREE,),
    "neo-1-aligned-dyp0": ("neo-1-aligned-dyp0-r2", "neo-1-aligned-dyp0-r3", "neo-1-aligned-dyp0-r4"),
    "neo-2-aligned-dyp0": (v2.DOUBLE_NEO,),
}
V2_TARGETS = {**dict.fromkeys(OPENINGS, 350), "dense_multi_obstacle": 425, "sparse_route": 425}


def core_occupancy(row):
    """Ignore non-route clutter when checking train for repeated layouts."""
    if not row.get("plan", {}).get("clutter"):
        return row["occupancy_sha256"]
    plan = replace(v1.restore_plan(row["plan"]), clutter=())
    return geometry(v1.course_bytes(course_json(plan)))


def slot_10k_valid(row):
    if row["generator"] == "v1":
        return row["seed"] in V1_SEEDS and 0 <= row["slot"] < V1_SLOTS and row.get("quota") == "v1"
    return (row["generator"] == "v2" and row["seed"] in V2_SEEDS and 0 <= row["slot"] < V2_SLOTS
            and row.get("quota") in V2_TARGETS and row["quota"] in row["buckets"])


def pool_10k_statistics(courses, benchmarks):
    stats = statistics(courses, benchmarks)
    quotas = Counter(row["quota"] for row, _ in courses)
    cores = {core_occupancy(row) for row, _ in courses}
    excluded_cores = {core_occupancy(row) for cases in benchmarks.values() for row, _ in cases}
    stats.update(quotas=dict(sorted(quotas.items())), unique_core_occupancies=len(cores),
                 eval_core_occupancy_intersections=len(cores & excluded_cores))
    if (quotas != {"v1": V1_TARGET, **V2_TARGETS} or len(cores) != len(courses)
            or cores & excluded_cores or stats["unique_occupancies"] != len(courses)
            or not 9_500 <= stats["count"] <= 10_500 or not .65 <= quotas["v1"] / len(courses) <= .70
            or any(not slot_10k_valid(row) for row, _ in courses)):
        raise ValueError("balanced pool quotas, seeds or geometry boundaries changed")
    return stats


def initial_worker(resources, version):
    if version == "v1":
        v1.initialise(resources)
    else:
        v2.initialise(resources, True)


def candidate(job):
    version, seed, ordinal, slot, quota = job
    if version == "v1":
        row, raw, failures = v1.generate_slot((seed, ordinal, slot, False))
    else:
        row, raw, _, failures = v2.generate_slot((slot, seed, ordinal, False))
    if row is not None:
        row.update(generator=version, seed=seed, split="train", quota=quota)
        row.update(course_metadata(raw, row))
    return row, raw, failures


def v2_slot(seed, ordinal, quota):
    rng = Random(f"diverse-voxel-10k:{seed}:{ordinal}")
    if quota == "sparse_route":
        return v2.Slot("sparse", v2.OPEN_FOUR, rng.randint(8, 12), sparse=1 + rng.randrange(2))
    if quota == "dense_multi_obstacle":
        return v2.Slot("dense", v2.OPEN_FOUR, rng.randint(8, 12), interior_neo=bool(rng.randrange(2)))
    opening = rng.choice(OPENINGS[quota])
    exit_runway = rng.randint(1, 2) if quota == "neo-1-aligned-dyp0" else 0
    jumps = rng.randint(8, 10) if seed >= LONG_HARD_FROM_SEED else rng.randint(6, 7)
    return v2.Slot(opening, opening, jumps, exit_runway=exit_runway)


def build(args, frozen, freeze_sha, v3_sha, benchmarks):
    if args.out.joinpath("receipt.json").exists():
        raise ValueError("pool is already published")
    jobs_by_version = (("v1", V1_SEEDS), ("v2", V2_SEEDS))
    if (set(V1_SEEDS) & set(V2_SEEDS) or (set(V1_SEEDS) | set(V2_SEEDS)) &
            (set(SEEDS) | {meta["seed"] for meta in frozen["splits"].values()})):
        raise ValueError("generation seeds overlap the split freeze")
    shards = args.out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    fingerprints, occupancies = exclusion_sets(benchmarks)
    cores = {core_occupancy(row) for cases in benchmarks.values() for row, _ in cases}
    accepted, sources, counts = [], {}, Counter()
    quotas = {"v1": V1_TARGET, **V2_TARGETS}

    def keep(row, raw):
        fingerprint, occupancy, core = row["fingerprint"], row["occupancy_sha256"], core_occupancy(row)
        if fingerprint in fingerprints or occupancy in occupancies or core in cores:
            return "duplicate_geometry"
        if not slot_10k_valid(row):
            return "missed_quota"
        if counts[row["quota"]] >= quotas[row["quota"]]:
            return "quota_full"
        fingerprints.add(fingerprint)
        occupancies.add(occupancy)
        cores.add(core)
        counts[row["quota"]] += 1
        accepted.append((row, raw))
        return None

    bank = v2.recipes()
    if any(opening not in bank for variants in OPENINGS.values() for opening in variants):
        raise ValueError("hard quota is missing its certified opening")
    v1_bank = v1.Bank()
    for version, seeds in jobs_by_version:
        targets = {"v1": V1_TARGET} if version == "v1" else V2_TARGETS
        with ProcessPoolExecutor(args.workers, initializer=initial_worker, initargs=(args.resources, version)) as workers:
            for seed in seeds:
                remaining = [quota for quota in targets if counts[quota] < targets[quota]]
                if not remaining:
                    break
                shard = shards / f"{seed}.json"
                if shard.exists():
                    record = json.loads(shard.read_bytes())
                    for row in record["rows"]:
                        raw = (args.out / row["course"]).read_bytes()
                        if row["seed"] != seed or row["generator"] != version or any(
                            row[key] != value for key, value in course_metadata(raw, row).items()
                        ) or keep(row, raw):
                            raise ValueError(f"saved generation shard changed: {shard}")
                else:
                    if version == "v1":
                        jobs = [(version, seed, i, slot, "v1")
                                for i, slot in enumerate(v1_bank.slots(V1_SLOTS, seed, fast=False))]
                    else:
                        quotas_for_seed = [remaining[i % len(remaining)] for i in range(V2_SLOTS)]
                        jobs = [(version, seed, i, v2_slot(seed, i, quota), quota)
                                for i, quota in enumerate(quotas_for_seed)]
                    outcomes, failures, rows = Counter(), Counter(), []
                    for row, raw, rejected in workers.map(candidate, jobs):
                        failures.update(item["code"] for item in rejected)
                        reason = keep(row, raw) if row is not None else "exhausted"
                        outcomes[reason or "accepted"] += 1
                        if reason is None:
                            publish_course(args.out, row, raw)
                            rows.append(row)
                    record = {"rows": rows, "outcomes": dict(outcomes), "failure_codes": dict(failures)}
                    write_json(shard, record)
                sources[str(seed)] = {"generator": version, "outcomes": record["outcomes"],
                                      "failure_codes": record["failure_codes"]}
                print(f"{version} seed {seed}: {record['outcomes']}; totals {dict(counts)}", flush=True)
        if any(counts[quota] != target for quota, target in targets.items()):
            raise ValueError(f"ran out of {version} seeds with unmet quotas: {counts}")

    stats = pool_10k_statistics(accepted, benchmarks)
    manifest = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode() for row, _ in accepted)
    (args.out / "manifest.jsonl").write_bytes(manifest)
    print(f"independently replaying all {len(accepted)} accepted witnesses", flush=True)
    replayed = replay_pool(args.out, accepted, args.resources, args.workers)
    receipt = {"schema": 1, "profile": PROFILE, "horizon_commit": PIN, "action_version": ACTION_VERSION,
               "replay_world_seed": WORLD_SEED, "freeze_sha256": freeze_sha, "v3_suite_sha256": v3_sha,
               "manifest_sha256": digest(manifest), "sources": sources, "pool": stats, "replayed": replayed}
    write_json(args.out / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--v3-suite", type=Path, default=DEFAULT_V3_SUITE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--workers", type=positive, default=8)
    parser.add_argument("--expect", type=Path, default=RECEIPT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with keep_awake():
        _, frozen, freeze_sha = load_train_witnesses(args.dataset, DEFAULT_FREEZE)
        benchmarks = benchmark_identities(args.dataset, frozen, args.v3_suite)
        v3_sha = digest(args.v3_suite.read_bytes())
        if args.verify_only:
            courses, receipt, _ = load_pool(args.out, freeze_sha, v3_sha, benchmarks, args.expect)
            print(f"verifying and independently replaying {len(courses)} courses", flush=True)
            if replay_pool(args.out, courses, args.resources, args.workers) != receipt["replayed"]:
                raise ValueError("independent replay count changed")
        else:
            receipt = build(args, frozen, freeze_sha, v3_sha, benchmarks)
    print(json.dumps({"pool": receipt["pool"], "replayed": receipt["replayed"],
                      "manifest_sha256": receipt["manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    from diverse_voxel_pool import main as cli

    cli()
