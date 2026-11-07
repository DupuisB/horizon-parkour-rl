#!/usr/bin/env python3
"""Evaluate three fixed M6a1 policies on the unmodified M5b2-v1 benchmark."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

import gymnasium
import numpy as np

from horizon_parkour import ACTION_SIZES, ParkourBatch, Resources

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "benchmark/m5b2-v1"
MANIFEST_SHA256 = "98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c"
SPLITS = ("training", "validation", "evaluation")
POLICIES = ("inactive", "random", "scripted")
CONFIG = {"max_ticks": 40, "fall_below_y": 60.0}


def load_courses(exporter, splits):
    manifest = (FROZEN / "manifest.jsonl").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("the M5b2-v1 manifest differs from the frozen benchmark")
    courses = {split: [] for split in splits}
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "course.json"
        for row in manifest.splitlines():
            entry = json.loads(row)
            if entry["split"] in courses:
                case = entry["case"]
                subprocess.run([exporter, "course", FROZEN, case["id"], output], check=True)
                courses[entry["split"]].append((case["category"], output.read_text()))
    return courses


def policy_actions(policy, i, count, rng):
    if policy == "random":
        return rng.integers(0, ACTION_SIZES, size=(count, len(ACTION_SIZES)))
    if policy == "scripted":
        # M2's fixed two-platform fixture route, applied to every layout.
        return np.tile([int(i >= 2), 0, int(i == 8), int(i >= 5)], (count, 1))
    return np.zeros((count, len(ACTION_SIZES)), dtype=np.int64)


def stats(statuses, ticks, returns):
    counts = {
        "success": int(np.sum(statuses == "success")),
        "failure": int(np.sum(np.isin(statuses, ["fell", "invalid_player_state"]))),
        "truncation": int(np.sum(statuses == "truncated")),
    }
    n = len(ticks)
    if sum(counts.values()) != n:
        raise RuntimeError("unexpected final episode status")
    return {
        "episodes": n,
        "counts": counts,
        "rates": {key: count / n for key, count in counts.items()},
        "mean_episode_length": float(np.mean(ticks)),
        "mean_return": float(np.mean(returns)),
        "physics_ticks": int(ticks.sum()),
    }


def evaluate(batch, categories, policy, split, seed):
    observations, info = batch.reset(seed=seed)
    digest = sha256(observations.astype("<f4", copy=False).tobytes())
    active = np.ones(batch.num_envs, dtype=bool)
    returns = np.zeros(batch.num_envs, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64([seed, SPLITS.index(split)]))
    step_ns = 0
    for i in range(CONFIG["max_ticks"]):
        actions = policy_actions(policy, i, batch.num_envs, rng)
        start = perf_counter_ns()
        observations, rewards, terminated, truncated, info = batch.step(actions, active=active)
        step_ns += perf_counter_ns() - start
        returns += rewards
        digest.update(active.tobytes())
        digest.update(actions.astype(np.uint8).tobytes())
        digest.update(observations.astype("<f4", copy=False).tobytes())
        digest.update(rewards.astype("<f8", copy=False).tobytes())
        digest.update(info["tick"].astype("<u4", copy=False).tobytes())
        digest.update("\0".join(info["status"]).encode())
        active &= ~(terminated | truncated)
        if not active.any():
            break
    ticks, statuses = info["tick"], info["status"]
    report = {
        "overall": stats(statuses, ticks, returns),
        "by_category": {},
        "trace_sha256": digest.hexdigest(),
    }
    for category in sorted(set(categories)):
        mask = categories == category
        report["by_category"][category] = stats(statuses[mask], ticks[mask], returns[mask])
    return report, step_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="training")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exporter", type=Path, default=ROOT / "target/release/parkour-benchmark")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    splits = SPLITS if args.split == "all" else (args.split,)
    entries = load_courses(args.exporter.resolve(), splits)

    resources = Resources(os.environ["HORIZON_RESOURCES"])
    results = {}
    combined_ticks = 0
    combined_ns = [0, 0]
    for split, rows in entries.items():
        categories, courses = zip(*rows)
        categories = np.asarray(categories)
        batch = ParkourBatch(courses, resources=resources, **CONFIG)
        results[split] = {}
        try:
            for policy in POLICIES:
                report, step_ns = evaluate(batch, categories, policy, split, args.seed)
                replay, replay_ns = evaluate(batch, categories, policy, split, args.seed)
                if replay != report:
                    raise RuntimeError(f"nonreproducible {split} / {policy} rollout")
                ticks = report["overall"]["physics_ticks"]
                combined_ticks += ticks
                combined_ns[0] += step_ns
                combined_ns[1] += replay_ns
                report["step_seconds"] = [ns / 1e9 for ns in (step_ns, replay_ns)]
                report["ticks_per_second"] = [ticks * 1e9 / ns for ns in (step_ns, replay_ns)]
                results[split][policy] = report
        finally:
            batch.close()
    output = {
        "schema": 1,
        "benchmark": FROZEN.name,
        "manifest_sha256": MANIFEST_SHA256,
        "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "horizon_revision": "41f822b659789780f58d32c63ddfb6887ea1b8bf",
        "minecraft_version": "26.3",
        "runtime": {
            "python": platform.python_version(),
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        },
        "seed": args.seed,
        "episode_config": CONFIG,
        "replay_identical": True,
        "aggregate_ticks_per_second": [combined_ticks * 1e9 / ns for ns in combined_ns],
        "results": results,
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Recorded {combined_ticks} ticks per pass with identical traces in {args.output}")


if __name__ == "__main__":
    main()
