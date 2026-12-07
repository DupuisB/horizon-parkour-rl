"""Collect learned recoveries after steering disturbances on training courses."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from horizon_parkour import Resources
from horizon_parkour.research.arrival_disturbance import ARRIVAL_CONTROLS
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, digest, geometry, replay_name, trace_data
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, log, positive, publish_ghost


PROFILES = ("yaw-left", "yaw-right", "release-sprint")


def disturbed_rollouts(batch, model, attempts, seed):
    """Continue the actor from spawn and override two actions after one arrival."""
    results = []
    rng = np.random.default_rng(seed)
    batch.set_depth(batch.stage_count)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for start in range(0, attempts, batch.num_envs):
            active = np.arange(batch.num_envs) < min(batch.num_envs, attempts - start)
            obs, info = batch.reset(seed=seed + start, mask=active)
            stages = rng.integers(1, batch.stage_count, batch.num_envs)
            profiles = rng.integers(len(PROFILES), size=batch.num_envs)
            delays = rng.integers(3, size=batch.num_envs)
            applied = [[] for _ in range(batch.num_envs)]
            while active.any():
                actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
                actions[active], _ = model.predict(obs[active], deterministic=False)
                age = info["tick"] - batch.hop_start - delays
                disturbed = active & (batch.passed == stages) & (age >= 0) & (age < 2)
                for slot in np.flatnonzero(disturbed):
                    profile = profiles[slot]
                    axis, value = ARRIVAL_CONTROLS[profile]
                    if actions[slot, axis] != value:
                        applied[slot].append(int(info["tick"][slot]) + 1)
                    actions[slot, axis] = value
                obs, _, ended, expired, info = batch.step(actions, active=active)
                finished = active & (ended | expired)
                for slot in np.flatnonzero(finished):
                    row = {"mode": "sampled-with-disturbance", "world_seed": seed + start + int(slot),
                           "status": str(info["status"][slot]), "ticks": int(info["tick"][slot]),
                           "landings": int(batch.passed[slot]), "intervention_after_landing": int(stages[slot]),
                           "profile": PROFILES[profiles[slot]], "delay": int(delays[slot]),
                           "excluded_imitation_ticks": applied[slot]}
                    frames = batch.frames[slot] if row["status"] == "success" and applied[slot] else None
                    results.append((row, frames))
                active &= ~finished
    return results


def collection_inputs(args):
    audit = json.loads((args.audit / "config.json").read_bytes())
    checkpoint = Path(audit["checkpoint"])
    if digest(checkpoint.read_bytes()) != audit["checkpoint_sha256"]:
        raise ValueError("the audited teacher checkpoint changed")
    model = JointPolicy.load(checkpoint)
    profiles = {}
    for directory in args.course_dir:
        for path in sorted(directory.glob("*.course.json")):
            raw = path.read_bytes()
            profiles.setdefault(geometry(raw), (path, raw))
    rng = np.random.default_rng(args.seed)
    available = list(profiles.values())
    if not available:
        raise ValueError("no course sidecars in collection inputs")
    selected = rng.choice(len(available), min(args.courses, len(available)), replace=False)
    courses = [available[index] for index in selected]
    return audit, checkpoint, model, courses


def run(args):
    configure_runtime()
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(source) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)
        audit, checkpoint, model, courses = collection_inputs(args)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / "config.json", {
            "checkpoint": str(checkpoint), "source_checkpoint_sha256": audit["checkpoint_sha256"],
            "layout": audit["layout"], "seed": args.seed, "samples": args.samples, "max_keep": args.max_keep,
            "perturbations": PROFILES, "deadline": args.deadline.isoformat(), "physics": physics,
            "course_files": [{"path": str(path), "sha256": digest(raw)} for path, raw in courses],
        })
        summary = dict(courses=0, attempts=0, disturbed_attempts=0, recovered=0, saved=0, physics_ticks=0)
        start = perf_counter()
        for index, (_, raw) in enumerate(courses):
            if datetime.now(timezone.utc) >= args.deadline or (args.out / "stop.requested").is_file():
                break
            course = json.loads(raw)
            seed = args.seed + index * args.samples
            with closing(batch_for(raw, 16, resources, audit["layout"], record=True)) as batch:
                results = disturbed_rollouts(batch, model, args.samples, seed)
                changed = [(row, trace) for row, trace in results if row["excluded_imitation_ticks"]]
                recovered = [(row, trace) for row, trace in changed if trace]
                kept = set()
                for row, frames in recovered:
                    case = (row["intervention_after_landing"], row["profile"])
                    if case in kept or len(kept) >= args.max_keep:
                        continue
                    name = replay_name("transition-rec", batch.course_id, f"j{case[0]:02}-{case[1]}")
                    exclusions = row["excluded_imitation_ticks"]
                    publish_ghost(args.out, name, raw, course, row, frames, str(checkpoint), batch,
                                  trained_ticks=0, excluded_imitation_ticks=exclusions)
                    trace_path = args.out / f"{name}.json"
                    trace = json.loads(trace_path.read_bytes())
                    verified, ticks = trace_data(raw, trace, resources, audit["layout"])
                    assert len(verified[1]) + len(exclusions) == ticks == row["ticks"]
                    log(args.out / "manifest.jsonl", {**row, "trace": str(trace_path),
                                                     "sha256": digest(trace_path.read_bytes()),
                                                     "course": batch.course_id, "seed": seed})
                    kept.add(case)
                report = dict(courses=1, attempts=len(results), disturbed_attempts=len(changed),
                              recovered=len(recovered), saved=len(kept), physics_ticks=batch.native_ticks)
                log(args.out / "collection.jsonl", {"course": batch.course_id, "seed": seed, **report})
                for key, count in report.items():
                    summary[key] += count
            if (index + 1) % 16 == 0:
                print(json.dumps(summary), flush=True)
        write_json(args.out / "summary.json", {**summary, "seconds": perf_counter() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="completed shared policy development audit")
    parser.add_argument("--course-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--courses", type=positive, default=160)
    parser.add_argument("--samples", type=positive, default=48)
    parser.add_argument("--max-keep", type=positive, default=4)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.deadline.utcoffset() is None:
        parser.error("--deadline requires a timezone offset")
    run(args)


if __name__ == "__main__":
    main()
