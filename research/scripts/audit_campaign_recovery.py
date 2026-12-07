"""Measure held-out recovery after a short control disturbance at a native arrival."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import json
from pathlib import Path

from campaign_training import LAYOUTS, read_development, resources_for
from collect_transition_recovery import PROFILES, disturbed_rollouts
from evaluate_campaign import derived_seed, file_digest
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, digest
from train_report import write_json
from staged_training import log, positive


def outcome_counts(rows):
    changed = [row for row, _ in rows if row["excluded_imitation_ticks"]]
    return Counter(attempts=len(rows), disturbed=len(changed), disturbed_finishes=sum(row["status"] == "success" for row in changed),
                   no_intervention_finishes=sum(row["status"] == "success" and not row["excluded_imitation_ticks"]
                                                for row, _ in rows))


def run(args):
    manifest = args.dev.read_bytes()
    rows = read_development(args.dev, manifest)
    configure_runtime()
    actor = JointPolicy.load(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    families = defaultdict(Counter)
    profiles = defaultdict(Counter)
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        write_json(args.out / "config.json", {"dev_manifest_sha256": digest(manifest), "layout": args.layout,
                   "checkpoint_sha256": file_digest(args.checkpoint), "checkpoint": str(args.checkpoint.resolve()),
                   "temperature": actor.temperature, "seed": args.seed, "slots": args.slots, "samples": args.samples,
                   "profiles": PROFILES, "physics": physics, "practice_starts": 0, "training_updates": 0})
        for entry, raw in rows:
            seed = derived_seed(args.seed, entry["course_sha256"], "arrival-disturbance")
            with closing(batch_for(raw, args.slots, resources, args.layout, record=True)) as batch:
                episodes = disturbed_rollouts(batch, actor, args.samples, seed)
                if batch.practice_starts or sum(row["ticks"] for row, _ in episodes) != batch.native_ticks:
                    raise ValueError("arrival audit violated continuous rollout accounting")
                counts = outcome_counts(episodes)
                families[entry["family"]].update(counts)
                for profile in PROFILES:
                    profiles[profile].update(outcome_counts([(row, frames) for row, frames in episodes if row["profile"] == profile]))
                for row, _ in episodes:
                    log(args.out / "episodes.jsonl", {"id": entry["id"], "family": entry["family"], **row})
                log(args.out / "courses.jsonl", {"id": entry["id"], "seed": seed, **counts})
    all_courses = Counter()
    for counts in families.values():
        all_courses.update(counts)
    result = {"all": all_courses, "families": dict(families), "profiles": dict(profiles)}
    write_json(args.out / "summary.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=positive, default=470138)
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--slots", type=positive, default=16)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
