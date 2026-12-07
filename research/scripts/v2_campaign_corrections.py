"""Collect native corrective suffixes from learned arrivals on training courses."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
from itertools import zip_longest
import json
from math import dist
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from generate_training_routes import verify_and_build_trace, wrap_deg
from horizon_parkour import Resources
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, trace_data
from train_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_alternatives import read_bound, regenerate, state
from v2_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, ROOT, WORLD_SEED, challenge_sequence, digest,
    entries_for, jump_velocity, publish_file,
)
from v2_campaign_obstacles import FAMILIES, solve, verify_challenge


def controls(frames):
    return [[*frame["action"], int(frame["crouch"]), frame["heading"]] for frame in frames[1:]]


def frame_digest(frames):
    fields = ("tick", "position", "velocity", "yaw", "grounded", "jumped", "landed_on")
    return digest(json_text([[frame[field] for field in fields] for frame in frames], pretty=False).encode("utf-8"))


def displacement(reference, arrival):
    return {
        "position_blocks": dist(reference["position"], arrival["position"]),
        "velocity_blocks_per_tick": dist(reference["velocity"], arrival["velocity"]),
        "yaw_degrees": abs(wrap_deg(reference["yaw"] - arrival["yaw"])),
    }


def diversity(change):
    return max(change["position_blocks"] / 0.16, change["velocity_blocks_per_tick"] / 0.045, change["yaw_degrees"] / 13.0)


def learned_arrivals(raw, model, slots, seed, resources, layout):
    arrivals = []
    with closing(batch_for(raw, slots, resources, layout, record=True)) as batch, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batch.set_depth(batch.stage_count)
        # The teacher and independent witness validators replay every slot with this world seed.
        batch.seeds[:] = [WORLD_SEED] * slots
        obs, _ = batch.reset()
        active = np.ones(slots, dtype=bool)
        while active.any():
            actions = np.tile(batch.neutral_action, (slots, 1))
            actions[active], _ = model.predict(obs[active], deterministic=False)
            obs, _, done, truncated, info = batch.step(actions, active=active)
            active &= ~(done | truncated)
        for slot, frames in enumerate(batch.frames):
            passed = int(batch.passed[slot])
            if passed == 0 or batch.status[slot] == "success":
                continue
            arrival = batch.landed_ticks[slot][passed - 1]
            arrivals.append({
                "stage": passed + 1, "arrival_tick": arrival, "state": state(frames[arrival]),
                "prefix_sha256": frame_digest(frames[:arrival + 1]), "actions": controls(frames),
                "terminal_status": str(info["status"][slot]), "slot": slot, "sampling_seed": seed,
            })
        return arrivals, batch.native_ticks


def verified_correction(course, challenge, attempt, actions, resources):
    _, trace, run, staged, jumps, mirror, _ = verify_and_build_trace(
        course, actions, resources, min_jump_velocity=jump_velocity(challenge),
    )
    stage, arrival = attempt["stage"], attempt["arrival_tick"]
    if (len(actions) != run["ticks"] or jumps[stage - 2]["landing_tick"] != arrival
            or actions[:arrival] != attempt["actions"][:arrival]
            or frame_digest(trace["frames"][:arrival + 1]) != attempt["prefix_sha256"]):
        raise ValueError("teacher replay differs from the sampled policy arrival")
    if len(actions) <= arrival:
        raise ValueError("correction must include at least one teacher action")
    updated = deepcopy(challenge)
    for feature in challenge_sequence(updated):
        jump = feature["jump"]
        if jump < stage:
            feature["evidence"] = {"policy_landing_tick": jumps[jump - 1]["landing_tick"]}
        else:
            feature["evidence"] = verify_challenge(course, feature, trace, jumps, actions, resources)
        if jump == updated["jump"]:
            updated["evidence"] = feature["evidence"]
    trace["checkpoint"] = "policy-prefix-native-teacher-horizon-26.3"
    trace["excluded_imitation_ticks"] = list(range(1, arrival + 1))
    return trace, run, staged, jumps, mirror, updated


def annotated_stages(row):
    return {feature["jump"] for feature in challenge_sequence(row.get("challenge")) if feature["jump"] > 1}


def selected_courses(rows, count, seed, focus=(), annotated_only=False):
    rng = np.random.default_rng(seed)
    families = focus or ("ordinary", *FAMILIES)
    ordinary_count = count // 3
    unusual_count, rest = divmod(count - ordinary_count, len(FAMILIES))
    groups = []
    eligible = [row for row in rows if not annotated_only or annotated_stages(row)]
    for index, family in enumerate(families):
        quota = count if focus else (ordinary_count if family == "ordinary" else unusual_count + int(index <= rest))
        buckets = []
        for low, high in ((4, 6), (7, 9), (10, 13)):
            bucket = [row for row in eligible if row["family"] == family and low <= row["jump_count"] <= high]
            rng.shuffle(bucket)
            buckets.append(bucket)
        grouped = [row for group in zip_longest(*buckets) for row in group if row is not None]
        groups.append(grouped[:quota])
    return [row for group in zip_longest(*groups) for row in group if row is not None][:count]


def corrections(row, raw, base, arrivals, resources, tries):
    course, waypoints = regenerate(row, raw)
    challenge = row.get("challenge")
    obstacles = {feature["jump"] for feature in challenge_sequence(challenge)}
    for attempt in arrivals:
        stage = attempt["stage"]
        base_tick = row["verified_jumps"][stage - 2]["landing_tick"]
        attempt["difference_from_primary"] = displacement(state(base["frames"][base_tick]), attempt["state"])
    def priority(attempt):
        return (attempt["stage"] not in obstacles, -attempt["stage"], -diversity(attempt["difference_from_primary"]))
    distinct = {}
    searched = 0
    for attempt in sorted(arrivals, key=priority):
        stage, arrival = attempt["stage"], attempt["arrival_tick"]
        if (diversity(attempt["difference_from_primary"]) < 1
                or any(diversity(displacement(previous, attempt["state"])) < 1 for previous in distinct.get(stage, []))):
            continue
        distinct.setdefault(stage, []).append(attempt["state"])
        searched += 1
        if searched > tries:
            break
        actions = solve(course, waypoints, challenge, resources, prefix=attempt["actions"][:arrival], start_stage=stage)
        if actions is None:
            continue
        try:
            verified = verified_correction(course, challenge, attempt, actions, resources)
        except (ValueError, AssertionError):
            continue
        yield attempt, actions, verified


def save(folder, entries, row, actor_hash, attempt, actions, verified):
    trace, run, staged, jumps, mirror, challenge = verified
    arrival = attempt["arrival_tick"]
    ordinal = 1 + sum(entry["id"] == row["id"] for entry in entries)
    path = folder / f"{row['id']}-corrective-{ordinal:02}.json"
    raw = json_text(trace, pretty=False).encode("utf-8")
    publish_file(path, raw)
    entry = {**row, "replay_file": path.relative_to(ROOT).as_posix(), "replay_sha256": digest(raw),
             "base_replay_sha256": row["replay_sha256"], "source_actor_sha256": actor_hash,
             "teacher_first_tick": arrival + 1, "teacher_ticks": len(actions) - arrival,
             "policy_attempt": attempt, "native_ticks": run["ticks"], "staged_native_ticks": staged["ticks"],
             "mirrored_ok": mirror, "verified_jumps": jumps, "actions": actions}
    if challenge is not None:
        entry["challenge"] = challenge
    entries.append(entry)
    lines = "".join(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n" for record in entries)
    write_text(folder / "manifest.jsonl", lines)
    print(f"{row['id']} failed jump {attempt['stage']}, {arrival} policy ticks, {entry['teacher_ticks']} teacher ticks", flush=True)


def collect(args, rows, folder, resources):
    actor_path = args.actor.resolve(strict=True)
    if actor_path.suffix == ".json":
        actor_path = (actor_path.parent / json.loads(actor_path.read_bytes())["checkpoint"]).resolve(strict=True)
    actor_hash = digest(actor_path.read_bytes())
    model = JointPolicy.load(actor_path)
    if digest(actor_path.read_bytes()) != actor_hash or (model.actions[:, -1] != 0).any():
        raise ValueError("expected unchanged checkpoint bytes and one-tick Action v7 controls")
    exclusions = set()
    worklists = {}
    for input_path in args.exclude_worklist:
        path = input_path.resolve(strict=True)
        raw = path.read_bytes()
        exclusions.update(json.loads(raw)["course_ids"])
        worklists[str(path)] = digest(raw)
    focus = tuple(dict.fromkeys(args.focus_family))
    chosen = selected_courses([row for row in rows if row["id"] not in exclusions], args.courses, args.seed,
                              focus=focus, annotated_only=args.annotated_only)
    if not chosen:
        raise ValueError("no training courses meet the correction worklist criteria")
    config = {"actor": str(actor_path), "actor_sha256": actor_hash, "layout": args.layout,
              "rollouts": args.rollouts, "tries": args.tries, "per_course": args.per_course,
              "seed": args.seed, "course_ids": [row["id"] for row in chosen]}
    if worklists or focus or args.annotated_only:
        config["worklist_rules"] = {"excluded_worklists": worklists, "focus_families": list(focus),
                                    "annotated_only": args.annotated_only}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "collection.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        publish_file(folder / "config.json", json_text(config).encode("utf-8"))
        entries = list(read_rows(folder / "manifest.jsonl"))
        reports = list(read_rows(folder / "collection.jsonl"))
        completed = {report["id"] for report in reports}
        start = perf_counter()
        for index, row in enumerate(chosen):
            if row["id"] in completed:
                continue
            if perf_counter() - start >= args.seconds or (folder / "stop.requested").is_file():
                break
            raw = read_bound(row["course_file"], row["course_sha256"])
            base = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
            seed = args.seed + index
            arrivals, ticks = learned_arrivals(raw, model, args.rollouts, seed, resources, args.layout)
            hard_stages = annotated_stages(row)
            annotated = [attempt for attempt in arrivals if attempt["stage"] in hard_stages]
            candidates = annotated if args.annotated_only else arrivals
            kept = {entry["policy_attempt"]["prefix_sha256"] for entry in entries if entry["id"] == row["id"]}
            for attempt, actions, verified in corrections(row, raw, base, candidates, resources, args.tries):
                if attempt["prefix_sha256"] not in kept and len(kept) < args.per_course:
                    save(folder, entries, row, actor_hash, attempt, actions, verified)
                    kept.add(attempt["prefix_sha256"])
                if len(kept) >= args.per_course:
                    break
            reports.append({"id": row["id"], "family": row["family"], "policy_ticks": ticks,
                            "failed_after_landing": len(arrivals), "annotated_failures": len(annotated), "saved": len(kept)})
            write_text(folder / "collection.jsonl", "".join(json_text(report, pretty=False) for report in reports))
        summary = {"courses_processed": len(reports), "courses_selected": len(chosen), "witnesses": len(entries),
                   "courses_with_witnesses": len({entry["id"] for entry in entries}),
                   "teacher_label_ticks": sum(entry["teacher_ticks"] for entry in entries),
                   "family_witnesses": dict(Counter(entry["family"] for entry in entries)),
                   "seconds_this_run": perf_counter() - start}
        write_json(folder / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def verify(rows, folder, resources):
    by_id = {row["id"]: row for row in rows}
    config = json.loads((folder / "config.json").read_bytes())
    checkpoint = Path(config["actor"])
    if digest(checkpoint.read_bytes()) != config["actor_sha256"]:
        raise ValueError("the learned source actor changed since collection")
    actor = JointPolicy.load(checkpoint)
    sampled_courses = {course_id: config["seed"] + i for i, course_id in enumerate(config["course_ids"])}
    rules = config.get("worklist_rules", {})
    for name, expected in rules.get("excluded_worklists", {}).items():
        source = Path(name).read_bytes()
        if digest(source) != expected or set(sampled_courses).intersection(json.loads(source)["course_ids"]):
            raise ValueError(f"excluded correction worklist changed or overlaps: {name}")
    focus = rules.get("focus_families", [])
    if focus and any(by_id[course_id]["family"] not in focus for course_id in sampled_courses):
        raise ValueError("the correction worklist contains a family outside its recorded focus")
    annotated_only = rules.get("annotated_only", False)
    if annotated_only and any(not annotated_stages(by_id[course_id]) for course_id in sampled_courses):
        raise ValueError("the correction worklist includes a course without an eligible annotated stage")
    entries = entries_for(folder)
    seen = {}
    policy_results = {}
    if not entries or len({row["replay_sha256"] for row in entries}) != len(entries):
        raise ValueError("expected distinct correction witnesses")
    for row in entries:
        primary = by_id[row["id"]]
        if (row["source_actor_sha256"] != config["actor_sha256"] or row["base_replay_sha256"] != primary["replay_sha256"]
                or any(row[key] != primary[key] for key in ("course_sha256", "course_file", "split", "family",
                                                           "source_template", "canonical_geometry_sha256"))):
            raise ValueError(f"correction course or actor identity differs: {row['id']}")
        raw = read_bound(row["course_file"], row["course_sha256"])
        trace = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        base = json.loads(read_bound(primary["replay_file"], primary["replay_sha256"]))
        attempt = row["policy_attempt"]
        if annotated_only and attempt["stage"] not in annotated_stages(primary):
            raise ValueError(f"correction did not start from a failure on an annotated stage: {row['id']}")
        if row["id"] not in policy_results:
            sample, _ = learned_arrivals(raw, actor, config["rollouts"], sampled_courses[row["id"]], resources, config["layout"])
            policy_results[row["id"]] = {result["slot"]: result for result in sample}
        original = policy_results[row["id"]].get(attempt["slot"])
        if original is None or {key: attempt[key] for key in original} != original:
            raise ValueError(f"the learned failure or arrival did not reproduce: {row['id']}")
        rebuilt = verified_correction(json.loads(raw), primary.get("challenge"), attempt, row["actions"], resources)
        labels, ticks = trace_data(raw, trace, resources, config["layout"])
        if (rebuilt[0] != trace or rebuilt[3] != row["verified_jumps"] or rebuilt[5] != row.get("challenge")
                or ticks != len(row["actions"]) or labels[1].tolist() != [[*action, 0] for action in row["actions"][attempt["arrival_tick"]:]]
                or len(labels[1]) != row["teacher_ticks"] or row["teacher_first_tick"] != attempt["arrival_tick"] + 1):
            raise ValueError(f"correction or supervision mask differs: {row['id']}")
        base_tick = primary["verified_jumps"][attempt["stage"] - 2]["landing_tick"]
        delta = displacement(state(base["frames"][base_tick]), attempt["state"])
        peers = seen.setdefault((row["id"], attempt["stage"]), [])
        if (delta != attempt["difference_from_primary"] or diversity(delta) < 1
                or any(diversity(displacement(previous, attempt["state"])) < 1 for previous in peers)):
            raise ValueError(f"correction arrival diversity differs: {row['id']}")
        peers.append(attempt["state"])
    print(f"Verified {len(entries)} teacher corrections across {len({row['id'] for row in entries})} training courses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify"))
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--layout", default="clearance_3d")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--name", default="train-corrections-pilot")
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--courses", type=int, default=63)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--tries", type=int, default=5)
    parser.add_argument("--per-course", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=420)
    parser.add_argument("--seed", type=int, default=14071)
    parser.add_argument("--focus-family", action="append", choices=FAMILIES, default=[])
    parser.add_argument("--annotated-only", action="store_true")
    parser.add_argument("--exclude-worklist", type=Path, action="append", default=[])
    args = parser.parse_args()
    out = args.out.resolve()
    if (not out.is_relative_to(ROOT) or Path(args.name).name != args.name or not args.name.startswith("train-corrections")
            or min(args.courses, args.rollouts, args.tries, args.per_course, args.seconds, args.seed) <= 0):
        parser.error("provide a training correction output name, workspace directory and positive budgets")
    rows = entries_for(out / "train")
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("corrective witnesses require a campaign training manifest")
    folder = out / args.name
    resources = Resources(str(args.resources.resolve()))
    configure_runtime()
    if args.command == "collect":
        if args.actor is None:
            parser.error("collection requires a learned --actor")
        collect(args, rows, folder, resources)
    else:
        verify(rows, folder, resources)


if __name__ == "__main__":
    main()
