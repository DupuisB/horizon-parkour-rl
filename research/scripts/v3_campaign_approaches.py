"""Repair learned approach failures with verified Action v7 teacher suffixes."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
from itertools import repeat, zip_longest
import json
from math import hypot
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from campaign_diagnostics import failure_diagnostics
from generate_training_routes import verify_and_build_trace
from horizon_parkour import Resources
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, trace_data
from train_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_alternatives import read_bound, regenerate, state
from v2_campaign_corrections import controls, displacement, diversity, frame_digest
from v2_campaign_courses import (
    DEFAULT_RESOURCES, ROOT, WORLD_SEED, challenge_sequence, digest, jump_velocity, publish_file,
)
from v2_campaign_obstacles import FAMILIES, solve, verify_challenge


OUTPUT_ROOT = ROOT / "artifacts/v3-campaign"
TRAIN_ROOTS = (ROOT / "artifacts/v2-campaign/train", OUTPUT_ROOT / "train", OUTPUT_ROOT / "augment/train")
MAX_APPROACH_TICKS = 32
BRANCH_BACKTRACK = (0, 3, 7, 11)


def train_rows(path, *, roots=TRAIN_ROOTS):
    rows = list(read_rows(path))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("expected a nonempty primary training catalog with distinct course IDs")
    for row in rows:
        for label in ("course_file", "replay_file"):
            source = (ROOT / row[label]).resolve()
            if row["split"] not in ("train", "training") or not any(
                source.is_relative_to(root) for root in roots
            ):
                raise ValueError(f"expected a training-only {label}: {source}")
    return rows


def selection(rows, families, limit, seed):
    rng = Random(seed)
    groups = []
    for family in families:
        by_opening = [], []
        for row in rows:
            if row["family"] != family:
                continue
            opening = any(feature["jump"] == 1 for feature in challenge_sequence(row.get("challenge")))
            by_opening[not opening].append(row)
        for group in by_opening:
            rng.shuffle(group)
        groups.append([row for pair in zip_longest(*by_opening) for row in pair if row is not None])
    return [row for group in zip_longest(*groups) for row in group if row is not None][:limit]


def approach_handoffs(frames, start, backtrack=BRANCH_BACKTRACK):
    """Choose real grounded decisions before the first jump or walk-off."""
    grounded = []
    for frame in frames[start:start + MAX_APPROACH_TICKS + 1]:
        if frame["jumped"] and frame["tick"] > start:
            break
        if frame["grounded"] and frame["status"] == "running" and frame["tick"]:
            grounded.append(frame["tick"])
        elif grounded:
            break
    return [grounded[-1 - offset] for offset in backtrack if offset < len(grounded)]


def replay_failures(raw, model, resources, layout, slots, seed):
    course = json.loads(raw)
    with closing(batch_for(raw, slots, resources, layout, record=True)) as batch, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batch.set_depth(batch.stage_count)
        batch.seeds[:] = [WORLD_SEED] * slots
        obs, _ = batch.reset()
        active = np.ones(slots, dtype=bool)
        while active.any():
            actions = np.tile(batch.neutral_action, (slots, 1))
            actions[active], _ = model.predict(obs[active], deterministic=False)
            obs, _, done, truncated, _ = batch.step(actions, active=active)
            active &= ~(done | truncated)
        failures = []
        for slot, frames in enumerate(batch.frames):
            if batch.status[slot] == "success":
                continue
            passed = int(batch.passed[slot])
            details = failure_diagnostics(course, frames, passed)
            start = details["stage_start_tick"]
            stop = details["takeoff_tick"] or len(frames)
            missed_jumps = [frame["tick"] for frame in frames[start + 1:stop] if frame["action"][2]]
            failures.append({"slot": slot, "frames": frames, "diagnostic": details,
                             "jump_requests_before_takeoff": missed_jumps,
                             "handoffs": approach_handoffs(frames, start)})
        return failures, batch.native_ticks


def packet_support(actions, vocabulary):
    absent = [tuple(action) for action in actions if tuple(action) not in vocabulary]
    return len(absent), [list(packet) for packet in sorted(set(absent))]


def witness_support(row, vocabulary):
    actions = row["actions"]
    for feature in challenge_sequence(row.get("challenge")):
        stage = feature["jump"]
        jump = row["verified_jumps"][stage - 1]
        takeoff = jump["takeoff_tick"]
        last_landing = row["verified_jumps"][stage - 2]["landing_tick"] if stage > 1 else 0
        start = max(last_landing, takeoff - 8)
        window = actions[start:jump["landing_tick"]]
        count, packets = packet_support(window, vocabulary)
        yield {"stage": stage, "family": feature["family"], "teacher_ticks": len(window),
               "missing_ticks": count, "missing_packets": packets,
               "launch_packet_missing": tuple(actions[takeoff - 1]) not in vocabulary}


def teacher_waypoints(row, raw):
    if "solver_waypoints" not in row:
        return regenerate(row, raw)
    course = json.loads(raw)
    pads = [list(map(tuple, pad)) for pad in row["solver_waypoints"]]
    stages = len(course["route"]["targets"]) + 1
    if len(pads) not in (stages, stages + 1) or any(not pad for pad in pads):
        raise ValueError(f"invalid stage waypoints: {row['id']}")
    return course, pads[:stages]


def waypoints_at_handoff(waypoints, stage, position):
    """Start the teacher at the closest cell on the pad it is already traversing."""
    x, _, z = position
    active = waypoints[stage - 1]
    closest = min(range(len(active)), key=lambda i: hypot(x - active[i][0] - .5, z - active[i][2] - .5))
    return [*waypoints[:stage - 1], active[closest:], *waypoints[stage:]]


def verify_suffix(course, challenge, failed, handoff, actions, resources):
    frames = failed["frames"]
    stage = failed["diagnostic"]["jump"]
    prefix = controls(frames[:handoff + 1])
    _, trace, run, staged, jumps, mirror, _ = verify_and_build_trace(
        course, actions, resources, min_jump_velocity=jump_velocity(challenge),
    )
    if (handoff not in failed["handoffs"] or len(actions) <= handoff or len(actions) != run["ticks"]
            or actions[:handoff] != prefix or frame_digest(trace["frames"][:handoff + 1]) != frame_digest(frames[:handoff + 1])
            or jumps[stage - 1]["takeoff_tick"] <= handoff):
        raise ValueError("teacher suffix did not preserve the failed rollout's grounded prefix")
    updated = deepcopy(challenge)
    for feature in challenge_sequence(updated):
        jump = feature["jump"]
        if jump < stage:
            feature["evidence"] = {"policy_landing_tick": jumps[jump - 1]["landing_tick"]}
        else:
            feature["evidence"] = verify_challenge(course, feature, trace, jumps, actions, resources)
        if jump == updated["jump"]:
            updated["evidence"] = feature["evidence"]
    trace["checkpoint"] = "policy-approach-native-teacher-horizon-26.3"
    trace["excluded_imitation_ticks"] = list(range(1, handoff + 1))
    return trace, run, staged, jumps, mirror, updated


def source_slot_checkpoints(failures, stage_numbers):
    """Interleave the latest grounded handoff from each failure before earlier alternatives."""
    eligible = [failed for failed in failures if failed["diagnostic"]["jump"] in stage_numbers]
    taken = {}
    candidate_groups = [zip(repeat(failed), failed["handoffs"]) for failed in eligible]
    for group in zip_longest(*candidate_groups):
        for candidate in group:
            if candidate is None:
                continue
            failed, handoff = candidate
            peers = taken.setdefault(failed["diagnostic"]["jump"], [])
            arrival = state(failed["frames"][handoff])
            if any(diversity(displacement(previous, arrival)) < 1 for previous in peers):
                continue
            peers.append(arrival)
            yield failed, handoff


def repairs(row, raw, failures, resources, branches):
    annotated = {feature["jump"] for feature in challenge_sequence(row.get("challenge"))}
    checkpoints = source_slot_checkpoints(failures, annotated)
    course, waypoints = teacher_waypoints(row, raw)
    searched = 0
    for failed, handoff in checkpoints:
        if searched >= branches:
            break
        searched += 1
        stage = failed["diagnostic"]["jump"]
        pad = waypoints_at_handoff(waypoints, stage, failed["frames"][handoff]["position"])
        prefix = controls(failed["frames"][:handoff + 1])
        actions = solve(course, pad, row.get("challenge"), resources, prefix=prefix, start_stage=stage)
        if actions is None:
            yield failed, handoff, None, None
            continue
        try:
            verified = verify_suffix(course, row.get("challenge"), failed, handoff, actions, resources)
        except (ValueError, AssertionError):
            yield failed, handoff, None, None
            continue
        yield failed, handoff, actions, verified


def correction_record(folder, row, model_hash, vocabulary, failed, handoff, actions, verified, ordinal):
    trace, run, staged, jumps, mirror, challenge = verified
    trace_raw = json_text(trace, pretty=False).encode("utf-8")
    path = folder / f"{row['id']}-approach-{ordinal:02}.json"
    missing, packets = packet_support(actions[handoff:], vocabulary)
    return {**row, "replay_file": path.relative_to(ROOT).as_posix(),
            "replay_sha256": digest(trace_raw), "base_replay_sha256": row["replay_sha256"],
            "source_actor_sha256": model_hash, "teacher_first_tick": handoff + 1,
            "teacher_ticks": len(actions) - handoff, "teacher_missing_ticks": missing,
            "teacher_missing_packets": packets, "native_ticks": run["ticks"],
            "staged_native_ticks": staged["ticks"], "mirrored_ok": mirror,
            "verified_jumps": jumps, "actions": actions, "challenge": challenge,
            "failed_slot": failed["slot"], "failure": failed["diagnostic"],
            "policy_prefix_sha256": frame_digest(failed["frames"][:handoff + 1])}, path, trace_raw


def write_rows(path, rows):
    write_text(path, "".join(json_text(row, pretty=False) for row in rows))


def collect(args, config, worklist, model, vocabulary, resources):
    entries = list(read_rows(args.out / "manifest.jsonl"))
    reports = list(read_rows(args.out / "courses.jsonl"))
    completed = {row["id"] for row in reports}
    start = perf_counter()
    for index, row in enumerate(worklist):
        if row["id"] in completed:
            continue
        if perf_counter() - start >= args.seconds or (args.out / "stop.requested").exists():
            break
        raw = read_bound(row["course_file"], row["course_sha256"])
        failures, ticks = replay_failures(raw, model, resources, args.layout, args.slots, args.seed + index)
        saved = [entry for entry in entries if entry["id"] == row["id"]]
        found = {entry["policy_prefix_sha256"] for entry in saved}
        searched = 0
        branches = repairs(row, raw, failures, resources, args.branches) if len(saved) < args.per_course else ()
        for failed, handoff, actions, verified in branches:
            searched += 1
            if actions is None or frame_digest(failed["frames"][:handoff + 1]) in found:
                continue
            entry, path, data = correction_record(args.out, row, config["actor_sha256"], vocabulary,
                                                  failed, handoff, actions, verified, len(saved) + 1)
            publish_file(path, data)
            saved.append(entry)
            entries.append(entry)
            found.add(entry["policy_prefix_sha256"])
            write_rows(args.out / "manifest.jsonl", entries)
            if len(saved) >= args.per_course:
                break
        reports.append({"id": row["id"], "family": row["family"], "native_ticks": ticks,
                        "sampled_finishes": args.slots - len(failures), "branches_searched": searched,
                        "saved": len(saved), "teacher_primary_support": list(witness_support(row, vocabulary)),
                        "failures": [{**failed["diagnostic"], "slot": failed["slot"],
                                      "jump_requests_before_takeoff": failed["jump_requests_before_takeoff"],
                                      "latest_grounded_handoff": (failed["handoffs"] or [None])[0]}
                                     for failed in failures]})
        write_rows(args.out / "courses.jsonl", reports)
        print(f"{row['id']} {args.slots - len(failures)}/{args.slots} actor finishes, "
              f"{searched} teacher branches, {len(saved)} verified suffixes", flush=True)
    summary = {"courses_processed": len(reports), "courses_selected": len(worklist),
               "witnesses": len(entries), "teacher_label_ticks": sum(row["teacher_ticks"] for row in entries),
               "teacher_missing_ticks": sum(row["teacher_missing_ticks"] for row in entries),
               "opening_witnesses": sum(row["failure"]["jump"] == 1 for row in entries),
               "family_witnesses": dict(Counter(row["family"] for row in entries)),
               "seconds_this_run": perf_counter() - start}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def verify(out, config, worklist, model, vocabulary, resources):
    by_id = {row["id"]: (index, row) for index, row in enumerate(worklist)}
    entries = list(read_rows(out / "manifest.jsonl"))
    if not entries or len({entry["replay_sha256"] for entry in entries}) != len(entries):
        raise ValueError("expected distinct, nonempty verified approach corrections")
    attempts = {}
    for entry in entries:
        index, row = by_id[entry["id"]]
        raw = read_bound(row["course_file"], row["course_sha256"])
        if (entry["source_actor_sha256"] != config["actor_sha256"]
                or entry["base_replay_sha256"] != row["replay_sha256"]
                or any(entry[key] != row[key] for key in ("course_sha256", "course_file", "split",
                                                          "family", "source_template", "canonical_geometry_sha256"))):
            raise ValueError(f"course or actor identity changed: {row['id']}")
        if index not in attempts:
            sampled, _ = replay_failures(raw, model, resources, config["layout"], config["slots"], config["seed"] + index)
            attempts[index] = {failed["slot"]: failed for failed in sampled}
        failed = attempts[index][entry["failed_slot"]]
        handoff = entry["teacher_first_tick"] - 1
        actions = entry["actions"]
        expected_replay = read_bound(entry["replay_file"], entry["replay_sha256"])
        verified = verify_suffix(json.loads(raw), row.get("challenge"), failed, handoff, actions, resources)
        trace, _, _, jumps, _, challenge = verified
        labels, ticks = trace_data(raw, trace, resources, config["layout"])
        missing, packets = packet_support(actions[handoff:], vocabulary)
        if (json_text(trace, pretty=False).encode("utf-8") != expected_replay
                or jumps != entry["verified_jumps"] or challenge != entry["challenge"]
                or json_text(failed["diagnostic"], pretty=False) != json_text(entry["failure"], pretty=False)
                or ticks != len(actions) or len(labels[1]) != entry["teacher_ticks"] or missing != entry["teacher_missing_ticks"]
                or packets != entry["teacher_missing_packets"]
                or labels[1].tolist() != [[*packet, 0] for packet in actions[handoff:]]
                or frame_digest(failed["frames"][:handoff + 1]) != entry["policy_prefix_sha256"]):
            raise ValueError(f"teacher correction changed: {entry['replay_file']}")
    print(f"Independently verified {len(entries)} teacher suffixes across {len(attempts)} courses", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify"))
    parser.add_argument("--train", type=Path)
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--layout", default="clearance_3d_route")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--focus-family", action="append", choices=FAMILIES)
    parser.add_argument("--courses", type=int, default=30)
    parser.add_argument("--slots", type=int, default=12)
    parser.add_argument("--branches", type=int, default=6)
    parser.add_argument("--per-course", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--seed", type=int, default=38272951)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(OUTPUT_ROOT / "diagnostics"):
        parser.error("provide an --out under artifacts/v3-campaign/diagnostics")
    if min(args.courses, args.slots, args.branches, args.per_course, args.seconds, args.seed) <= 0:
        parser.error("collection budgets must be positive")
    if args.command == "collect" and (args.train is None or args.actor is None):
        parser.error("collect requires --train and --actor")
    configure_runtime()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "collection.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        config_path = args.out / "config.json"
        if args.command == "verify":
            config = json.loads(config_path.read_bytes())
            args.actor = Path(config["actor"])
            args.train = Path(config["manifest"])
            args.resources = Path(config["resources"])
        rows = train_rows(args.train)
        actor_hash = digest(args.actor.read_bytes())
        manifest_hash = digest(args.train.read_bytes())
        if args.command == "collect":
            worklist = selection(rows, tuple(dict.fromkeys(args.focus_family or FAMILIES)), args.courses, args.seed)
            if not worklist:
                parser.error("no courses match the specified families")
            config = {"actor": str(args.actor.resolve()), "manifest": str(args.train.resolve()),
                      "resources": str(args.resources.resolve()), "actor_sha256": actor_hash,
                      "manifest_sha256": manifest_hash, "layout": args.layout, "slots": args.slots,
                      "seed": args.seed, "branches": args.branches, "per_course": args.per_course,
                      "course_ids": [row["id"] for row in worklist]}
            publish_file(config_path, json_text(config).encode("utf-8"))
        else:
            if (actor_hash, manifest_hash) != (config["actor_sha256"], config["manifest_sha256"]):
                raise ValueError("the input manifest or actor changed after collection")
            by_id = {row["id"]: row for row in rows}
            worklist = [by_id[course_id] for course_id in config["course_ids"]]
        resources = Resources(str(args.resources.resolve()))
        model = JointPolicy.load(args.actor)
        if (model.actions[:, -1] != 0).any():
            raise ValueError("teacher collection requires one-tick Action v7 packets")
        vocabulary = {tuple(action[:-1]) for action in model.actions.tolist()}
        if args.command == "collect":
            collect(args, config, worklist, model, vocabulary, resources)
        else:
            verify(args.out, config, worklist, model, vocabulary, resources)


if __name__ == "__main__":
    main()
