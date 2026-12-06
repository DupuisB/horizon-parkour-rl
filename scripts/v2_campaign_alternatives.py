"""Generate diverse continuous witnesses for published campaign training obstacles."""

import argparse
from collections import Counter
from contextlib import closing
import json
from math import dist
from pathlib import Path

import numpy as np

from generate_training_routes import verify_and_build_trace, wrap_deg
from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.full_map import replay_frame
from overnight_report import json_text, read_rows, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_courses import (
    DEFAULT_OUT, DEFAULT_RESOURCES, ROOT, challenge_sequence, digest, entries_for,
    jump_velocity, publish_file, sample_ordinary,
)
from v2_campaign_obstacles import FAMILIES, construct, from_course, search_stage, solve, verify_challenge


TARGET_FAMILIES = ("wall_wrap", "neo_left", "neo_right", "beam_takeoff")


def read_bound(path, expected):
    raw = (ROOT / path).read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"witness source digest changed: {path}")
    return raw


def state(frame):
    return {"position": frame["position"], "velocity": frame["velocity"], "yaw": frame["yaw"]}


def states(trace, jump):
    frames = trace["frames"]
    return {"takeoff": state(frames[jump["takeoff_tick"] - 1]), "landing": state(frames[jump["landing_tick"]])}


def differences(left, right):
    result = {}
    for phase in ("takeoff", "landing"):
        source, candidate = left[phase], right[phase]
        result[f"{phase}_feet_blocks"] = dist(source["position"], candidate["position"])
        result[f"{phase}_velocity_blocks_per_tick"] = dist(source["velocity"], candidate["velocity"])
        result[f"{phase}_yaw_degrees"] = abs(wrap_deg(source["yaw"] - candidate["yaw"]))
    return result


def distinct(left, right):
    return any(value >= (0.16 if key.endswith("feet_blocks") else 0.045 if "velocity" in key else 13.0)
               for key, value in differences(left, right).items())


def probe(raw, cutoff, prefix, segment, resources):
    """Read the transition states while leaving the source trace untouched."""
    with closing(ParkourBatch(
        [raw], resources=resources, max_ticks=600, fall_below_y=cutoff,
        track_position=True, track_movement=True,
    )) as batch:
        obs, info = batch.reset(seed=42)
        for action in prefix:
            obs, _, term, trunc, info = batch.step([action])
            if term[0] or trunc[0]:
                return None
        before = None
        for action in segment:
            previous = replay_frame(0, obs, info)
            obs, _, term, trunc, info = batch.step([action])
            if info["jumped"][0]:
                before = state(previous)
    if before is None or info["landed_on"][0] is None:
        return None
    return {"takeoff": before, "landing": state(replay_frame(0, obs, info))}


def regenerate(row, raw):
    family = row["family"]
    index = row["sample_index"]
    seed = (row["seed_namespace"], index, row["candidate_index"])
    if family != "ordinary":
        seed = (*seed, FAMILIES.index(family) + 1)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    sampled = sample_ordinary("train", index, rng) if family == "ordinary" else construct("train", family, index, rng)
    course, waypoints, source, _, _ = sampled
    if json.loads(raw) != course or row["source_template"] != source:
        raise ValueError(f"source geometry cannot be regenerated: {row['id']}")
    return course, waypoints


def verified_alternative(course, challenge, actions, resources):
    try:
        _, trace, run, staged, jumps, mirror, _ = verify_and_build_trace(
            course, actions, resources, min_jump_velocity=jump_velocity(challenge),
        )
        if run["ticks"] != len(actions):
            return None
        updated = json.loads(json.dumps(challenge))
        for feature in challenge_sequence(updated):
            feature["evidence"] = verify_challenge(course, feature, trace, jumps, actions, resources)
            if feature["jump"] == updated["jump"]:
                updated["evidence"] = feature["evidence"]
    except (AssertionError, ValueError):
        return None
    return trace, run, staged, jumps, mirror, updated


def alternate(row, raw, base_trace, known, resources):
    course, waypoints = regenerate(row, raw)
    raw, blocks, cutoff = from_course(course)
    challenge = row["challenge"]
    stage = challenge["jump"]
    start = row["verified_jumps"][stage - 2]["landing_tick"] if stage > 1 else 0
    end = row["verified_jumps"][stage - 1]["landing_tick"]
    prefix = row["actions"][:start]
    suffix = row["actions"][end:]
    target = tuple(challenge["landing"])
    center = (target[0] + 0.5, target[1], target[2] + 0.5)
    segments = search_stage(raw, blocks, cutoff, prefix, waypoints[stage - 1], target, False,
                            center, challenge, resources, limit=130)
    unique = {tuple(map(tuple, segment)): segment for segment in segments}
    rng = np.random.default_rng(int(row["course_sha256"][:12], 16))
    ranked = list(unique.values())
    rng.shuffle(ranked)
    base = states(base_trace, row["verified_jumps"][stage - 1])
    for segment in ranked[:35]:
        landing = probe(raw, cutoff, prefix, segment, resources)
        if landing is None or any(not distinct(landing, state) for state in [base, *known]):
            continue
        start_of_suffix = prefix + segment
        actions = start_of_suffix + suffix
        verified = verified_alternative(course, challenge, actions, resources)
        if verified is None:
            actions = solve(course, waypoints, challenge, resources, prefix=start_of_suffix, start_stage=stage + 1)
            if actions is None:
                continue
            verified = verified_alternative(course, challenge, actions, resources)
        if verified is None:
            continue
        trace, _, _, jumps, _, _ = verified
        landing = states(trace, jumps[stage - 1])
        if all(distinct(landing, known_state) for known_state in [base, *known]):
            yield verified, actions, landing, differences(base, landing)
            known.append(landing)


def write_alternative(folder, entries, row, witness_index, verified, actions, landing, displacement):
    trace, run, staged, jumps, mirror, challenge = verified
    path = folder / f"{row['id']}-witness-{witness_index:02d}.json"
    raw = json_text(trace, pretty=False).encode("utf-8")
    publish_file(path, raw)
    entry = {**row, "replay_file": path.relative_to(ROOT).as_posix(), "replay_sha256": digest(raw),
             "base_replay_sha256": row["replay_sha256"], "witness_index": witness_index,
             "native_ticks": run["ticks"], "staged_native_ticks": staged["ticks"], "mirrored_ok": mirror,
             "verified_jumps": jumps, "actions": actions, "challenge": challenge,
             "obstacle_states": landing, "difference_from_base": displacement}
    entries.append(entry)
    lines = "".join(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n" for record in entries)
    write_text(folder / "manifest.jsonl", lines)
    print(f"{row['id']} alternate {witness_index} {run['ticks']} ticks", flush=True)


def generate(base_rows, folder, resources, per_family, per_course):
    entries = list(read_rows(folder / "manifest.jsonl"))
    for family in TARGET_FAMILIES:
        completed = 0
        for row in sorted((row for row in base_rows if row["family"] == family), key=lambda row: (row["jump_count"], row["id"])):
            known = [entry["obstacle_states"] for entry in entries if entry["id"] == row["id"]]
            if len(known) < per_course:
                raw = read_bound(row["course_file"], row["course_sha256"])
                trace = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
                prior = len(known)
                for index, item in enumerate(alternate(row, raw, trace, known, resources), prior + 1):
                    write_alternative(folder, entries, row, index, *item)
                    if index == per_course:
                        break
            if sum(entry["id"] == row["id"] for entry in entries) >= per_course:
                completed += 1
            if completed >= per_family:
                break
        if completed < per_family:
            raise RuntimeError(f"only {completed} {family} courses have {per_course} alternate witnesses")


def verify(base_rows, folder, resources):
    base_by_id = {row["id"]: row for row in base_rows}
    signatures = {}
    family_counts = Counter()
    entries = list(read_rows(folder / "manifest.jsonl"))
    if not entries or len({row["replay_sha256"] for row in entries}) != len(entries):
        raise ValueError("expected distinct published alternate witnesses")
    for row in entries:
        base = base_by_id[row["id"]]
        if (row["base_replay_sha256"] != base["replay_sha256"] or
                any(row[key] != base[key] for key in ("course_sha256", "canonical_geometry_sha256", "source_template", "split"))):
            raise ValueError(f"alternate changed source identity: {row['id']}")
        course = json.loads(read_bound(row["course_file"], row["course_sha256"]))
        trace = json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
        base_trace = json.loads(read_bound(base["replay_file"], base["replay_sha256"]))
        if trace == base_trace:
            raise ValueError(f"alternate reused the base trace: {row['id']}")
        rebuilt = verified_alternative(course, row["challenge"], row["actions"], resources)
        if rebuilt is None or rebuilt[0] != trace or rebuilt[3] != row["verified_jumps"] or rebuilt[5] != row["challenge"]:
            raise ValueError(f"native alternative did not reproduce: {row['replay_file']}")
        stage = row["challenge"]["jump"] - 1
        reference = states(base_trace, base["verified_jumps"][stage])
        candidate = states(trace, row["verified_jumps"][stage])
        known = signatures.setdefault(row["id"], [reference])
        if (candidate != row["obstacle_states"] or differences(reference, candidate) != row["difference_from_base"]
                or any(not distinct(candidate, earlier) for earlier in known)):
            raise ValueError(f"alternative diversity did not reproduce: {row['replay_file']}")
        known.append(candidate)
        family_counts[row["family"]] += 1
    print(f"Verified {len(entries)} alternate witnesses across {len(signatures)} training courses {dict(family_counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--per-family", type=int, default=6)
    parser.add_argument("--per-course", type=int, default=2)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT) or min(args.per_family, args.per_course) < 1:
        parser.error("provide a workspace output directory and positive coverage quotas")
    base_rows = entries_for(out / "train")
    if not base_rows or any(row["split"] != "train" for row in base_rows):
        raise ValueError("alternate witnesses require a campaign training manifest")
    resources = Resources(str(args.resources.resolve()))
    destination = out / "train-alternatives"
    if args.command == "generate":
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "generation.lock").open("a+b") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            generate(base_rows, destination, resources, args.per_family, args.per_course)
    else:
        verify(base_rows, destination, resources)


if __name__ == "__main__":
    main()
