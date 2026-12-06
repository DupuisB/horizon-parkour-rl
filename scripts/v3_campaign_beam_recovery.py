"""Collect exact native beam recoveries from off-center grounded approaches."""

import argparse
from collections import Counter
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from random import Random

from horizon_parkour import ParkourBatch, Resources
from horizon_parkour.full_map import replay_frame
from multicourse_policy import trace_data
from overnight_report import json_text, read_json, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from v2_campaign_alternatives import read_bound, verified_alternative
from v2_campaign_corrections import controls
from v2_campaign_courses import digest, publish_file
from v2_campaign_obstacles import from_course, solve
from v3_campaign_courses import DEFAULT_OUT, DEFAULT_RESOURCES, ROOT, challenge_sequence


MIN_LATERAL = 0.20
MAX_LATERAL = 0.65
ORIGIN = "native-beam-approach-disturbance"


def beam_feature(row):
    return next((entry for entry in challenge_sequence(row.get("challenge"))
                 if entry["family"] == "beam_takeoff"), None)


def perturb(actions, handoff, length, lateral):
    prefix = [list(action) for action in actions[:handoff]]
    for packet in prefix[-length:]:
        packet[1] = lateral
    return prefix


def branch_state(raw, fall_y, prefix, resources):
    with closing(ParkourBatch([raw], resources=resources, max_ticks=600, fall_below_y=fall_y,
                              track_position=True, track_movement=True)) as batch:
        obs, info = batch.reset(seed=42)
        for packet in prefix:
            obs, _, term, trunc, info = batch.step([packet])
            if term[0] or trunc[0]:
                return None
        if not obs[0, 3] or not info["jump_ready"][0]:
            return None
        return replay_frame(0, obs, info)


def relative_to_lip(state, feature):
    tx, _, tz = feature["takeoff"]
    x, _, z = state["position"]
    forward_x, forward_z = feature["forward_axis"]
    side_x, side_z = feature["side_axis"]
    dx, dz = x - (tx + 0.5), z - (tz + 0.5)
    return dx * forward_x + dz * forward_z, dx * side_x + dz * side_z


def candidates(row, feature, raw, fall_y, side, resources):
    stage = feature["jump"]
    actions = row["actions"]
    departure = row["verified_jumps"][stage - 1]["takeoff_tick"] - 1
    arrival = row["verified_jumps"][stage - 2]["landing_tick"] if stage > 1 else 0
    windows = list(product((1, 3, 5), (2, 3)))
    order = (row["sample_index"] + side) % len(windows)
    windows = windows[order:] + windows[:order] + [(1, 1), (3, 1), (5, 1)]
    for lead, length in windows:
        handoff = departure - lead
        if handoff - length <= arrival:
            continue
        prefix = perturb(actions, handoff, length, side)
        state = branch_state(raw, fall_y, prefix, resources)
        if state is None:
            continue
        forward, lateral = relative_to_lip(state, feature)
        if -1.25 <= forward <= 0.75 and MIN_LATERAL <= abs(lateral) <= MAX_LATERAL:
            yield prefix, state, {"handoff_tick": handoff, "duration": length, "lateral_packet": side,
                                  "forward_blocks": forward, "lateral_blocks": lateral}


def continue_branch(row, course, feature, prefix, resources):
    handoff = len(prefix)
    reference_challenge = row["challenge"]
    actions = prefix + row["actions"][handoff:]
    result = verified_alternative(course, reference_challenge, actions, resources)
    if result is not None and result[3][feature["jump"] - 1]["takeoff_tick"] > handoff:
        return actions, result

    stage = feature["jump"]
    waypoints = [list(map(tuple, pad)) for pad in row["solver_waypoints"]]
    waypoints[stage - 1] = waypoints[stage - 1][-1:]
    actions = solve(course, waypoints, reference_challenge, resources, prefix=prefix, start_stage=stage)
    if actions is None:
        return None
    result = verified_alternative(course, reference_challenge, actions, resources)
    if result is None or result[3][stage - 1]["takeoff_tick"] <= handoff:
        return None
    return actions, result


def apply_exclusion(result, state, disturbance):
    trace, _, _, _, _, _ = result
    handoff = disturbance["handoff_tick"]
    frame = trace["frames"][handoff]
    if any(frame[key] != state[key] for key in ("position", "velocity", "yaw", "grounded")):
        raise ValueError("continuous replay did not reproduce the off-center beam state")
    trace["checkpoint"] = ORIGIN
    trace["excluded_imitation_ticks"] = list(range(1, handoff + 1))


def row_for(folder, base, feature, disturbance, actions, result):
    trace, run, staged, jumps, mirrored, challenge = result
    name = f"{base['id']}-beam-{feature['jump']:02d}-lateral-{disturbance['lateral_packet']}.json"
    replay = folder / name
    data = json_text(trace, pretty=False).encode()
    publish_file(replay, data)
    return {**base, "replay_file": replay.relative_to(ROOT).as_posix(), "replay_sha256": digest(data),
            "base_replay_sha256": base["replay_sha256"], "origin": ORIGIN,
            "native_ticks": run["ticks"], "staged_native_ticks": staged["ticks"],
            "verified_jumps": jumps, "mirrored_ok": mirrored, "actions": actions, "challenge": challenge,
            "beam_jump": feature["jump"], "disturbance": disturbance,
            "excluded_imitation_ticks": trace["excluded_imitation_ticks"]}


def train_sources(manifests, count, seed):
    available = {}
    for path in manifests:
        for row in read_rows(path):
            if row["split"] != "train" or not row["source_template"].startswith("v3-train-"):
                raise ValueError("beam recovery requires primary v3 training witnesses")
            if beam_feature(row) is not None:
                available[row["id"]] = row
    rows = sorted(available.values(), key=lambda row: row["id"])
    Random(seed).shuffle(rows)
    return rows[:count]


def collect(folder, sources, resources):
    manifest = folder / "manifest.jsonl"
    entries = list(read_rows(manifest))
    completed = {(item["id"], item["disturbance"]["lateral_packet"]) for item in entries}
    stop = folder / "stop.request"
    for row in sources:
        if stop.exists():
            break
        course = json.loads(read_bound(row["course_file"], row["course_sha256"]))
        raw, _, fall_y = from_course(course)
        feature = beam_feature(row)
        for side in (1, 2):
            if (row["id"], side) in completed:
                continue
            for prefix, state, disturbance in candidates(row, feature, raw, fall_y, side, resources):
                if stop.exists():
                    break
                recovered = continue_branch(row, course, feature, prefix, resources)
                if recovered is not None:
                    actions, result = recovered
                    apply_exclusion(result, state, disturbance)
                    entries.append(row_for(folder, row, feature, disturbance, actions, result))
                    write_text(manifest, "".join(json_text(entry, pretty=False) for entry in entries))
                    print(f"{row['id']} tick {disturbance['handoff_tick']} lateral {disturbance['lateral_blocks']:.3f}",
                          flush=True)
                    break
    print(f"collected {len(entries)} verified beam recoveries", flush=True)


def verify(folder, sources, resources):
    by_id = {row["id"]: row for row in sources}
    entries = list(read_rows(folder / "manifest.jsonl"))
    if not entries or len({row["replay_sha256"] for row in entries}) != len(entries):
        raise ValueError("expected distinct beam recovery witnesses")
    for row in entries:
        base = by_id[row["id"]]
        source_trace = json.loads(read_bound(base["replay_file"], base["replay_sha256"]))
        if controls(source_trace["frames"]) != base["actions"]:
            raise ValueError(f"source replay actions differ for {base['id']}")
        course_raw = read_bound(base["course_file"], base["course_sha256"])
        course = json.loads(course_raw)
        raw, _, fall_y = from_course(course)
        feature = beam_feature(base)
        record = row["disturbance"]
        prefix = perturb(base["actions"], record["handoff_tick"], record["duration"], record["lateral_packet"])
        state = branch_state(raw, fall_y, prefix, resources)
        forward, lateral = relative_to_lip(state, feature) if state is not None else (None, None)
        identity = ("id", "split", "family", "source_template", "course_file", "course_sha256",
                    "canonical_geometry_sha256", "geometry_sha256")
        if (any(row[key] != base[key] for key in identity) or row["base_replay_sha256"] != base["replay_sha256"]
                or row["beam_jump"] != feature["jump"] or row["actions"][:len(prefix)] != prefix
                or state is None or not MIN_LATERAL <= abs(lateral) <= MAX_LATERAL
                or (forward, lateral) != (record["forward_blocks"], record["lateral_blocks"])):
            raise ValueError(f"beam recovery did not reproduce source or grounded disturbance: {row['replay_file']}")
        result = verified_alternative(course, base["challenge"], row["actions"], resources)
        if result is None:
            raise ValueError(f"native beam recovery did not finish: {row['replay_file']}")
        apply_exclusion(result, state, record)
        trace, run, staged, jumps, mirrored, challenge = result
        if (trace != json.loads(read_bound(row["replay_file"], row["replay_sha256"]))
                or trace["excluded_imitation_ticks"] != row["excluded_imitation_ticks"]
                or jumps[row["beam_jump"] - 1]["takeoff_tick"] <= record["handoff_tick"]
                or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
                or jumps != row["verified_jumps"] or mirrored != row["mirrored_ok"] or challenge != row["challenge"]):
            raise ValueError(f"beam recovery evidence differs: {row['replay_file']}")
        labels, _ = trace_data(course_raw, trace, resources, "clearance_3d_route")
        if labels[1][:, :6].tolist() != row["actions"][len(prefix):]:
            raise ValueError(f"the training reader did not emit exactly the teacher suffix: {row['replay_file']}")
    counts = Counter(row["family"] for row in entries)
    offset = [abs(row["disturbance"]["lateral_blocks"]) for row in entries]
    summary = {"witnesses": len(entries), "verified_courses": len({row["id"] for row in entries}),
               "source_courses": len(sources), "families": dict(counts),
               "absolute_lateral_blocks": [min(offset), max(offset)],
               "manifest_sha256": digest((folder / "manifest.jsonl").read_bytes())}
    write_json(folder / "verification.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify"))
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "beam-recovery")
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--courses", type=int, default=64)
    parser.add_argument("--seed", type=int, default=248318450)
    args = parser.parse_args()
    folder = args.out.resolve()
    if not folder.is_relative_to(DEFAULT_OUT) or args.courses < 1:
        parser.error("provide a v3 output directory and a positive course limit")
    resources = Resources(str(args.resources.resolve()))
    source = folder / "source.json"
    if args.command == "collect":
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if source.exists():
            sources = read_json(source)["rows"]
        elif args.command == "collect" and args.train:
            sources = train_sources(args.train, args.courses, args.seed)
            if not sources:
                raise ValueError("none of the v3 training courses contains an annotated beam")
            write_json(source, {"seed": args.seed, "manifests": [str(path.resolve()) for path in args.train],
                                "rows": sources}, replace=False)
        else:
            parser.error("collect requires --train and verify requires the published source.json")
        (collect if args.command == "collect" else verify)(folder, sources, resources)


if __name__ == "__main__":
    main()
