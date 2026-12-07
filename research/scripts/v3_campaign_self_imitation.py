"""Collect independently replayed sampled finishes for training-only self-imitation."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path
from time import perf_counter

from evaluate_campaign import at_pose, pose_bank, verify_ghost
from generate_training_routes import verify_jumps
from horizon_parkour import Resources, _native
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, geometry, spawn_intersects_geometry, trace_data
from train_report import json_text, read_rows, write_json
from staged_training import evaluate, positive
from v2_campaign_alternatives import read_bound
from v2_campaign_corrections import controls
from v2_campaign_courses import DEFAULT_RESOURCES, ROOT, digest, publish_file
from v3_campaign_approaches import OUTPUT_ROOT, selection, train_rows, write_rows


V3_TRAIN_ROOTS = (OUTPUT_ROOT / "train", OUTPUT_ROOT / "augment/train")
FOCUS = ("beam_takeoff", "wall_wrap", "neo_left", "neo_right", "connected_strange", "low_ceiling")


def worklist(paths, count, seed):
    banks = [train_rows(path, roots=V3_TRAIN_ROOTS) for path in paths]
    for field in ("id", "canonical_geometry_sha256"):
        values = [row[field] for bank in banks for row in bank]
        if len(values) != len(set(values)):
            raise ValueError(f"training banks must have distinct {field} values")
    groups = [selection(bank, FOCUS, len(bank), seed + i) for i, bank in enumerate(banks)]
    return [row for turn in zip_longest(*groups) for row in turn if row is not None][:count]


def annotation_only(challenge):
    if challenge is None:
        return None
    return {key: ([annotation_only(item) for item in value] if key == "sequence" else value)
            for key, value in challenge.items() if key != "evidence"}


def episode_jumps(course, trace, expected):
    """Record actual native launches and confirm the independently credited route landings."""
    jumps = verify_jumps(course, trace, min_jump_velocity=float("-inf"))
    credited = [frame["tick"] for frame in trace["frames"]
                if (frame.get("reward_components") or {}).get("landing") == 1]
    if len(jumps) != expected or [jump["landing_tick"] for jump in jumps] != credited:
        raise ValueError("launch records disagree with credited native route landings")
    return jumps


def distinct_launches(jumps):
    landings = [jump["landing_tick"] for jump in jumps]
    return all(previous < jump["takeoff_tick"] < jump["landing_tick"]
               for previous, jump in zip([0, *landings[:-1]], jumps, strict=True))


def source_poses(row, seed, offsets):
    return pose_bank(seed, row["course_sha256"], offsets, .15, 12.)


def pose_seed(seed, samples, size, course_index, pose_index):
    return seed + (pose_index * size + course_index) * (samples + 1)


def rare_success_records(records, courses):
    """Keep finishes from poses with a sampled finish rate of at most one quarter."""
    rare = {(row["id"], row["pose"]) for row in courses if 0 < 4 * row["finishes"] <= row["attempts"]}
    return [record for record in records if (record["id"], record["pose"]) in rare]


def collect_pose(row, variant, actor, model, resources, args, seed, pose_index, out, saved):
    course = json.loads(variant)
    stage_count = len(course["route"]["targets"]) + 1
    found = []
    sampled_finishes = 0
    rejected_launches = 0
    distinct = set()

    def on_episode(episode, frames):
        nonlocal sampled_finishes, rejected_launches
        if episode["mode"] != "sampled" or episode["status"] != "success":
            return
        sampled_finishes += 1
        if len(found) >= args.keep:
            return
        if episode["landings"] != stage_count:
            raise ValueError("sampled finish did not credit every landing")
        trace = {"course": row["id"], "action_version": 7, "frames": frames,
                 "checkpoint": str(actor), "trained_ticks": 0, "env_ticks": episode["ticks"],
                 "world_seed": episode["world_seed"], "mode": "sampled"}
        actions = controls(frames)
        signature = tuple(map(tuple, actions))
        if signature in distinct:
            return
        try:
            jumps = episode_jumps(course, trace, stage_count)
        except (ValueError, AssertionError):
            rejected_launches += 1
            return
        if not distinct_launches(jumps):
            rejected_launches += 1
            return
        distinct.add(signature)
        found.append((episode, trace, actions, jumps))

    try:
        batch = batch_for(variant, args.slots, resources, args.layout, record=True)
    except ValueError as error:
        if not pose_index or not spawn_intersects_geometry(error):
            raise
        return {"pose": pose_index, "rejected_spawn": True, "attempts": 0, "finishes": 0, "saved": 0}
    with closing(batch):
        rows, _, _ = evaluate(model, batch, args.samples, seed, on_episode=on_episode)
        if batch.practice_starts or batch.prefix_ticks or sum(row["ticks"] for row in rows) != batch.native_ticks:
            raise ValueError("collection violated continuous rollout accounting")

    course_path = out / f"{row['id']}-p{pose_index:02}.course.json"
    course_file = row["course_file"] if not pose_index else course_path.relative_to(ROOT).as_posix()
    if found and pose_index:
        publish_file(course_path, variant)
    for episode, trace, actions, jumps in found:
        trace_raw = json_text(trace, pretty=False).encode("utf-8")
        with closing(batch_for(variant, 1, resources, "staged", record=True)) as native:
            ticks = verify_ghost(native, json.loads(trace_raw))
            if ticks != episode["ticks"] or native.passed[0] != stage_count or native.status[0] != "success":
                raise ValueError("independent replay did not finish the sampled route")
        trace_path = out / f"{row['id']}-p{pose_index:02}-s{episode['index']:04}.json"
        publish_file(trace_path, trace_raw)
        record = {**row, "origin": "continuous_sampled_self_imitation", "verified_jumps": jumps,
                  "pose": pose_index, "sample_index_in_pose": episode["index"], "world_seed": episode["world_seed"],
                  "native_ticks": ticks, "staged_native_ticks": ticks, "actions": actions,
                  "base_course_sha256": row["course_sha256"], "base_replay_sha256": row["replay_sha256"],
                  "course_file": course_file, "course_sha256": digest(variant),
                  "replay_file": trace_path.relative_to(ROOT).as_posix(), "replay_sha256": digest(trace_raw)}
        record.pop("mirrored_ok", None)
        if row.get("challenge"):
            record["challenge"] = annotation_only(row["challenge"])
        saved.append(record)
    return {"pose": pose_index, "attempts": args.samples, "finishes": sampled_finishes, "saved": len(found),
            "rejected_launches": rejected_launches, "native_ticks": batch.native_ticks}


def collect(args, chosen, actor, model, resources):
    saved, summaries = [], []
    start = perf_counter()
    for pose_index in range(args.offsets + 1):
        for i, row in enumerate(chosen):
            if perf_counter() - start >= args.seconds or (args.out / "stop.requested").exists():
                break
            raw = read_bound(row["course_file"], row["course_sha256"])
            pose = source_poses(row, args.seed, args.offsets)[pose_index]
            variant = at_pose(raw, pose)
            seed = pose_seed(args.seed, args.samples, len(chosen), i, pose_index)
            result = collect_pose(row, variant, actor, model, resources, args, seed, pose_index, args.out, saved)
            summaries.append({"id": row["id"], "family": row["family"], **result})
            if result["saved"]:
                write_rows(args.out / "collected.jsonl", saved)
            write_rows(args.out / "courses.jsonl", summaries)
            print(f"{row['id']} pose {pose_index}: {result['finishes']}/{result['attempts']} sampled, "
                  f"{result['saved']} retained", flush=True)
    counters = defaultdict(Counter)
    for row in summaries:
        counters[row["family"]].update({key: row[key] for key in ("attempts", "finishes", "saved")})
    summary = {"courses": len({row["id"] for row in summaries}), "witnesses": len(saved),
               "canonical": sum(not row["pose"] for row in saved), "offset": sum(bool(row["pose"]) for row in saved),
               "label_ticks": sum(row["native_ticks"] for row in saved), "family": dict(counters),
               "rejected_launches": sum(row.get("rejected_launches", 0) for row in summaries),
               "seconds": perf_counter() - start}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def verify(folder, config, chosen, resources):
    manifest = folder / "manifest.jsonl"
    spool = folder / "collected.jsonl"
    records = list(read_rows(spool))
    if not records or len({row["replay_sha256"] for row in records}) != len(records):
        raise ValueError("expected distinct successful sampled witnesses")
    lookup = {row["id"]: (i, row) for i, row in enumerate(chosen)}
    verified, missing_launch = [], []
    for record in records:
        index, row = lookup[record["id"]]
        base = read_bound(row["course_file"], row["course_sha256"])
        pose = source_poses(row, config["seed"], config["offsets"])[record["pose"]]
        sample = record["sample_index_in_pose"]
        expected_seed = pose_seed(config["seed"], config["samples"], len(chosen), index, record["pose"]) + sample
        raw = read_bound(record["course_file"], record["course_sha256"])
        trace = json.loads(read_bound(record["replay_file"], record["replay_sha256"]))
        if (raw != at_pose(base, pose) or geometry(raw) != row["canonical_geometry_sha256"]
                or record["base_course_sha256"] != row["course_sha256"]
                or record["base_replay_sha256"] != row["replay_sha256"]
                or any(record[key] != row[key] for key in ("split", "source_template", "family", "canonical_geometry_sha256"))
                or record.get("challenge") != annotation_only(row.get("challenge"))
                or trace["checkpoint"] != config["actor"] or trace["mode"] != "sampled"
                or not 0 <= sample < config["samples"] or trace["world_seed"] != expected_seed
                or trace["world_seed"] != record["world_seed"] or trace.get("excluded_imitation_ticks")
                or record["actions"] != controls(trace["frames"])
                or episode_jumps(json.loads(raw), trace, row["jump_count"]) != record["verified_jumps"]):
            raise ValueError(f"sampled witness metadata disagrees with its training source: {row['id']}")
        with closing(batch_for(raw, 1, resources, "staged", record=True)) as batch:
            ticks = verify_ghost(batch, trace)
            if batch.status[0] != "success" or batch.passed[0] != row["jump_count"]:
                raise ValueError(f"sampled witness did not complete: {row['id']}")
        labels, label_ticks = trace_data(raw, trace, resources, config["layout"])
        if ticks != label_ticks or ticks != record["native_ticks"] or labels[1].tolist() != [
            [*packet, 0] for packet in record["actions"]
        ]:
            raise ValueError(f"imitation labels changed during replay: {row['id']}")
        if distinct_launches(record["verified_jumps"]):
            verified.append(record)
        else:
            missing_launch.append({key: record[key] for key in ("id", "pose", "sample_index_in_pose", "replay_sha256")})
    if not verified:
        raise ValueError("no sampled finish supplied a distinct launch for every landing")
    subsets = {"canonical": [row for row in verified if not row["pose"]],
               "offset": [row for row in verified if row["pose"]],
               "rare": rare_success_records(verified, read_rows(folder / "courses.jsonl"))}
    write_rows(manifest, verified)
    checked = {}
    for name, subset in subsets.items():
        path = folder / f"manifest-{name}.jsonl"
        write_rows(path, subset)
        checked[name] = {"witnesses": len(subset), "sha256": digest(path.read_bytes())}
    count = len({row["id"] for row in verified})
    write_json(folder / "verification.json", {"witnesses": len(verified), "courses": count,
                "label_ticks": sum(row["native_ticks"] for row in verified), "sha256": digest(manifest.read_bytes()),
                "collected_sha256": digest(spool.read_bytes()), "missing_distinct_launch": missing_launch,
                "actor_sha256": config["actor_sha256"], "native_sha256": config["native_sha256"], "subsets": checked})
    print(f"Independently verified {len(verified)} sampled finishes across {count} training courses, "
          f"including {len(subsets['rare'])} from poses at or below a 25% sampled finish rate", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify"))
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--layout", default="clearance_3d_runway")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--courses", type=positive, default=72)
    parser.add_argument("--slots", type=positive, default=16)
    parser.add_argument("--samples", type=positive, default=32)
    parser.add_argument("--keep", type=positive, default=2)
    parser.add_argument("--offsets", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--seed", type=positive, default=83945261)
    parser.add_argument("--seconds", type=positive, default=360)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(OUTPUT_ROOT / "diagnostics"):
        parser.error("provide an --out under artifacts/v3-campaign/diagnostics")
    configure_runtime()
    if args.command == "collect":
        if not args.train or args.actor is None:
            parser.error("collect requires --train and --actor")
        chosen = worklist(args.train, args.courses, args.seed)
        if not chosen:
            parser.error("expected at least one course in the target families")
        actor = args.actor.resolve(strict=True)
        model = JointPolicy.load(actor)
        if (model.actions[:, -1] != 0).any():
            raise ValueError("self-imitation requires one-tick Action v7 packets")
        args.out.mkdir(parents=True, exist_ok=False)
        config = {"actor": str(actor), "actor_sha256": digest(actor.read_bytes()), "layout": args.layout,
                  "native_sha256": digest(Path(_native.__file__).read_bytes()), "seed": args.seed,
                  "sources": {str(path.resolve()): digest(path.read_bytes()) for path in args.train},
                  "ids": [row["id"] for row in chosen], "offsets": args.offsets, "samples": args.samples,
                  "slots": args.slots, "keep": args.keep, "seconds": args.seconds,
                  "resources": str(args.resources.resolve())}
        write_json(args.out / "config.json", config)
        collect(args, chosen, actor, model, Resources(config["resources"]))
    else:
        config = json.loads((args.out / "config.json").read_bytes())
        inputs = {**config["sources"], config["actor"]: config["actor_sha256"], _native.__file__: config["native_sha256"]}
        if any(digest(Path(path).read_bytes()) != expected for path, expected in inputs.items()):
            raise ValueError("the source manifest, actor, or native runtime changed")
        chosen = worklist([Path(path) for path in config["sources"]], len(config["ids"]), config["seed"])
        if [row["id"] for row in chosen] != config["ids"]:
            raise ValueError("the training identities changed")
        verify(args.out, config, chosen, Resources(config["resources"]))


if __name__ == "__main__":
    main()
