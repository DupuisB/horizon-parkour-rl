"""Collect verified v3 training finishes after short post-landing interventions."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path
from random import Random
from time import perf_counter

from collect_transition_recovery import PROFILES, disturbed_rollouts
from evaluate_campaign import verify_ghost
from horizon_parkour import Resources, _native
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from multicourse_policy import batch_for, geometry, trace_data
from train_report import json_text, read_rows, write_json
from staged_training import positive
from v2_campaign_alternatives import read_bound
from v2_campaign_corrections import controls, frame_digest
from v2_campaign_courses import DEFAULT_RESOURCES, ROOT, challenge_sequence, digest, publish_file
from v3_campaign_approaches import OUTPUT_ROOT, train_rows, write_rows
from v3_campaign_self_imitation import V3_TRAIN_ROOTS, annotation_only, distinct_launches, episode_jumps


def worklist(paths, limit, seed):
    banks = [train_rows(path, roots=V3_TRAIN_ROOTS) for path in paths]
    for field in ("id", "canonical_geometry_sha256"):
        values = [row[field] for bank in banks for row in bank]
        if len(values) != len(set(values)):
            raise ValueError(f"training banks must have distinct {field} values")
    rng = Random(seed)
    groups = []
    for bank in banks:
        ordinary = [row for row in bank if row["family"] == "ordinary"]
        obstacles = defaultdict(list)
        for row in bank:
            if row["family"] != "ordinary" and len(challenge_sequence(row.get("challenge"))) >= 2:
                obstacles[row["family"]].append(row)
        rng.shuffle(ordinary)
        for members in obstacles.values():
            rng.shuffle(members)
        grouped = [row for pair in zip_longest(*obstacles.values()) for row in pair if row is not None]
        groups.extend((ordinary, grouped))
    used_sources = set()
    selected = []
    for turn in zip_longest(*groups):
        for row in turn:
            if row is not None and row["source_template"] not in used_sources:
                used_sources.add(row["source_template"])
                selected.append(row)
                if len(selected) == limit:
                    return selected
    return selected


def intervention_mask(episode, trace, jumps):
    """Check the mask against the actual credited arrival and overridden controls."""
    stage = episode["intervention_after_landing"]
    delay = episode["delay"]
    mask = episode["excluded_imitation_ticks"]
    if not (1 <= stage < len(jumps) and 0 <= delay < 3 and mask and mask == sorted(set(mask))):
        raise ValueError("invalid completed-route intervention metadata")
    start = jumps[stage - 1]["landing_tick"] + delay + 1
    if not set(mask) <= {start, start + 1} or mask != trace["excluded_imitation_ticks"]:
        raise ValueError("intervened actions must be masked within the two-tick post-landing window")
    packets = controls(trace["frames"])
    axis, value = ((5, 0), (5, 6), (3, 0))[PROFILES.index(episode["profile"])]
    if any(packets[tick - 1][axis] != value for tick in mask):
        raise ValueError("stored controls disagree with the applied intervention")
    masked = set(mask)
    return [[*packet, 0] for tick, packet in enumerate(packets, 1) if tick not in masked]


def collect_attempts(raw, model, resources, config, seed):
    with closing(batch_for(raw, config["slots"], resources, config["layout"], record=True)) as batch:
        results = disturbed_rollouts(batch, model, config["samples"], seed)
        if (len(results) != config["samples"] or batch.practice_starts or batch.prefix_ticks
                or sum(row["ticks"] for row, _ in results) != batch.native_ticks
                or {row["world_seed"] for row, _ in results} != set(range(seed, seed + config["samples"]))):
            raise ValueError("intervention collection violated continuous native rollout accounting")
        return results, batch.native_ticks


def action_digest(frames):
    return digest(json_text(controls(frames), pretty=False).encode("utf-8"))


def outcomes(results):
    profiles = {name: Counter() for name in PROFILES}
    for episode, frames in results:
        counts = profiles[episode["profile"]]
        counts["attempted"] += 1
        counts["arrived_at_intervention_stage"] += episode["landings"] >= episode["intervention_after_landing"]
        if episode["excluded_imitation_ticks"]:
            counts["changed"] += 1
            counts["recovered"] += frames is not None
            if frames is None:
                counts["failed_before_next_landing" if episode["landings"] == episode["intervention_after_landing"]
                       else "failed_later"] += 1
        else:
            counts["unchanged_finishes"] += episode["status"] == "success"
    return profiles


def candidate_finishes(results):
    profiles = {name: [] for name in PROFILES}
    for episode, frames in sorted(results, key=lambda result: result[0]["world_seed"]):
        if frames is not None:
            profiles[episode["profile"]].append((episode, frames))
    used = set()
    for turn in zip_longest(*profiles.values()):
        for candidate in turn:
            if candidate is None:
                continue
            episode, _ = candidate
            identity = (episode["profile"], episode["intervention_after_landing"])
            if identity not in used:
                used.add(identity)
                yield candidate


def recovery_record(row, raw, episode, frames, folder, actor):
    trace = {"course": row["id"], "action_version": 7, "frames": frames,
             "checkpoint": actor, "trained_ticks": 0, "env_ticks": episode["ticks"],
             "world_seed": episode["world_seed"], "mode": episode["mode"],
             "excluded_imitation_ticks": episode["excluded_imitation_ticks"]}
    try:
        jumps = episode_jumps(json.loads(raw), trace, row["jump_count"])
    except (ValueError, AssertionError):
        return None
    if not distinct_launches(jumps):
        return None
    intervention_mask(episode, trace, jumps)
    trace_raw = json_text(trace, pretty=False).encode("utf-8")
    path = folder / f"{row['id']}-s{episode['world_seed']}.json"
    publish_file(path, trace_raw)
    labels = episode["ticks"] - len(episode["excluded_imitation_ticks"])
    record = {**row, "origin": "continuous_post_landing_recovery", "verified_jumps": jumps,
              "native_ticks": episode["ticks"], "staged_native_ticks": episode["ticks"],
              "base_replay_sha256": row["replay_sha256"], "replay_file": path.relative_to(ROOT).as_posix(),
              "replay_sha256": digest(trace_raw), "actions": controls(frames), "label_ticks": labels,
              "intervention": episode, "excluded_imitation_ticks": episode["excluded_imitation_ticks"]}
    record.pop("mirrored_ok", None)
    if row.get("challenge"):
        record["challenge"] = annotation_only(row["challenge"])
    return record


def collect(out, config, model, resources, selected):
    records, ledger = [], []
    family_profiles = defaultdict(lambda: defaultdict(Counter))
    start = perf_counter()
    for index, row in enumerate(selected):
        if perf_counter() - start >= config["seconds"] or (out / "stop.requested").is_file():
            break
        raw = read_bound(row["course_file"], row["course_sha256"])
        seed = config["seed"] + index * config["samples"]
        outcomes_for_course, ticks = collect_attempts(raw, model, resources, config, seed)
        profiles = outcomes(outcomes_for_course)
        saved = rejects = 0
        for episode, frames in candidate_finishes(outcomes_for_course):
            record = recovery_record(row, raw, episode, frames, out, config["actor"])
            if record is None:
                rejects += 1
                continue
            records.append(record)
            saved += 1
            profiles[episode["profile"]]["saved"] += 1
            if saved == config["keep"]:
                break
        for profile, counts in profiles.items():
            family_profiles[row["family"]][profile].update(counts)
        ledger.append({"id": row["id"], "family": row["family"], "seed": seed, "native_ticks": ticks,
                       "profiles": profiles, "saved": saved, "rejected_launches": rejects})
        write_rows(out / "courses.jsonl", ledger)
        if saved:
            write_rows(out / "collected.jsonl", records)
        print(f"{row['id']} {sum(c['recovered'] for c in profiles.values())}/"
              f"{sum(c['changed'] for c in profiles.values())} actual interventions recovered, {saved} retained", flush=True)
    write_json(out / "summary.json", {"courses": len(ledger), "retained": len(records),
                "training_label_ticks": sum(row["label_ticks"] for row in records),
                "family_profiles": family_profiles, "seconds": perf_counter() - start})


def verify(out, config, model, resources, selected):
    records = list(read_rows(out / "collected.jsonl"))
    if not records or len({row["replay_sha256"] for row in records}) != len(records):
        raise ValueError("expected distinct disturbed-policy recoveries")
    source = {row["id"]: (index, row) for index, row in enumerate(selected)}
    reruns = {}
    for record in records:
        index, row = source[record["id"]]
        raw = read_bound(row["course_file"], row["course_sha256"])
        trace = json.loads(read_bound(record["replay_file"], record["replay_sha256"]))
        episode = record["intervention"]
        if index not in reruns:
            sampled, _ = collect_attempts(raw, model, resources, config, config["seed"] + index * config["samples"])
            reruns[index] = {result["world_seed"]: (result, frame_digest(frames), action_digest(frames))
                             for result, frames in sampled if frames is not None}
        reproduced = reruns[index].get(episode["world_seed"])
        jumps = episode_jumps(json.loads(raw), trace, row["jump_count"])
        expected_labels = intervention_mask(episode, trace, jumps)
        if (reproduced != (episode, frame_digest(trace["frames"]), action_digest(trace["frames"]))
                or jumps != record["verified_jumps"]
                or not distinct_launches(jumps) or trace["world_seed"] != episode["world_seed"]
                or trace["checkpoint"] != config["actor"] or trace["mode"] != "sampled-with-disturbance"
                or record["actions"] != controls(trace["frames"])
                or record["excluded_imitation_ticks"] != trace["excluded_imitation_ticks"]
                or record.get("challenge") != annotation_only(row.get("challenge"))
                or any(record[key] != row[key] for key in ("split", "source_template", "family", "course_file",
                                                          "course_sha256", "canonical_geometry_sha256"))
                or record["base_replay_sha256"] != row["replay_sha256"] or geometry(raw) != row["canonical_geometry_sha256"]):
            raise ValueError(f"the source, intervention or native frames did not reproduce: {row['id']}")
        with closing(batch_for(raw, 1, resources, "staged", record=True)) as batch:
            ticks = verify_ghost(batch, trace)
            if batch.status[0] != "success" or batch.passed[0] != row["jump_count"]:
                raise ValueError(f"the recorded controls did not complete: {row['id']}")
        labels, label_ticks = trace_data(raw, trace, resources, config["layout"])
        if (ticks != label_ticks or ticks != record["native_ticks"] or labels[1].tolist() != expected_labels
                or len(expected_labels) != record["label_ticks"]):
            raise ValueError(f"the masked imitation labels did not reproduce: {row['id']}")
    manifests = {"manifest.jsonl": records, "manifest-ordinary.jsonl": [r for r in records if r["family"] == "ordinary"],
                 "manifest-multi.jsonl": [r for r in records if r["family"] != "ordinary"]}
    for name, entries in manifests.items():
        write_rows(out / name, entries)
    write_json(out / "verification.json", {"witnesses": len(records), "courses": len(reruns),
                "masked_control_ticks": sum(len(record["excluded_imitation_ticks"]) for record in records),
                "manifests": {name: {"witnesses": len(entries), "sha256": digest((out / name).read_bytes())}
                              for name, entries in manifests.items()}})
    print(f"Independently verified {len(records)} masked recoveries across {len(reruns)} training courses", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify"))
    parser.add_argument("--train", type=Path, action="append", default=[])
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--layout", default="clearance_3d_runway")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--courses", type=positive, default=48)
    parser.add_argument("--slots", type=positive, default=16)
    parser.add_argument("--samples", type=positive, default=32)
    parser.add_argument("--keep", type=positive, default=3)
    parser.add_argument("--seed", type=positive, default=63238117)
    parser.add_argument("--seconds", type=positive, default=180)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(OUTPUT_ROOT / "diagnostics"):
        parser.error("provide an --out under artifacts/v3-campaign/diagnostics")
    configure_runtime()
    native_hash = digest(Path(_native.__file__).read_bytes())
    if args.command == "collect":
        if not args.train or args.actor is None:
            parser.error("collect requires --train and --actor")
        actor = args.actor.resolve(strict=True)
        selected = worklist(args.train, args.courses, args.seed)
        if {row["family"] == "ordinary" for row in selected} != {True, False}:
            parser.error("the pilot requires ordinary and multi-obstacle training sources")
        out.mkdir(parents=True, exist_ok=False)
        config = {"actor": str(actor), "actor_sha256": digest(actor.read_bytes()), "layout": args.layout,
                  "native_sha256": native_hash, "sources": {str(p.resolve()): digest(p.read_bytes()) for p in args.train},
                  "ids": [row["id"] for row in selected], "seed": args.seed, "samples": args.samples, "slots": args.slots,
                  "seconds": args.seconds, "keep": args.keep, "resources": str(DEFAULT_RESOURCES)}
        write_json(out / "config.json", config)
    else:
        config = json.loads((out / "config.json").read_bytes())
        inputs = {**config["sources"], config["actor"]: config["actor_sha256"]}
        if native_hash != config["native_sha256"] or any(digest(Path(p).read_bytes()) != expected for p, expected in inputs.items()):
            raise ValueError("a source, actor, or the native runtime changed")
        selected = worklist([Path(path) for path in config["sources"]], len(config["ids"]), config["seed"])
        if [row["id"] for row in selected] != config["ids"]:
            raise ValueError("the training worklist changed")
    model = JointPolicy.load(config["actor"])
    if (model.actions[:, -1] != 0).any():
        raise ValueError("paired arrival interventions require one-tick controls")
    resources = Resources(config["resources"])
    if args.command == "collect":
        collect(out, config, model, resources, selected)
    else:
        verify(out, config, model, resources, selected)


if __name__ == "__main__":
    main()
