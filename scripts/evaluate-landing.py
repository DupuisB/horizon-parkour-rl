#!/usr/bin/env python3
"""Evaluate a saved policy from spawn through the native landing outcome."""

import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import runpy

SCRIPTS = Path(__file__).resolve().parent
TRAINER = runpy.run_path(str(SCRIPTS / "train-ppo.py"))

import numpy as np

from horizon_parkour import ParkourBatch
from horizon_parkour.approach import GroundedRunway
from horizon_parkour.ppo import evaluate, evaluate_policy
from horizon_parkour.takeoff import LAUNCH_DEPTH, in_launch_region


def frame(obs, info, slot):
    return {
        "tick": int(info["tick"][slot]), "position": info["position"][slot].tolist(),
        "velocity": info["velocity"][slot].tolist(), "grounded": bool(obs[slot, 3]),
        "jumped": bool(info["jumped"][slot]), "status": str(info["status"][slot]),
    }


def describe(rows, definition):
    geometry = GroundedRunway.from_course(definition)
    runway = geometry.runway
    if not np.array_equal(runway.direction, [0, 1]):
        raise ValueError("gap clearance diagnostics require the straight +Z course")
    goal = json.loads(definition)["goal"]
    far_lip, top = goal["min"]["z"], goal["min"]["y"] + 1
    initial, info = rows[0]
    episodes = [{"initial": frame(initial, info, i), "steps": []} for i in range(len(initial))]
    for actions, active, obs, reward, info in rows[1:]:
        for i in np.flatnonzero(active):
            episodes[i]["steps"].append({
                **frame(obs, info, i), "action": actions[i].tolist(), "reward": float(reward[i]),
            })
    for episode in episodes:
        steps = episode["steps"]
        frames = [episode["initial"], *steps]
        positions = np.array([f["position"] for f in frames])
        along = runway.along(positions)
        region = [in_launch_region(geometry, pos, f["grounded"]) for pos, f in zip(positions, frames)]
        episode.update(reached_launch_region=any(region), takeoffs=[], early_hop_ticks=[], cleared_gap=False)
        for i, (before, after) in enumerate(zip(frames, steps)):
            x0, y0, z0 = before["position"]
            x1, y1, z1 = after["position"]
            if before["grounded"] and after["jumped"] and not after["grounded"] and y1 > y0 and after["velocity"][1] > 0:
                early = along[i] < max(0.0, runway.length - LAUNCH_DEPTH)
                if early:
                    episode["early_hop_ticks"].append(after["tick"])
                episode["takeoffs"].append({
                    "tick": after["tick"], "position": before["position"],
                    "distance_to_edge": float(runway.length - along[i]), "forward_velocity": after["velocity"][2],
                    "early": bool(early), "valid": bool(region[i] and z1 > z0 and after["velocity"][2] > 0),
                })
            if z0 < far_lip <= z1:
                fraction = (far_lip - z0) / (z1 - z0)
                x, y = x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)
                episode["cleared_gap"] |= goal["min"]["x"] <= x < goal["max"]["x"] + 1 and y >= top - 1e-6
    return episodes


def summarize(episodes, metrics, sizes):
    takeoffs, post, flight, flight_positions, final, landed = [], [], [], [], [], []
    for episode in episodes:
        steps = episode["steps"]
        final.append(steps[-1]["position"])
        if steps[-1]["status"] == "success":
            landed.append(steps[-1]["position"])
        takeoff = next((event for event in episode["takeoffs"] if event["valid"]), None)
        if takeoff is None:
            continue
        takeoffs.append(takeoff)
        following = steps[takeoff["tick"]:]
        post.extend(following)
        for step in following:
            # Includes the contact tick. Its action was chosen while airborne.
            flight.append(step)
            if step["grounded"]:
                flight_positions.append(step["position"])
                break

    def mean(values):
        return np.mean(values, axis=0).tolist() if len(values) else None

    def counts(steps):
        return {
            "ticks": len(steps),
            "component_counts": [
                np.bincount([f["action"][i] for f in steps], minlength=size).tolist()
                if steps else [0] * int(size)
                for i, size in enumerate(sizes)
            ],
            "joint_counts": dict(Counter(",".join(map(str, f["action"])) for f in steps)),
        }

    count = len(episodes)
    return {
        "metrics": metrics,
        "valid_takeoff_rate": len(takeoffs) / count,
        "launch_region_rate": sum(e["reached_launch_region"] for e in episodes) / count,
        "gap_clearance_rate": sum(e["cleared_gap"] for e in episodes) / count,
        "fall_rate": metrics["outcomes"].get("fell", 0) / count,
        "timeout_rate": metrics["outcomes"].get("truncated", 0) / count,
        "early_hop_episode_rate": sum(bool(e["early_hop_ticks"]) for e in episodes) / count,
        "early_hop_tick_counts": dict(Counter(str(t) for e in episodes for t in e["early_hop_ticks"])),
        "valid_takeoff_tick_counts": dict(Counter(str(e["tick"]) for e in takeoffs)),
        "mean_valid_takeoff": {key: mean([e[key] for e in takeoffs]) for key in (
            "tick", "position", "distance_to_edge", "forward_velocity",
        )},
        "post_takeoff_actions": counts(post),
        "first_flight_actions": counts(flight),
        "first_flight_mean_forward_velocity": mean([f["velocity"][2] for f in flight]),
        "mean_first_flight_contact_position": mean(flight_positions),
        "mean_final_position": mean(final),
        "mean_native_landing_position": mean(landed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed-script", action="store_true", help="evaluate the M6a1 script separately")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    TRAINER["configure_runtime"]()
    config = TRAINER["read_json"](args.run / "config.json")
    if len(config["training_ids"]) != 1:
        parser.error("expected one training course")
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    metadata = TRAINER["read_json"](args.run / "provenance.json")
    for key, expected in (
        ("observation_version", TRAINER["OBSERVATION_VERSION"]),
        ("action_version", config["action_version"]),
        ("resource_sha256", TRAINER["resource_hashes"](resource_dir)),
    ):
        if metadata[key] != expected:
            raise ValueError(f"evaluation environment mismatch: {key}")
    course_id = config["training_ids"][0]
    # Export training geometry only, even for checkpoints with validation suites.
    course_config = {**config, "validation_ids": [], "task": TRAINER["TAKEOFF_TASK"]}
    definition = TRAINER["load_courses"](course_config, TRAINER["ROOT"] / "target/release/parkour-benchmark")[course_id]
    ids = [course_id] * config["eval_episodes_per_course"]["training"]
    source = TRAINER["checkpoint"](args.run, args.step)
    model = TRAINER["TimedPPO"].load(source, device="cpu")
    seed = config["eval_seed"]
    results, traces = {}, {}
    with closing(ParkourBatch(
        [definition] * len(ids), resources=TRAINER["Resources"](resource_dir),
        action_version=config["action_version"], track_position=True, track_movement=True, **config["episode"],
    )) as batch:
        for mode in ("greedy", "sampled"):
            rows = []
            metrics = evaluate_policy(model, batch, ids, seed, mode == "greedy", trace_rows=rows)
            traces[mode] = describe(rows, definition)
            results[mode] = summarize(traces[mode], metrics, batch.single_action_space.nvec)
        if args.fixed_script:
            fixed = runpy.run_path(str(SCRIPTS / "evaluate-baselines.py"))
            ticks = iter(range(config["episode"]["max_ticks"]))
            rows = []
            metrics = evaluate(
                batch, ids, lambda obs: fixed["policy_actions"]("scripted", next(ticks), len(obs), None),
                seed, trace_rows=rows,
            )
            traces["fixed_script"] = describe(rows, definition)
            results["fixed_script"] = summarize(traces["fixed_script"], metrics, batch.single_action_space.nvec)

    args.output.mkdir(parents=True)
    TRAINER["write_json"](args.output / "evaluation.json", {
        "schema": 1, "task": "parkour_landing_v1", "course": course_id, "seed": seed,
        "step": args.step, "checkpoint_sha256": TRAINER["digest"](source), "controllers": results,
    })
    with (args.output / "movement-traces.json.gz").open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as archive:
            archive.write((json.dumps(traces, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
