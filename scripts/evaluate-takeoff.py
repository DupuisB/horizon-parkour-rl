#!/usr/bin/env python3
"""Evaluate a saved M6a5 run and replay successful departures with fixed controls."""

import argparse
from contextlib import closing
import csv
import gzip
import json
import os
from pathlib import Path
import runpy

SCRIPTS = Path(__file__).resolve().parent
TRAINER = runpy.run_path(str(SCRIPTS / "train-ppo.py"))
BASELINES = runpy.run_path(str(SCRIPTS / "evaluate-baselines.py"))

import numpy as np

from horizon_parkour import ParkourBatch
from horizon_parkour.approach import TASK as APPROACH_TASK
from horizon_parkour.ppo import evaluate, evaluate_policy
from horizon_parkour.takeoff import LAUNCH_DEPTH, TASK

CONTROLS = (1, 0, 0, 1)  # Hold W and sprint, release jump and lateral controls.
CONTINUATION_TICKS = 20


def frame(obs, info, slot):
    return {
        "position": info["position"][slot].tolist(),
        "velocity": info["velocity"][slot].tolist(),
        "grounded": bool(obs[slot, 3]),
        "jumped": bool(info["jumped"][slot]),
    }


def episode_traces(rows, runway):
    initial, info = rows[0]
    episodes = [{"initial": frame(initial, info, i), "steps": []} for i in range(len(initial))]
    for actions, active, obs, reward, info in rows[1:]:
        for slot in np.flatnonzero(active):
            episodes[slot]["steps"].append({
                **frame(obs, info, slot), "action": actions[slot].tolist(),
                "reward": float(reward[slot]), "status": str(info["status"][slot]),
            })
    for episode in episodes:
        steps = episode["steps"]
        before = [episode["initial"], *steps[:-1]]
        along = runway.along(np.array([row["position"] for row in before]))
        early = along < max(0.0, runway.length - LAUNCH_DEPTH)
        episode["pre_region_ticks"] = int(early.sum())
        episode["pre_region_jump_inputs"] = sum(row["action"][2] for row, mask in zip(steps, early) if mask)
        episode["pre_region_jumps"] = sum(
            new["jumped"] and old["grounded"] and not new["grounded"]
            and new["velocity"][1] > 0 and new["position"][1] > old["position"][1]
            for old, new, mask in zip(before, steps, early) if mask
        )
        if steps[-1]["status"] == "success":
            episode["takeoff"] = {
                "tick": len(steps),
                "position": before[-1]["position"],
                "forward_velocity": float(np.array(steps[-1]["velocity"])[[0, 2]] @ runway.direction),
                "distance_to_edge": float(runway.length - along[-1]),
            }
    return episodes


def continue_flights(episodes, definition, config, resources, seed):
    course = json.loads(definition)
    goal_min, goal_max = course["goal"]["min"], course["goal"]["max"]
    far_lip, top = goal_min["z"], goal_min["y"] + 1
    max_ticks = config["episode"]["max_ticks"] + CONTINUATION_TICKS
    with closing(ParkourBatch(
        [definition] * len(episodes), resources=resources, track_position=True, track_movement=True,
        **{**config["episode"], "max_ticks": max_ticks},
    )) as batch:
        obs, info = batch.reset(seed=seed)
        active = np.array(["takeoff" in episode for episode in episodes])
        for slot in np.flatnonzero(active):
            episode = episodes[slot]
            if frame(obs, info, slot) != episode["initial"]:
                raise ValueError(f"initial movement differs in native replay for slot {slot}")
            episode["continuation"] = {"steps": [], "cleared_gap": False, "native_landing": False}
        actions = np.zeros((len(episodes), 4), dtype=int)
        for index in range(max_ticks):
            if not active.any():
                break
            slots = np.flatnonzero(active)
            for slot in slots:
                steps = episodes[slot]["steps"]
                actions[slot] = steps[index]["action"] if index < len(steps) else CONTROLS
            obs, _, terminated, truncated, info = batch.step(actions, active=active)
            for slot in slots:
                episode = episodes[slot]
                steps = episode["steps"]
                state = frame(obs, info, slot)
                if index < len(steps):
                    if terminated[slot] or truncated[slot] or any(
                        state[key] != steps[index][key] for key in state
                    ):
                        raise ValueError(f"native movement differs at slot {slot}, tick {index + 1}")
                    continue
                flight = episode["continuation"]
                previous = flight["steps"][-1] if flight["steps"] else steps[-1]
                x0, y0, z0 = previous["position"]
                x1, y1, z1 = state["position"]
                if z0 < far_lip <= z1:
                    fraction = (far_lip - z0) / (z1 - z0)
                    x = x0 + fraction * (x1 - x0)
                    y = y0 + fraction * (y1 - y0)
                    flight["cleared_gap"] |= goal_min["x"] <= x < goal_max["x"] + 1 and y >= top - 1e-6
                status = str(info["status"][slot])
                flight["steps"].append({**state, "status": status})
                if state["grounded"] or terminated[slot] or truncated[slot] or len(flight["steps"]) == CONTINUATION_TICKS:
                    flight["native_landing"] = status == "success"
                    active[slot] = False


def summarize(episodes, metrics):
    takeoffs = [e["takeoff"] for e in episodes if "takeoff" in e]
    flights = [e["continuation"] for e in episodes if "continuation" in e]
    count = len(episodes)
    outcomes = metrics["outcomes"]
    early_ticks = sum(e["pre_region_ticks"] for e in episodes)

    def mean(key):
        return np.mean([t[key] for t in takeoffs], axis=0).tolist() if takeoffs else None

    def spread(key):
        return np.percentile([t[key] for t in takeoffs], [0, 50, 100], axis=0).tolist() if takeoffs else None

    return {
        "metrics": metrics,
        "failure_rate": (count - len(takeoffs) - outcomes.get("truncated", 0)) / count,
        "timeout_rate": outcomes.get("truncated", 0) / count,
        "mean_takeoff_tick": mean("tick"),
        "mean_takeoff_position": mean("position"),
        "mean_forward_velocity": mean("forward_velocity"),
        "mean_distance_to_edge": mean("distance_to_edge"),
        "takeoff_position_min_median_max": spread("position"),
        "distance_to_edge_min_median_max": spread("distance_to_edge"),
        "pre_region_jump_input_rate": (
            sum(e["pre_region_jump_inputs"] for e in episodes) / early_ticks if early_ticks else None
        ),
        "pre_region_jumps_per_episode": sum(e["pre_region_jumps"] for e in episodes) / count,
        "episodes_with_pre_region_jump": sum(e["pre_region_jumps"] > 0 for e in episodes),
        "continuation": {
            "episodes": len(flights),
            "cleared_gap": sum(f["cleared_gap"] for f in flights),
            "native_landing": sum(f["native_landing"] for f in flights),
        },
    }


def write_tables(output, run, traces):
    with (output / "takeoff-positions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("controller", "slot", "tick", "x", "y", "z", "forward_velocity", "distance_to_edge"))
        for mode, episodes in traces.items():
            for slot, episode in enumerate(episodes):
                if "takeoff" in episode:
                    event = episode["takeoff"]
                    writer.writerow((mode, slot, event["tick"], *event["position"],
                                     event["forward_velocity"], event["distance_to_edge"]))
    with (output / "learning-curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("ticks", "training_episodes", "training_success_rate", "training_mean_return",
                         "greedy_success_rate", "sampled_success_rate", "greedy_mean_return", "sampled_mean_return"))
        for path in sorted((run / "metrics").glob("*.json")):
            record = TRAINER["read_json"](path)
            training = record["training"] or {}
            greedy, sampled = (record["evaluation"]["training"][mode] for mode in ("greedy", "sampled"))
            writer.writerow((record["step"], training.get("episodes"), training.get("success_rate"),
                             training.get("mean_return"), greedy["success_rate"], sampled["success_rate"],
                             greedy["mean_return"], sampled["mean_return"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approach-run", type=Path, default=TRAINER["ROOT"] / "experiments/m6a4-evidence")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    TRAINER["configure_runtime"]()
    config = TRAINER["read_json"](args.run / "config.json")
    approach = TRAINER["read_json"](args.approach_run / "config.json")
    if (config.get("task") != TASK or len(config["training_ids"]) != 1
            or approach != {**config, "task": APPROACH_TASK}):
        raise ValueError("expected matched M6a5 and M6a4 configurations on one training course")
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    hashes = TRAINER["resource_hashes"](resource_dir)
    for run in (args.run, args.approach_run):
        provenance = TRAINER["read_json"](run / "provenance.json")
        if (provenance["resource_sha256"] != hashes
                or provenance["action_version"] != config["action_version"]
                or provenance["observation_version"] != TRAINER["OBSERVATION_VERSION"]):
            raise ValueError(f"evaluation environment differs from {run}")
    step = config["total_timesteps"]
    source = TRAINER["checkpoint"](args.run, step)
    approach_source = TRAINER["checkpoint"](args.approach_run, step)
    recorded = TRAINER["read_json"](args.run / "metrics" / f"{step:09d}.json")["evaluation"]["training"]
    courses = TRAINER["load_courses"](config, TRAINER["ROOT"] / "target/release/parkour-benchmark")
    course_id = config["training_ids"][0]
    ids = [course_id] * config["eval_episodes_per_course"]["training"]
    resources = TRAINER["Resources"](resource_dir)
    seed = config["eval_seed"]
    traces, results = {}, {}
    with closing(TRAINER["make_batch"](ids, courses, config, resources)) as batch:
        runway = batch.runways[0].runway
        if not np.array_equal(runway.direction, [0, 1]):
            raise ValueError("continuation diagnostics require a straight +Z course")
        for name, path in (("ppo", source), ("m6a4", approach_source)):
            model = TRAINER["TimedPPO"].load(path, device="cpu")
            for mode in ("greedy", "sampled"):
                rows = []
                metrics = evaluate_policy(model, batch, ids, seed, mode == "greedy", trace_rows=rows)
                if name == "ppo" and metrics != recorded[mode]:
                    raise ValueError(f"{mode} evaluation differs from the training record")
                traces[f"{name}_{mode}"] = episode_traces(rows, runway)
                results[f"{name}_{mode}"] = metrics
        for name in ("random", "scripted"):
            rows = []
            rng = np.random.default_rng([seed, BASELINES["SPLITS"].index("training")])
            ticks = iter(range(config["episode"]["max_ticks"]))
            results[name] = evaluate(
                batch, ids, lambda obs: BASELINES["policy_actions"](name, next(ticks), len(obs), rng),
                seed, trace_rows=rows,
            )
            traces[name] = episode_traces(rows, runway)

    for mode, episodes in traces.items():
        continue_flights(episodes, courses[course_id], config, resources, seed)
        results[mode] = summarize(episodes, results[mode])

    args.output.mkdir(parents=True)
    TRAINER["write_json"](args.output / "evaluation.json", {
        "schema": 1, "course": course_id, "seed": seed, "step": step,
        "checkpoint_sha256": TRAINER["digest"](source), "m6a4_checkpoint_sha256": TRAINER["digest"](approach_source),
        "launch_depth": LAUNCH_DEPTH, "runway_edge_z": float(runway.spawn[1] + runway.length),
        "continuation_action": CONTROLS, "continuation_max_ticks": CONTINUATION_TICKS, "controllers": results,
    })
    with (args.output / "movement-traces.json.gz").open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as archive:
            archive.write((json.dumps(traces, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode())
    write_tables(args.output, args.run, traces)


if __name__ == "__main__":
    main()
