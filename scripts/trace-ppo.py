#!/usr/bin/env python3
"""Replay a saved PPO checkpoint on its single training course with movement traces."""

import argparse
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import runpy

# The trainer configures math library thread counts before importing NumPy or Torch.
SCRIPTS = Path(__file__).resolve().parent
TRAINER = runpy.run_path(str(SCRIPTS / "train-ppo.py"))

import numpy as np

from horizon_parkour.ppo import evaluate, evaluate_policy
from horizon_parkour.reward import Runway

STEP_COLUMNS = ["position", "grounded", "velocity_y", "action", "original_reward", "shaped_reward"]


def episode_traces(rows, runway, surface, gamma):
    initial, info = rows[0]
    episodes = [
        {"initial_position": pos.tolist(), "initial_grounded": bool(grounded), "steps": []}
        for pos, grounded in zip(info["position"], initial[:, 3])
    ]
    for actions, active, obs, reward, info in rows[1:]:
        original = info.get("original_reward", reward)
        for slot in np.flatnonzero(active):
            episodes[slot]["steps"].append([
                info["position"][slot].tolist(), bool(obs[slot, 3]), float(obs[slot, 1]),
                actions[slot].tolist(), float(original[slot]), float(reward[slot]),
            ])
    for episode, status in zip(episodes, rows[-1][-1]["status"]):
        steps = episode["steps"]
        positions = np.array([episode["initial_position"], *(step[0] for step in steps)])
        along = runway.along(positions)
        on_runway = np.array([tuple(cell) in surface for cell in np.floor(positions[:, [0, 2]]).astype(int)])
        edge = on_runway & (along >= runway.length - 1) & (along < runway.length)
        grounded = np.array([episode["initial_grounded"], *(step[1] for step in steps)])
        takeoffs = [
            positions[tick].tolist() for tick, step in enumerate(steps)
            if grounded[tick] and not step[1] and step[2] > 0 and step[3][2]
        ]
        delta = np.array([step[5] - step[4] for step in steps])
        episode.update({
            "status": str(status),
            "max_approach_progress": float(runway.progress(positions).max()),
            "max_along_blocks": float(along.max()),
            "reached_edge_region": bool(edge.any()),
            "reached_launch_plane": bool(along.max() >= runway.length),
            "takeoff_positions": takeoffs,
            "discounted_shaping_sum": float(delta @ (gamma ** np.arange(len(steps)))),
        })
    return episodes


def summarize(episodes, runway):
    count = len(episodes)
    positions = np.asarray([pos for e in episodes for pos in e["takeoff_positions"]]).reshape(-1, 3)
    ticks = sum(len(e["steps"]) for e in episodes)
    progress = [e["max_approach_progress"] for e in episodes]
    return {
        "fall_rate": sum(e["status"] == "fell" for e in episodes) / count,
        "timeout_rate": sum(e["status"] == "truncated" for e in episodes) / count,
        "edge_region_rate": sum(e["reached_edge_region"] for e in episodes) / count,
        "launch_plane_rate": sum(e["reached_launch_plane"] for e in episodes) / count,
        "max_approach_progress_min_median_max": np.percentile(progress, [0, 50, 100]).tolist(),
        "max_along_blocks_min_median_max": np.percentile(
            [e["max_along_blocks"] for e in episodes], [0, 50, 100],
        ).tolist(),
        "jump_input_rate": sum(step[3][2] for e in episodes for step in e["steps"]) / ticks,
        "takeoffs_per_episode": len(positions) / count,
        "takeoff_along_blocks_median": float(np.median(runway.along(positions))) if len(positions) else None,
        "max_abs_discounted_shaping_sum": max(abs(e["discounted_shaping_sum"]) for e in episodes),
        "max_abs_shaping_reward": max(abs(step[5] - step[4]) for e in episodes for step in e["steps"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path, help="gzip-compressed JSON")
    parser.add_argument("--fixed-baselines", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    TRAINER["configure_runtime"]()
    config = TRAINER["read_json"](args.run / "config.json")
    if len(config["training_ids"]) != 1:
        parser.error("expected a single training course")
    if args.fixed_baselines and config.get("approach_reward_scale", 0) != 0:
        parser.error("use the unshaped run for matched fixed baselines")

    source = TRAINER["checkpoint"](args.run, args.step)
    provenance = TRAINER["read_json"](args.run / "provenance.json")
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    if TRAINER["resource_hashes"](resource_dir) != provenance["resource_sha256"]:
        raise ValueError("trace environment uses a different resource bundle")
    root = TRAINER["ROOT"]
    courses = TRAINER["load_courses"](config, root / "target/release/parkour-benchmark")
    course_id = config["training_ids"][0]
    definition = courses[course_id]
    runway = Runway.from_course(definition)
    course = json.loads(definition)
    floor_y = course["spawn"]["position"][1] - 1
    surface = {(p["x"], p["z"]) for p in (b["position"] for b in course["blocks"]) if p["y"] == floor_y}
    ids = [course_id] * config["eval_episodes_per_course"]["training"]
    resources = TRAINER["Resources"](resource_dir)
    model = TRAINER["TimedPPO"].load(source, device="cpu")
    expected = TRAINER["read_json"](args.run / "metrics" / f"{args.step:09d}.json")["evaluation"]["training"]
    matched = TRAINER["read_json"](root / "docs/m6a2-results.json")["matched_baselines"]["training"]
    seed = config["eval_seed"]
    gamma = config["ppo"]["gamma"]
    modes = ("greedy", "sampled")
    if args.fixed_baselines:
        fixed = runpy.run_path(str(SCRIPTS / "evaluate-baselines.py"))
        modes += fixed["POLICIES"]

    result = {}
    with closing(TRAINER["make_batch"](ids, courses, config, resources, track_position=True)) as batch:
        for mode in modes:
            rows = []
            if mode in expected:
                report = evaluate_policy(model, batch, ids, seed, mode == "greedy", trace_rows=rows)
                if report != expected[mode]:
                    raise ValueError(f"{mode} evaluation differs from the saved metrics")
            else:
                rng = np.random.default_rng([seed, fixed["SPLITS"].index("training")])
                ticks = iter(range(config["episode"]["max_ticks"]))

                def predict(obs):
                    return fixed["policy_actions"](mode, next(ticks), len(obs), rng)

                report = evaluate(batch, ids, predict, seed, trace_rows=rows)
                if any(report[key] != value for key, value in matched[mode].items()):
                    raise ValueError(f"{mode} evaluation differs from the published fixed baseline")
            episodes = episode_traces(rows, runway, surface, gamma)
            diagnostics = summarize(episodes, runway)
            if diagnostics["max_abs_discounted_shaping_sum"] > 1e-12:
                raise ValueError(f"{mode} has nonzero discounted shaping over a complete episode")
            result[mode] = {"report": report, "diagnostics": diagnostics, "episodes": episodes}

    payload = {
        "step": args.step, "checkpoint_sha256": TRAINER["digest"](source),
        "course_id": course_id, "step_columns": STEP_COLUMNS,
        "spawn_xz": runway.spawn.tolist(), "launch_direction_xz": runway.direction.tolist(),
        "runway_length": runway.length, "modes": result,
    }
    with args.output.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as archive:
        archive.write((json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
