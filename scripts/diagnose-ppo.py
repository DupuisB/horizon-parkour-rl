#!/usr/bin/env python3
"""Measure controls, policy probabilities and actual movement on the training course."""

import argparse
from collections import Counter
from contextlib import closing
import gzip
from itertools import count, groupby, product
import json
import os
from pathlib import Path
import runpy

TRACE = runpy.run_path(str(Path(__file__).with_name("trace-ppo.py")))
TRAINER = TRACE["TRAINER"]
FIXED = runpy.run_path(str(Path(__file__).with_name("evaluate-baselines.py")))

import numpy as np
import torch

from horizon_parkour import ACTION_SIZES
from horizon_parkour.approach import TASK, THRESHOLDS
from horizon_parkour.ppo import evaluate
from horizon_parkour.reward import Runway


JOINT = np.array(list(product(*(range(size) for size in ACTION_SIZES))))


class PolicyProbe:
    """Record categorical probabilities without consuming the action RNG."""

    def __init__(self, model, *, greedy):
        self.model = model
        self.greedy = greedy
        self.joint = []
        self.entropy = []

    def __call__(self, obs):
        with torch.no_grad():
            policy = self.model.policy
            distribution = policy.get_distribution(policy.obs_to_tensor(obs)[0])
            probabilities = [head.probs.cpu().numpy() for head in distribution.distribution]
            self.joint.append(np.prod([p[:, JOINT[:, i]] for i, p in enumerate(probabilities)], axis=0))
            self.entropy.append(distribution.entropy().cpu().numpy())
        return self.model.predict(obs, deterministic=self.greedy)[0]

    def report(self):
        joint = np.concatenate(self.joint)
        return {
            "mean_joint_probabilities": joint.mean(axis=0, dtype=np.float64).tolist(),
            "spawn_joint_probabilities": self.joint[0].mean(axis=0, dtype=np.float64).tolist(),
            "mean_entropy_nats": float(np.concatenate(self.entropy).mean(dtype=np.float64)),
            "spawn_entropy_nats": float(self.entropy[0].mean(dtype=np.float64)),
        }


def quantiles(values):
    return np.percentile(values, [0, 50, 100]).tolist()


def movement(rows, runway):
    joint_counts = Counter()
    streaks = Counter()
    longest = []
    grounded_ticks = []
    forward_motion = moving = 0
    final_displacement = []
    peak_displacement = []
    projected = []
    channels = []
    for slot, initial in enumerate(rows[0][1]["position"]):
        position = [initial]
        actions = []
        observations = [rows[0][0][slot]]
        for action, active, obs, _, info in rows[1:]:
            if not active[slot]:
                break
            actions.append(action[slot])
            observations.append(obs[slot])
            position.append(info["position"][slot])
        actions = np.array(actions)
        observations = np.array(observations)
        channels.append(observations[:, :16])
        joint_counts.update(map(tuple, actions))
        lengths = [sum(1 for _ in group) for held, group in groupby(actions[:, 0] == 1) if held]
        streaks.update(lengths)
        longest.append(max(lengths, default=0))
        grounded_ticks.append(int(observations[1:, 3].sum()))
        position = np.array(position)
        displacement = np.linalg.norm(position[:, [0, 2]] - initial[[0, 2]], axis=1)
        along = runway.along(position)
        forward_motion += int(np.count_nonzero(np.diff(along) > 1e-6))
        moving += int(np.count_nonzero(np.linalg.norm(np.diff(position[:, [0, 2]], axis=0), axis=1) > 1e-6))
        final_displacement.append(displacement[-1])
        peak_displacement.append(displacement.max())
        projected.append(along.max())

    counts = np.array([joint_counts[tuple(action)] for action in JOINT])
    ticks = int(counts.sum())
    channels = np.concatenate(channels)
    return {
        "ticks": ticks,
        "joint_action_counts": counts.tolist(),
        "forward_input_rate": float(counts[JOINT[:, 0] == 1].sum() / ticks),
        "horizontal_neutral_input_rate": float(counts[(JOINT[:, :2] == 0).all(axis=1)].sum() / ticks),
        "jump_input_rate": float(counts[JOINT[:, 2] == 1].sum() / ticks),
        "sprint_input_rate": float(counts[JOINT[:, 3] == 1].sum() / ticks),
        "forward_streak_histogram": dict(streaks),
        "longest_forward_streak_min_median_max": quantiles(longest),
        "positive_forward_motion_rate": forward_motion / ticks,
        "horizontal_motion_rate": moving / ticks,
        "grounded_rate": sum(grounded_ticks) / ticks,
        "final_horizontal_displacement_blocks_min_median_max": quantiles(final_displacement),
        "peak_horizontal_displacement_blocks_min_median_max": quantiles(peak_displacement),
        "peak_runway_progress_min_median_max": quantiles(np.clip(np.array(projected) / runway.length, 0, 1)),
        "peak_projected_blocks_min_median_max": quantiles(projected),
        "scalar_observation_min": channels.min(axis=0).tolist(),
        "scalar_observation_max": channels.max(axis=0).tolist(),
    }


def fixed_controller(mode, seed):
    rng = np.random.default_rng([seed, FIXED["SPLITS"].index("training")])
    ticks = count()
    if mode == "walk":
        return lambda obs: np.tile([1, 0, 0, 0], (len(obs), 1))
    return lambda obs: FIXED["policy_actions"](mode, next(ticks), len(obs), rng)


def run(batch, ids, controller, seed):
    rows = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        report = evaluate(batch, ids, controller, seed, trace_rows=rows)
    return report, rows


def check_walk(rows, definition):
    course = json.loads(definition)
    pos = np.array([rows[0][1]["position"][0], *(row[-1]["position"][0] for row in rows[1:])])
    obs = np.array([rows[0][0][0], *(row[2][0] for row in rows[1:])])
    goal = course["goal"]
    center = (goal["min"]["z"] + goal["max"]["z"] + 1) / 2
    np.testing.assert_allclose(obs[:, 9], (center - pos[:, 2]) / 16, atol=1e-7)
    np.testing.assert_allclose(obs[:, 14], pos[:, 2] % 1, atol=1e-7)
    at_edge = np.flatnonzero((pos[:, 2] >= 3) & (pos[:, 2] < 4) & (obs[:, 3] == 1))
    if not at_edge.size or not (np.diff(pos[:at_edge[0] + 1, 2]) > 0).all():
        raise ValueError("holding forward did not sustain motion to the grounded runway edge")
    tick = int(at_edge[0])
    if obs[0, 2] != 0 or not (obs[1:tick + 1, 2] > 0).all():
        raise ValueError("observed longitudinal velocity disagrees with sustained runway motion")
    return {
        "first_grounded_edge_tick": tick,
        "spawn_and_edge_position": pos[[0, tick]].tolist(),
        "spawn_and_edge_scalar_observation": obs[[0, tick], :16].tolist(),
    }


def archived_run(source, resources, resource_dir):
    config = TRAINER["read_json"](source / "config.json")
    provenance = TRAINER["read_json"](source / "provenance.json")
    if TRAINER["resource_hashes"](resource_dir) != provenance["resource_sha256"]:
        raise ValueError("diagnosis requires the archived resource bundle")
    checkpoint = TRAINER["checkpoint"](source, 131072)
    courses = TRAINER["load_courses"](config, TRAINER["ROOT"] / "target/release/parkour-benchmark")
    course_id, = config["training_ids"]
    ids = [course_id] * config["eval_episodes_per_course"]["training"]
    definition = courses[course_id]
    runway = Runway.from_course(definition)
    seed = config["eval_seed"]
    model = TRAINER["TimedPPO"].load(checkpoint, device="cpu")
    with gzip.open(source / "approach-traces.json.gz", "rt") as stream:
        archived = json.load(stream)["modes"]
    diagnostics = {}
    with closing(TRAINER["make_batch"](ids, courses, config, resources, track_position=True)) as batch:
        for mode in (*archived, *(("walk",) if "random" in archived else ())):
            probe = mode in ("greedy", "sampled")
            controller = PolicyProbe(model, greedy=mode == "greedy") if probe else fixed_controller(mode, seed)
            report, rows = run(batch, ids, controller, seed)
            if mode in archived and report != archived[mode]["report"]:
                raise ValueError(f"{source.name} {mode} does not match its archived rollout")
            result = {"rollout": report, **movement(rows, runway)}
            if probe:
                result.update(controller.report())
            if mode == "walk":
                result["observation_check"] = check_walk(rows, definition)
            diagnostics[mode] = result
    return {"checkpoint_sha256": TRAINER["digest"](checkpoint), "modes": diagnostics}


def task_rollouts(config, resources, resource_dir, source=None):
    if config.get("task") != TASK:
        raise ValueError(f"expected {TASK}")
    course_id, = config["training_ids"]
    seed = config["eval_seed"]
    courses = TRAINER["load_courses"](config, TRAINER["ROOT"] / "target/release/parkour-benchmark")
    ids = [course_id] * config["eval_episodes_per_course"]["training"]
    runway = Runway.from_course(courses[course_id])
    report = {
        "course_id": course_id, "eval_seed": seed, "joint_action_order": JOINT.tolist(),
        "milestone_thresholds": THRESHOLDS.tolist(), "approach": {},
    }
    model = None
    if source:
        step = config["total_timesteps"]
        provenance = TRAINER["read_json"](source / "provenance.json")
        if provenance["resource_sha256"] != TRAINER["resource_hashes"](resource_dir):
            raise ValueError("evaluation requires the recorded resource bundle")
        checkpoint = TRAINER["checkpoint"](source, step)
        model = TRAINER["TimedPPO"].load(checkpoint, device="cpu")
        expected = TRAINER["read_json"](source / "metrics" / f"{step:09d}.json")["evaluation"]["training"]
        report.update({"step": step, "checkpoint_sha256": TRAINER["digest"](checkpoint)})

    def assess(batch, mode):
        probe = PolicyProbe(model, greedy=mode == "greedy") if model else None
        metrics, rows = run(batch, ids, probe or fixed_controller(mode, seed), seed)
        summary = {"rollout": metrics, **movement(rows, runway)}
        if probe:
            summary.update(probe.report())
        if "approach_milestones" in rows[-1][-1]:
            summary["milestone_rates"] = rows[-1][-1]["approach_milestones"].mean(axis=0).tolist()
        summary["fall_rate"] = metrics["outcomes"].get("fell", 0) / len(ids)
        summary["timeout_rate"] = metrics["outcomes"].get("truncated", 0) / len(ids)
        return summary, rows

    traces = {}
    with closing(TRAINER["make_batch"](ids, courses, config, resources)) as batch:
        geometry = batch.runways[0]
        report["runway_length_blocks"] = runway.length
        report["target_start_blocks_from_spawn"] = geometry.goal_start
        for mode in ("greedy", "sampled") if model else ("inactive", "random", "walk"):
            summary, rows = assess(batch, mode)
            if model and summary["rollout"] != expected[mode]:
                raise ValueError(f"{mode} approach replay differs from saved metrics")
            report["approach"][mode] = summary
            if model:
                traces[f"approach_{mode}"] = trace_rows(rows)
        if not model and (report["approach"]["walk"]["rollout"]["success_rate"] != 1.0
                          or report["approach"]["inactive"]["rollout"]["success_rate"] != 0.0):
            raise ValueError("approach task failed its walk or inactivity gate")
    if model:
        native = {**config, "task": "parkour_landing_v1"}
        report["native_landing"] = {}
        with closing(TRAINER["make_batch"](ids, courses, native, resources, track_position=True)) as batch:
            for mode in ("greedy", "sampled"):
                summary, rows = assess(batch, mode)
                report["native_landing"][mode] = summary
                traces[f"native_landing_{mode}"] = trace_rows(rows)
    return report, traces


def trace_rows(rows):
    """Store reset feet and per-tick actions, state and reward in episode order."""
    initial, info = rows[0]
    episodes = [
        {"initial_position": pos.tolist(), "initial_scalars": obs[:16].tolist(), "steps": []}
        for pos, obs in zip(info["position"], initial)
    ]
    for actions, active, obs, reward, info in rows[1:]:
        for slot in np.flatnonzero(active):
            episodes[slot]["steps"].append([
                actions[slot].tolist(), info["position"][slot].tolist(), obs[slot, :16].tolist(),
                float(reward[slot]), str(info["status"][slot]),
            ])
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--config", type=Path, help="measure approach baselines before training")
    modes.add_argument("--run", type=Path, help="evaluate a final approach checkpoint")
    parser.add_argument("--traces", type=Path, help="gzip JSON trace output, required with --run")
    args = parser.parse_args()
    if bool(args.run) != bool(args.traces):
        parser.error("--run and --traces are required together")
    for path in (args.output, args.traces):
        if path is not None and path.exists():
            raise FileExistsError(path)
    TRAINER["configure_runtime"]()
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    resources = TRAINER["Resources"](resource_dir)
    if args.run or args.config:
        config = TRAINER["read_json"](args.config or args.run / "config.json")
        report, traces = task_rollouts(config, resources, resource_dir, source=args.run)
        if args.traces:
            payload = {
                "step_columns": ["action", "position", "scalar_observation", "reward", "status"],
                "checkpoint_sha256": report["checkpoint_sha256"], "modes": traces,
            }
            with args.traces.open("xb") as stream, gzip.GzipFile(
                filename="", fileobj=stream, mode="wb", mtime=0,
            ) as archive:
                archive.write((json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n").encode())
        TRAINER["write_json"](args.output, report)
        return
    evidence = TRAINER["ROOT"] / "experiments/m6a3-evidence"
    TRAINER["write_json"](args.output, {
        "joint_action_order": JOINT.tolist(),
        "runs": {name: archived_run(evidence / name, resources, resource_dir) for name in ("m6a2", "m6a3")},
    })


if __name__ == "__main__":
    main()
