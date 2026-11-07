#!/usr/bin/env python3
"""Evaluate the two frozen parkour checkpoints on validation and the original spawn."""

import argparse
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import runpy

# Reuse the landing evaluator's runtime, checkpoint validation, and native telemetry.
LANDING = runpy.run_path(str(Path(__file__).with_name("evaluate-landing.py")))
TRAINER = LANDING["TRAINER"]

import numpy as np
import torch

from horizon_parkour import ACTION_SIZES, OBSERVATION_WIDTH, ParkourBatch, Resources
from horizon_parkour.ppo import LANDING_TASK, evaluate_policy
from horizon_parkour.takeoff import LAUNCH_DEPTH

VALIDATION_SHA256 = "f808f0173e670b948d23c78fb12ce46d3c2da0a695a6a2698a35e8cb60bf8c1b"
CHECKPOINTS = {"m6a5": 131072, "m6a6": 262144}
WORLD_SEED = 20261107
ACTION_SEEDS = tuple(range(20261107, 20261115))
# Each intervention changes one spawn field. Coordinates are world X and Z.
SPAWNS = {
    "control": (0, 0, 0),
    "x-0.2": (-0.2, 0, 0), "x+0.2": (0.2, 0, 0),
    "z-0.2": (0, -0.2, 0), "z+0.2": (0, 0.2, 0),
    "yaw-10": (0, 0, -10), "yaw+10": (0, 0, 10),
}
HORIZON_FOOT_HALF_WIDTH = 0.3


def validation_cases(frozen):
    lines = (frozen / "manifest.jsonl").read_bytes().splitlines(keepends=True)
    validation = [line for line in lines if json.loads(line)["split"] == "validation"]
    if len(validation) != 20 or TRAINER["sha256"](b"".join(validation)).hexdigest() != VALIDATION_SHA256:
        raise ValueError("expected the original 20 frozen validation courses")
    return [json.loads(line)["case"] for line in validation]


def witness_audit(frozen, cases, courses, max_ticks):
    # Inspect saved controls only. The evaluator never replays or projects witness actions.
    ids = {case["id"] for case in cases}
    records = {}
    with (frozen / "witnesses.jsonl").open() as stream:
        for line in stream:
            witness = json.loads(line)
            course_id = witness["id"]
            if course_id not in ids:
                continue
            actions = witness["actions"]
            yaw = json.loads(courses[course_id])["spawn"]["yaw"]
            changes = []
            for tick, action in enumerate(actions, 1):
                if action["yaw"] is not None and action["yaw"] != yaw:
                    yaw = action["yaw"]
                    changes.append([tick, yaw])
            records[course_id] = {
                "heading_changes": changes,
                "jump_inputs": [i for i, a in enumerate(actions, 1) if a["jump"]],
                "sprint_jump_inputs": [i for i, a in enumerate(actions, 1) if a["jump"] and a["sprint"]],
                "uses_strafe": any(a["left"] or a["right"] for a in actions),
                "uses_sneak": any(a["sneak"] for a in actions),
                "ticks": len(actions),
            }
    if records.keys() != ids:
        raise ValueError("missing validation witnesses")
    for record in records.values():
        record["representable"] = not (
            record["heading_changes"] or record["uses_sneak"] or record["ticks"] > max_ticks
        )
    return records


def perturb(definition, dx, dz, dyaw):
    course = json.loads(definition)
    spawn = course["spawn"]
    x, y, z = spawn["position"]
    x, z = x + dx, z + dz
    spawn["position"] = [x, y, z]
    spawn["yaw"] += dyaw
    # All variants fit the standing footprint inside one supporting full block.
    # The native constructor checks body clearance and uses its ordinary pre-tick state.
    bx, bz = int(np.floor(x)), int(np.floor(z))
    if not (bx <= x - HORIZON_FOOT_HALF_WIDTH <= x + HORIZON_FOOT_HALF_WIDTH <= bx + 1
            and bz <= z - HORIZON_FOOT_HALF_WIDTH <= z + HORIZON_FOOT_HALF_WIDTH <= bz + 1
            and any(b["position"] == {"x": bx, "y": y - 1, "z": bz} for b in course["blocks"])):
        raise ValueError("perturbation must place the feet fully over the runway")
    return json.dumps(course)


def diagnostics(frames, definition):
    course = json.loads(definition)
    _, top, z_spawn = course["spawn"]["position"]
    goal = course["goal"]
    x_min, x_max = goal["min"]["x"], goal["max"]["x"] + 1
    far_lip = goal["min"]["z"]
    runway = [b["position"] for b in course["blocks"] if b["position"]["z"] < far_lip]
    start_x_min = min(p["x"] for p in runway)
    start_x_max = max(p["x"] for p in runway) + 1
    near_lip = max(p["z"] for p in runway) + 1
    launch_start = max(z_spawn, near_lip - LAUNCH_DEPTH)

    def on_runway(frame):
        x, y, z = frame["position"]
        return (frame["grounded"] and abs(y - top) <= 1e-6
                and start_x_min <= x < start_x_max and 0 <= z < near_lip)

    grounded_frames = [frame for frame in frames if on_runway(frame)]
    approach_frames = [frame for frame in frames
                       if start_x_min <= frame["position"][0] < start_x_max
                       and 0 <= frame["position"][2] < near_lip and frame["position"][1] >= top - 1e-6]
    max_grounded = max([0.0, *(f["position"][2] - z_spawn for f in grounded_frames)])
    takeoffs, crossings = [], []
    for before, after in zip(frames, frames[1:]):
        x0, y0, z0 = before["position"]
        x1, y1, z1 = after["position"]
        vx, vy, vz = after["velocity"]
        if before["grounded"] and after["jumped"] and not after["grounded"] and y1 > y0 and vy > 0:
            takeoffs.append({
                "tick": after["tick"], "position": before["position"],
                "distance_to_near_lip": near_lip - z0, "forward_velocity": vz, "lateral_velocity": vx,
                "early": z0 < launch_start, "feet_center_on_runway": on_runway(before),
                "valid": on_runway(before) and launch_start <= z0 and z1 > z0 and vz > 0,
                "action": after["action"],
            })
        if z0 < far_lip <= z1:
            fraction = (far_lip - z0) / (z1 - z0)
            x, y = x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)
            crossings.append({"tick": after["tick"], "x": x, "y": y,
                              "inside_goal_x": x_min <= x < x_max, "at_height": y >= top - 1e-6})

    final = frames[-1]
    status = final["status"]
    last_ground = next((f for f in reversed(frames) if f["grounded"]), None)
    departure = None
    max_forward_at_height = None
    if last_ground and last_ground["tick"] < final["tick"]:
        departure = frames[last_ground["tick"] + 1]
        excursion = frames[last_ground["tick"]:]
        # Include the interpolated point at which the feet descend through the platform top.
        high_z = [f["position"][2] for f in excursion if f["position"][1] >= top - 1e-6]
        for before, after in zip(excursion, excursion[1:]):
            _, y0, z0 = before["position"]
            _, y1, z1 = after["position"]
            if y1 < top <= y0:
                high_z.append(z0 + (top - y0) / (y1 - y0) * (z1 - z0))
        max_forward_at_height = max(high_z, default=None)
    return {
        "native_landing": status == "success", "outcome": status, "end_tick": final["tick"],
        "end_position": final["position"], "end_velocity": final["velocity"],
        "valid_takeoff": any(t["valid"] for t in takeoffs), "takeoffs": takeoffs,
        "reached_launch_region": any(f["position"][2] >= launch_start for f in grounded_frames),
        "gap_clearance": any(c["inside_goal_x"] and c["at_height"] for c in crossings),
        "far_lip_reached_at_height": any(c["at_height"] for c in crossings),
        "far_lip_crossings": crossings,
        "max_approach_blocks": max([0.0, *(f["position"][2] - z_spawn for f in approach_frames)]),
        "max_grounded_approach_blocks": max_grounded,
        "max_grounded_approach_fraction": max_grounded / (near_lip - z_spawn),
        "last_ground_contact": last_ground,
        "last_departure": departure,
        "last_excursion_shortfall_at_height": (
            far_lip - max_forward_at_height if max_forward_at_height is not None else None
        ),
    }


def classify_failure(record):
    """Assign the first trajectory signature that explains a failed native landing."""
    if record["native_landing"]:
        return None
    if record["gap_clearance"]:
        return "clearance_without_landing"
    if record["far_lip_reached_at_height"]:
        return "incorrect_lateral_movement"
    if record["outcome"] == "truncated":
        return "timeout"
    if record["outcome"] != "fell":
        return "unresolved"
    if not record["valid_takeoff"] and record["max_grounded_approach_fraction"] < 0.25:
        return "no_meaningful_grounded_approach"
    departure = record["last_departure"]
    if departure is None:
        return "unresolved"
    launch = next((t for t in record["takeoffs"] if t["tick"] == departure["tick"]), None)
    if launch is None:
        return "departure_without_native_jump"
    if launch["early"]:
        return "incorrect_launch_timing"
    if record["last_excursion_shortfall_at_height"] > 0:
        return "insufficient_forward_reach"
    return "unresolved"


def policy_state_digest(model):
    digest = TRAINER["sha256"]()
    for name, value in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate_course(model, resources, episode, course_id, definition, suite, variant):
    with closing(ParkourBatch(
        [definition], resources=resources, action_version=1,
        track_position=True, track_movement=True, **episode,
    )) as batch:
        for mode, seed in [("greedy", ACTION_SEEDS[0]), *(("sampled", s) for s in ACTION_SEEDS)]:
            rows = []
            # The existing policy evaluator forks the Torch RNG and applies predict output
            # directly. The one-slot batch makes the sample stream independent of other courses.
            metrics = evaluate_policy(
                model, batch, [course_id], seed, mode == "greedy", world_seed=WORLD_SEED, trace_rows=rows,
            )
            initial, info = rows[0]
            frames = [LANDING["frame"](initial, info, 0)]
            for actions, _, obs, rewards, step_info in rows[1:]:
                frames.append({**LANDING["frame"](obs, step_info, 0),
                               "action": actions[0].tolist(), "reward": float(rewards[0])})
            if mode == "greedy":
                reference_initial = initial
            elif not np.array_equal(initial, reference_initial):
                raise ValueError("initial observation changed across action seeds")
            if suite == "training_spawn" and not any(
                f["grounded"] and f["position"][1] == frames[0]["position"][1] for f in frames[1:3]
            ):
                raise ValueError("expected native ground contact at the spawn surface by tick 2")
            identity = {"suite": suite, "variant": variant, "course": course_id,
                        "mode": mode, "action_seed": seed if mode == "sampled" else None}
            yield identity, metrics["trace_sha256"], frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new evidence directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    TRAINER["configure_runtime"]()
    root, frozen = TRAINER["ROOT"], TRAINER["FROZEN"]
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    resources = Resources(resource_dir)
    cases = validation_cases(frozen)
    validation_ids = [case["id"] for case in cases]
    runs = {name: root / "experiments" / f"{name}-evidence" for name in CHECKPOINTS}
    configs = {name: TRAINER["read_json"](run / "config.json") for name, run in runs.items()}
    config = configs["m6a6"]
    for prior in configs.values():
        if any(prior[key] != config[key] for key in ("action_version", "episode", "training_ids")):
            raise ValueError("checkpoints must share the evaluation environment")
    if config["action_version"] != 1 or len(config["training_ids"]) != 1:
        raise ValueError("expected the archived single-course v1 checkpoints")
    training_id, = config["training_ids"]
    courses = TRAINER["load_courses"](
        {**config, "validation_ids": validation_ids}, root / "target/release/parkour-benchmark",
    )
    audit = witness_audit(frozen, cases, courses, config["episode"]["max_ticks"])
    resource_hashes = TRAINER["resource_hashes"](resource_dir)
    metadata = {
        "schema": 1, "task": LANDING_TASK, "observation_version": TRAINER["OBSERVATION_VERSION"],
        "action_version": 1, "episode": config["episode"], "benchmark": frozen.name,
        "manifest_sha256": TRAINER["MANIFEST_SHA256"], "validation_sha256": VALIDATION_SHA256,
        "horizon_revision": TRAINER["HORIZON"], "resource_sha256": resource_hashes,
        "validation_cases": cases, "validation_witness_audit": audit, "training_course": training_id,
        "training_spawn_offsets_x_z_yaw": SPAWNS, "world_seed": WORLD_SEED,
        "action_seeds": ACTION_SEEDS, "forward_axis": "+Z", "lateral_axis": "+X", "checkpoints": {},
    }
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8", newline="\n") as summaries, \
         (args.output / "trajectories.jsonl.gz").open("xb") as stream, \
         gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as traces:
        for name, step in CHECKPOINTS.items():
            run = runs[name]
            provenance = TRAINER["read_json"](run / "provenance.json")
            for key in ("observation_version", "action_version", "manifest_sha256",
                        "horizon_revision", "resource_sha256"):
                if provenance[key] != metadata[key]:
                    raise ValueError(f"{name} evaluation environment mismatch: {key}")
            source = TRAINER["checkpoint"](run, step)
            model = TRAINER["TimedPPO"].load(source, device="cpu")
            if (model.get_env() is not None or model.num_timesteps != step
                    or model.observation_space.shape != (OBSERVATION_WIDTH,)
                    or tuple(model.action_space.nvec) != ACTION_SIZES):
                raise ValueError(f"{name} checkpoint has incompatible spaces or state")
            state = policy_state_digest(model)
            rng = torch.random.get_rng_state()
            layouts = [("validation", "original", course_id, courses[course_id]) for course_id in validation_ids]
            if name == "m6a6":
                layouts.extend(("training_spawn", variant, training_id, perturb(courses[training_id], *offset))
                               for variant, offset in SPAWNS.items())
            with torch.inference_mode():
                for suite, variant, course_id, definition in layouts:
                    for identity, trace_digest, frames in evaluate_course(
                        model, resources, config["episode"], course_id, definition, suite, variant,
                    ):
                        key = {"checkpoint": name, **identity}
                        record = {**key, "trace_sha256": trace_digest, **diagnostics(frames, definition)}
                        record["failure"] = classify_failure(record)
                        summaries.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                        traces.write((json.dumps({**key, "frames": frames}, separators=(",", ":"),
                                                allow_nan=False) + "\n").encode())
            if policy_state_digest(model) != state or model.num_timesteps != step:
                raise RuntimeError(f"{name} policy state changed during inference")
            if not torch.equal(torch.random.get_rng_state(), rng):
                raise RuntimeError(f"{name} evaluation changed the caller's Torch RNG")
            metadata["checkpoints"][name] = {
                "step": step, "file_sha256": TRAINER["digest"](source), "policy_state_sha256": state,
                "project_commit": provenance["project_commit"],
            }
    TRAINER["write_json"](args.output / "protocol.json", metadata)


if __name__ == "__main__":
    main()
