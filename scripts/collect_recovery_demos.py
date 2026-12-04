"""Collect and verify perturbed-spawn recovery demonstrations using Horizon physics."""

import argparse
from contextlib import ExitStack, closing
import ctypes
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from best_recording import validate_recording
from horizon_parkour import Resources
from horizon_parkour.ppo import TimedPPO, configure_runtime
from horizon_parkour.staged import StagedBatch
from overnight_report import write_bytes, write_json
from physics_provenance import load_snapshot, physics_snapshot
from spawn_stress import POSES
from staged_training import PROJECT, log


YAW_DELTAS = (-15.0, -6.0, -2.0, 0.0, 2.0, 6.0, 15.0)
EVAL_POSES = frozenset(POSES)
PREP_PENALTY = {"none": 0.0, "wait": 0.08, "walk": 0.10, "strafe_in": 0.14, "crouch": 0.22, "back": 0.30}


def wrap_yaw(yaw):
    """Wrap yaw in degrees into [-180, 180)."""
    return (yaw + 180.0) % 360.0 - 180.0


def aim_yaw_to(x, z, tx, tz):
    """Compute Minecraft yaw in degrees pointing from (x, z) toward (tx, tz)."""
    return math.degrees(math.atan2(-(tx - x), tz - z))


def best_heading(cur_yaw, target_yaw):
    """Choose the Action-v7 yaw impulse index minimizing wrapped angular error."""
    errors = [abs(wrap_yaw(wrap_yaw(cur_yaw + delta) - target_yaw)) for delta in YAW_DELTAS]
    return int(np.argmin(errors))


def build_pose_bank(tier):
    """Build deterministic training spawn perturbations disjoint from EVAL_POSES."""
    quick = [
        (0.0, 0.0, -36.0), (0.0, 0.0, 36.0),
        (0.0, 0.0, -18.0), (0.0, 0.0, 18.0),
        (-0.26, 0.0, 0.0), (0.26, 0.0, 0.0),
        (0.0, -0.22, 0.0), (0.0, 0.22, 0.0),
        (-0.26, -0.22, -24.0), (0.26, -0.22, 24.0),
        (-0.26, 0.22, 24.0), (0.26, 0.22, -24.0),
        (-0.14, -0.11, -11.0), (0.14, 0.11, 11.0),
        (-0.14, 0.22, -32.0), (0.14, 0.22, 32.0),
    ]
    if tier == "quick":
        poses = quick
    else:
        poses = []
        # 1D pure-yaw sweep bracketing eval +/-7, +/-15, +/-30
        for yaw in (-36.0, -24.0, -18.0, -11.0, -5.0, 5.0, 11.0, 18.0, 24.0, 36.0):
            poses.append((0.0, 0.0, yaw))
        # 1D pure-dx and pure-dz sweeps bracketing eval +/-0.22 and +/-0.16
        for dx in (-0.26, -0.14, 0.14, 0.26):
            poses.append((dx, 0.0, 0.0))
        for dz in (-0.22, -0.11, 0.11, 0.22):
            poses.append((0.0, dz, 0.0))
        # 2D (dx, dz, 0) outer & inner corners
        for dx, dz in product((-0.26, 0.26), (-0.22, 0.22)):
            poses.append((dx, dz, 0.0))
        for dx, dz in product((-0.14, 0.14), (-0.11, 0.11)):
            poses.append((dx, dz, 0.0))
        # 2D (dx, 0, yaw) and (0, dz, yaw) combinations
        for dx, yaw in product((-0.26, 0.26), (-24.0, 24.0)):
            poses.append((dx, 0.0, yaw))
        for dz, yaw in product((-0.22, 0.22), (-18.0, 18.0)):
            poses.append((0.0, dz, yaw))
        # 3D outer corners (8) and inner corners (8)
        for dx, dz, yaw in product((-0.26, 0.26), (-0.22, 0.22), (-24.0, 24.0)):
            poses.append((dx, dz, yaw))
        for dx, dz, yaw in product((-0.14, 0.14), (-0.11, 0.11), (-11.0, 11.0)):
            poses.append((dx, dz, yaw))
        # 3D cross-terms and high-yaw + offset poses (8)
        poses.extend([
            (-0.26, 0.11, -18.0), (0.26, 0.11, 18.0),
            (-0.26, -0.11, 18.0), (0.26, -0.11, -18.0),
            (-0.14, 0.22, -32.0), (0.14, 0.22, 32.0),
            (-0.18, -0.18, -28.0), (0.18, 0.18, 28.0),
        ])
    for pose in poses:
        if pose in EVAL_POSES:
            raise ValueError(f"training pose overlaps baseline evaluation grid: {pose}")
    if len(poses) != len(set(poses)):
        raise ValueError("duplicate pose in training bank")
    return poses


def perturb_course(base, dx, dz, turn):
    """Return a deep copy of base with perturbed spawn and canonical course ID."""
    course = json.loads(json.dumps(base))
    course["spawn"]["position"][0] += dx
    course["spawn"]["position"][2] += dz
    raw_yaw = wrap_yaw(course["spawn"]["yaw"] + turn)
    c_yaw = ctypes.c_float(raw_yaw).value
    course["spawn"]["yaw"] = -180.0 if c_yaw == 180.0 else float(c_yaw)
    return course


def evaluate_baseline(model, course_str, shared, resources, seed, samples=12):
    """Evaluate baseline checkpoint (1 greedy + sampled) without recovery."""
    total_slots = min(16, 1 + samples)
    with closing(StagedBatch(course_str, total_slots, record=False, resources=resources, **shared)) as batch:
        batch.set_depth(batch.stage_count)
        obs, _ = batch.reset(seed=seed)
        active = np.zeros(total_slots, dtype=bool)
        active[: 1 + samples] = True
        while active.any():
            actions = np.tile(batch.neutral_action, (total_slots, 1))
            if active[0]:
                actions[0], _ = model.predict(obs[0:1], deterministic=True)
            sampled = active.copy()
            sampled[0] = False
            if sampled.any():
                actions[sampled], _ = model.predict(obs[sampled], deterministic=False)
            obs, _, terminated, truncated, info = batch.step(actions, active=active)
            active &= ~(terminated | truncated)
        return {
            "greedy_status": str(info["status"][0]),
            "greedy_landings": int(info["passed"][0]),
            "sampled_finishes": int(np.sum(info["status"][1 : 1 + samples] == "success")),
            "sampled_attempts": samples,
            "max_sampled_landings": int(np.max(info["passed"][1 : 1 + samples])),
        }


def opening_action(prep_mode, prep_ticks, run_ticks, aim_mode, tick, pos, cur_yaw, target_center):
    """Generate one Action-v7 step for the opening spawn-to-target-0 recovery maneuver."""
    px, _, pz = pos
    if aim_mode == "zero":
        target_yaw = 0.0
    elif aim_mode == "two_stage" and tick < prep_ticks + max(1, run_ticks - 1):
        target_yaw = aim_yaw_to(px, pz, target_center[0], 1.85)
    else:
        target_yaw = aim_yaw_to(px, pz, target_center[0], target_center[1])
    heading = best_heading(cur_yaw, target_yaw)
    if tick < prep_ticks:
        if prep_mode == "wait":
            return [0, 0, 0, 0, 0, heading, 0]
        if prep_mode == "back":
            return [2, 0, 0, 0, 0, heading, 0]
        if prep_mode == "walk":
            return [1, 0, 0, 0, 0, heading, 0]
        if prep_mode == "crouch":
            return [0, 0, 0, 0, 1, heading, 0]
        if prep_mode == "strafe_in":
            lateral = 2 if px > 0.52 else (1 if px < 0.48 else 0)
            return [0, lateral, 0, 0, 0, heading, 0]
    if tick < prep_ticks + run_ticks:
        return [1, 0, 0, 1, 0, heading, 0]
    if tick == prep_ticks + run_ticks:
        return [1, 0, 1, 1, 0, heading, 0]
    return [1, 0, 0, 1, 0, heading, 0]


def search_opening_prefixes(course_str, target0_center, shared, resources, max_keep=12):
    """Find diverse, clean opening action sequences that land on Target 0."""
    spawn_x = json.loads(course_str)["spawn"]["position"][0]
    prep_modes = ("none", "wait", "walk", "strafe_in", "crouch", "back")
    if abs(spawn_x - target0_center[0]) <= 0.02:
        prep_modes = ("none", "wait", "walk", "crouch", "back")
    candidates = []
    for prep_mode in prep_modes:
        prep_range = (0,) if prep_mode == "none" else (1, 2, 3, 4)
        for prep_ticks in prep_range:
            for run_ticks in range(2, 9):
                for aim_mode in ("target", "zero", "two_stage"):
                    candidates.append((prep_mode, prep_ticks, run_ticks, aim_mode))
    batch_size = 32
    hits = []
    with closing(StagedBatch(course_str, batch_size, record=False, resources=resources, **shared)) as batch:
        batch.set_depth(1)
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            count = len(chunk)
            _, info = batch.reset(seed=42)
            active = np.zeros(batch_size, dtype=bool)
            active[:count] = True
            taken = [[] for _ in range(count)]
            tick = 0
            while active.any() and tick < 28:
                actions = np.tile(batch.neutral_action, (batch_size, 1))
                for slot in np.flatnonzero(active):
                    spec = chunk[slot]
                    action = opening_action(
                        *spec, tick, info["position"][slot], float(info["yaw"][slot]), target0_center,
                    )
                    actions[slot] = action
                    taken[slot].append(action)
                _, _, terminated, truncated, info = batch.step(actions, active=active)
                for slot in np.flatnonzero(active):
                    if info["status"][slot] == "success" and int(info["passed"][slot]) == 1:
                        pos = info["position"][slot]
                        yaw = float(info["yaw"][slot])
                        prep_mode = chunk[slot][0]
                        score = -(
                            abs(pos[0] - target0_center[0])
                            + abs(pos[2] - (target0_center[1] - 0.05))
                            + abs(yaw) / 45.0
                            + 0.04 * len(taken[slot])
                            + PREP_PENALTY[prep_mode]
                        )
                        hits.append((score, chunk[slot], list(taken[slot]), pos.tolist(), yaw))
                active &= ~(terminated | truncated)
                tick += 1
    hits.sort(key=lambda item: item[0], reverse=True)
    kept = []
    seen = set()
    for item in hits:
        key = (item[1][0], round(item[3][0], 2), round(item[3][2], 2), round(item[4], 0))
        if key not in seen:
            seen.add(key)
            kept.append(item)
            if len(kept) >= max_keep:
                break
    return kept


def _record_candidate(batch, slot, rollout_seed, mode, open_score, spec, prefix_len, land_pos, land_yaw):
    frames = batch.frames[slot]
    ticks = len(frames) - 1
    crouches = sum(1 for frame in frames[1:] if frame["crouch"])
    yaw_changes = sum(abs(YAW_DELTAS[frame["heading"]]) for frame in frames[1:])
    quality = (
        mode == "greedy",
        -ticks,
        -crouches,
        -round(yaw_changes, 1),
        open_score,
    )
    return {
        "quality": quality,
        "world_seed": rollout_seed + int(slot),
        "mode": mode,
        "slot": int(slot),
        "ticks": ticks,
        "crouches": crouches,
        "landings": batch.stage_count,
        "env_ticks": int(batch.native_ticks),
        "opening_spec": spec,
        "opening_ticks": prefix_len,
        "target0_land_pos": [round(v, 5) for v in land_pos],
        "target0_land_yaw": round(land_yaw, 2),
        "frames": frames,
    }


def find_best_full_demo(model, course_str, prefixes, shared, resources, seed, samples):
    """Continue from Target-0 prefixes with the baseline policy and pick the cleanest finish."""
    if not prefixes:
        return None
    best = None
    # Pass 1: evaluate greedy continuation for all prefixes in one parallel batch.
    greedy_slots = len(prefixes)
    with closing(StagedBatch(course_str, greedy_slots, record=True, resources=resources, **shared)) as batch:
        batch.set_depth(batch.stage_count)
        obs, _ = batch.reset(seed=seed)
        active = np.ones(greedy_slots, dtype=bool)
        max_prefix = max(len(item[2]) for item in prefixes)
        for tick in range(max_prefix):
            step_actions = np.tile(batch.neutral_action, (greedy_slots, 1))
            prefix_mask = np.zeros(greedy_slots, dtype=bool)
            policy_mask = np.zeros(greedy_slots, dtype=bool)
            for slot, item in enumerate(prefixes):
                if not active[slot]:
                    continue
                if tick < len(item[2]):
                    step_actions[slot] = item[2][tick]
                    prefix_mask[slot] = True
                else:
                    policy_mask[slot] = True
            if policy_mask.any():
                step_actions[policy_mask], _ = model.predict(obs[policy_mask], deterministic=True)
            obs, _, terminated, truncated, info = batch.step(step_actions, active=active)
            active &= ~(terminated | truncated)
            if not active.any():
                break
        while active.any():
            actions = np.tile(batch.neutral_action, (greedy_slots, 1))
            actions[active], _ = model.predict(obs[active], deterministic=True)
            obs, _, terminated, truncated, info = batch.step(actions, active=active)
            active &= ~(terminated | truncated)
        for slot in np.flatnonzero(info["status"] == "success"):
            if int(info["passed"][slot]) != batch.stage_count:
                continue
            open_score, spec, prefix, land_pos, land_yaw = prefixes[slot]
            cand = _record_candidate(
                batch, slot, seed, "greedy", open_score, spec, len(prefix), land_pos, land_yaw,
            )
            if best is None or cand["quality"] > best["quality"]:
                best = cand
    if best is not None:
        return best

    # Pass 2: if greedy did not finish from any prefix, try seeded sampled rollouts.
    slots = min(32, max(2, samples))
    with closing(StagedBatch(course_str, slots, record=True, resources=resources, **shared)) as batch:
        batch.set_depth(batch.stage_count)
        for prefix_idx, (open_score, spec, prefix, land_pos, land_yaw) in enumerate(prefixes):
            rollout_seed = seed + 100 + prefix_idx * 100
            obs, _ = batch.reset(seed=rollout_seed)
            active = np.ones(slots, dtype=bool)
            for action in prefix:
                step_actions = np.tile(np.asarray(action, dtype=np.int64), (slots, 1))
                obs, _, terminated, truncated, info = batch.step(step_actions, active=active)
                active &= ~(terminated | truncated)
                if not active.any():
                    break
            while active.any():
                actions = np.tile(batch.neutral_action, (slots, 1))
                actions[active], _ = model.predict(obs[active], deterministic=False)
                obs, _, terminated, truncated, info = batch.step(actions, active=active)
                active &= ~(terminated | truncated)
            for slot in np.flatnonzero(info["status"] == "success"):
                if int(info["passed"][slot]) != batch.stage_count:
                    continue
                cand = _record_candidate(
                    batch, slot, rollout_seed, "sampled", open_score, spec, len(prefix), land_pos, land_yaw,
                )
                if best is None or cand["quality"] > best["quality"]:
                    best = cand
    return best


def verify_replay_pair(course_path, trace_path, shared, resources):
    """Independently verify a saved <name>.course.json and <name>.json pair in Horizon."""
    raw_course = course_path.read_bytes()
    course = json.loads(raw_course)
    trace = json.loads(trace_path.read_bytes())
    if trace["course"] != course["id"] or trace["action_version"] != 7:
        raise ValueError(f"canonical course ID or action_version mismatch in {trace_path}")
    frames = trace["frames"]
    row = {
        "ticks": len(frames) - 1,
        "status": frames[-1]["status"],
        "env_ticks": max(int(trace.get("env_ticks", len(frames) - 1)), len(frames) - 1),
        "reward": float(len(course["route"]["targets"]) + 1),
        "route_progress": 1.0,
    }
    validate_recording(course, row, trace)
    with closing(StagedBatch(raw_course.decode("utf-8"), 1, record=True, resources=resources, **shared)) as batch:
        batch.set_depth(batch.stage_count)
        _, info = batch.reset(seed=trace["world_seed"])
        for index, frame in enumerate(frames):
            if index:
                action = np.asarray([[*frame["action"], int(frame["crouch"]), frame["heading"], 0]], dtype=np.int64)
                _, _, _, _, info = batch.step(action)
            if (
                int(info["tick"][0]) != frame["tick"]
                or info["position"][0].tolist() != frame["position"]
                or float(info["yaw"][0]) != frame["yaw"]
            ):
                raise ValueError(f"replay mismatch at tick {index} for {trace_path}")
        if int(batch.passed[0]) != batch.stage_count or str(info["status"][0]) != "success":
            raise ValueError(f"replay did not complete all stages for {trace_path}")
    return len(frames) - 1


def collect(args):
    configure_runtime()
    resource_dir = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(resource_dir) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)

    if args.verify_only:
        manifest_path = args.out / "manifest.jsonl"
        entries = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for entry in entries:
            course_file = args.out / entry["course_file"]
            trace_file = args.out / entry["trace"]
            if (sha256(course_file.read_bytes()).hexdigest() != entry["course_sha256"]
                    or sha256(trace_file.read_bytes()).hexdigest() != entry["trace_sha256"]):
                raise ValueError(f"frozen pair hash changed: {entry['name']}")
            run_dir = PROJECT / "artifacts/morning/runs" / f"{entry['course']}-low-lr"
            cfg = json.loads((run_dir / "config.json").read_bytes())
            shared = {
                key: cfg[key]
                for key in ("hop_ticks", "fall_below_y", "variable_holds", "progress_weight", "crouch_penalty", "reset_seed")
            }
            ticks = verify_replay_pair(course_file, trace_file, shared, resources)
            if ticks != entry["ticks"]:
                raise ValueError(f"tick count mismatch for {entry['name']}: {ticks} != {entry['ticks']}")
        print(f"Verified {len(entries)} recovery demonstrations in {args.out}")
        return

    poses = build_pose_bank(args.tier)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.jsonl"
    if any(args.out.iterdir()):
        raise FileExistsError(f"choose a new output directory: {args.out}")

    all_entries = []
    start = perf_counter()
    for course_idx, course_id in enumerate(args.courses):
        base_course_path = PROJECT / "fixtures/courses" / f"{course_id}.json"
        base_raw = base_course_path.read_bytes()
        base_course = json.loads(base_raw)
        base_sha = sha256(base_raw).hexdigest()
        run_dir = PROJECT / "artifacts/morning/runs" / f"{course_id}-low-lr"
        cfg = json.loads((run_dir / "config.json").read_bytes())
        checkpoint = run_dir / "eval-007.zip"
        ckpt_sha = sha256(checkpoint.read_bytes()).hexdigest()
        model = TimedPPO.load(checkpoint, device="cpu")
        shared = {
            key: cfg[key]
            for key in ("hop_ticks", "fall_below_y", "variable_holds", "progress_weight", "crouch_penalty", "reset_seed")
        }
        t0 = base_course["route"]["targets"][0]
        target0_center = (t0["x"] + 0.5, t0["z"] + 0.5)

        course_solved = 0
        baseline_fails = 0
        for pose_idx, (dx, dz, turn) in enumerate(poses):
            perturbed = perturb_course(base_course, dx, dz, turn)
            course_bytes = (json.dumps(perturbed, indent=2) + "\n").encode("utf-8")
            course_str = course_bytes.decode("utf-8")
            pose_seed = args.seed + course_idx * 100_000 + pose_idx * 1_000

            baseline_eval = evaluate_baseline(model, course_str, shared, resources, seed=pose_seed)
            if baseline_eval["greedy_status"] != "success" and baseline_eval["sampled_finishes"] == 0:
                baseline_fails += 1

            prefixes = search_opening_prefixes(
                course_str, target0_center, shared, resources, max_keep=args.max_prefixes,
            )
            demo = find_best_full_demo(
                model, course_str, prefixes, shared, resources, seed=pose_seed + 500, samples=args.samples,
            )
            if demo is None:
                print(f"MISS {course_id} pose={pose_idx:02} offset={[dx, dz, turn]}", flush=True)
                continue

            name = f"{course_id}-rec-{pose_idx:03}"
            course_file = args.out / f"{name}.course.json"
            trace_file = args.out / f"{name}.json"
            prep_mode, prep_ticks, run_ticks, aim_mode = demo["opening_spec"]
            source_meta = {
                "generator": "scripts/collect_recovery_demos.py",
                "tier": args.tier,
                "pose_index": pose_idx,
                "recovery_method": f"opening_{prep_mode}_plus_baseline_{demo['mode']}",
                "opening_prefix": {
                    "prep_mode": prep_mode,
                    "prep_ticks": prep_ticks,
                    "run_ticks": run_ticks,
                    "aim_mode": aim_mode,
                    "prefix_ticks": demo["opening_ticks"],
                    "target0_land_pos": demo["target0_land_pos"],
                    "target0_land_yaw": demo["target0_land_yaw"],
                },
                "continuation_mode": demo["mode"],
                "baseline_checkpoint": str(checkpoint.relative_to(PROJECT)).replace(os.sep, "/"),
                "baseline_checkpoint_sha256": ckpt_sha,
                "baseline_eval": baseline_eval,
                "ticks": demo["ticks"],
                "crouches": demo["crouches"],
                "landings": demo["landings"],
                "physics_loader": physics["loader"],
            }
            trace = {
                "course": course_id,
                "action_version": 7,
                "world_seed": demo["world_seed"],
                "env_ticks": max(demo["env_ticks"], demo["ticks"]),
                "spawn_offset": [dx, dz, turn],
                "spawn": perturbed["spawn"],
                "base_course_sha256": base_sha,
                "course_sha256": sha256(course_bytes).hexdigest(),
                "source": source_meta,
                "frames": demo["frames"],
            }
            write_json(trace_file, trace, replace=False)
            write_bytes(course_file, course_bytes, replace=False)
            verified_ticks = verify_replay_pair(course_file, trace_file, shared, resources)
            if verified_ticks != demo["ticks"]:
                raise RuntimeError(f"verified tick mismatch for {name}")

            entry = {
                "name": name,
                "course": course_id,
                "course_file": course_file.name,
                "trace": trace_file.name,
                "spawn_offset": [dx, dz, turn],
                "spawn": perturbed["spawn"],
                "world_seed": demo["world_seed"],
                "ticks": demo["ticks"],
                "crouches": demo["crouches"],
                "recovery_method": source_meta["recovery_method"],
                "baseline_greedy_landings": baseline_eval["greedy_landings"],
                "baseline_sampled_finishes": baseline_eval["sampled_finishes"],
                "course_sha256": trace["course_sha256"],
                "trace_sha256": sha256(trace_file.read_bytes()).hexdigest(),
            }
            log(manifest_path, entry)
            all_entries.append(entry)
            course_solved += 1
        print(
            f"COURSE {course_id}: solved={course_solved}/{len(poses)}, "
            f"baseline_0_of_13={baseline_fails}/{len(poses)}",
            flush=True,
        )

    summary_path = args.out / "summary.jsonl"
    summary_row = {
        "tier": args.tier,
        "total_demos": len(all_entries),
        "by_course": {
            cid: sum(1 for e in all_entries if e["course"] == cid) for cid in args.courses
        },
        "baseline_zero_finish_cases": sum(
            1 for e in all_entries
            if e["baseline_sampled_finishes"] == 0 and e["baseline_greedy_landings"] < (9 if e["course"] == "switchback-rise" else 10)
        ),
        "seconds": round(perf_counter() - start, 2),
    }
    log(summary_path, summary_row)
    print(json.dumps(summary_row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--courses", nargs="+", default=["switchback-rise", "crosswind-terraces"])
    parser.add_argument("--out", type=Path, default=PROJECT / "artifacts/night/recovery-data")
    parser.add_argument("--tier", choices=("quick", "full"), default="full")
    parser.add_argument("--seed", type=int, default=2026120501)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-prefixes", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
