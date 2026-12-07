"""Refine a staged policy online across canonical and off-grid spawn poses."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from horizon_parkour import Resources
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.staged import StagedBatch
from horizon_parkour.staged_ppo import RecordDurations
from multicourse_policy import digest
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from spawn_stress import POSES, evaluate_poses
from staged_training import PROJECT, log, positive


def with_pose(course, offset):
    definition = json.loads(json.dumps(course))
    spawn = definition["spawn"]
    dx, dz, yaw = offset
    spawn["position"][0] += dx
    spawn["position"][2] += dz
    spawn["yaw"] = (spawn["yaw"] + yaw + 180) % 360 - 180
    return json.dumps(definition)


def run(args):
    configure_runtime()
    settings = json.loads((args.source / "config.json").read_bytes())
    raw = (args.source / "course.json").read_bytes()
    course = json.loads(raw)
    checkpoint = args.source / args.checkpoint
    options = {key: settings[key] for key in ("variable_holds", "hop_ticks", "fall_below_y")}
    reference = ((0., 0., 0.), args.canonical_slots)
    pool = list(product((-.26, -.11, .11, .26), (-.19, 0., .19), (-36., -24., -9., 9., 24., 36.)))
    variants = Random(args.seed).sample(pool, args.variants)
    poses = [reference, *((pose, 2) for pose in variants)]
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with ExitStack() as stack:
        path, physics = stack.enter_context(physics_snapshot(source))
        resources = load_snapshot(Resources, path)
        training = {"progress_weight": .22, "center_weight": .5, "landing_weight": .18,
                    "crouch_penalty": .015}
        groups = []
        for index, (pose, slots) in enumerate(poses):
            group = stack.enter_context(closing(StagedBatch(
                with_pose(course, pose), slots, resources=resources,
                reset_seed=args.seed + 100 * index, **options, **training,
            )))
            group.set_depth(group.stage_count)
            groups.append(group)
        batch = MixedStagedBatch(groups)
        env = stack.enter_context(closing(ParkourVecEnv(batch)))
        model = TimedPPO.load(checkpoint, env=env, device="cpu")
        model.learning_rate = args.lr
        model._setup_lr_schedule()
        model.ent_coef = args.entropy
        model.set_random_seed(args.seed)
        write_json(args.out / "config.json", {
            **json.loads(json.dumps(vars(args), default=str)), "course": course["id"],
            "course_sha256": digest(raw), "source_sha256": digest(checkpoint.read_bytes()),
            "physics": physics, "training_poses_and_slots": poses, "training_rewards": training,
            "practice_starts": 0, "demonstration_ticks": 0, "test_poses": POSES, **options,
        })
        best = last = None

        def assess(window):
            nonlocal best, last
            saved = args.out / f"window-{window:05}.zip"
            staging = saved.with_name("." + saved.name)
            model.save(staging)
            staging.replace(saved)
            out = args.out / f"audit-{window:05}"
            grid_out = out / "grid"
            canonical_out = out / "canonical"
            grid_out.mkdir(parents=True)
            canonical_out.mkdir()
            seed = args.eval_seed + window * (len(POSES) * (args.samples + 1) + args.canonical_samples + 1)
            disturbed = evaluate_poses(model, course, options, resources, POSES, args.samples, seed, grid_out, args.replays,
                                        f"{args.label}-w{window:05}", str(saved), ghosts="representative")
            canonical = evaluate_poses(model, course, options, resources, [reference[0]], args.canonical_samples,
                                        seed + len(POSES) * (args.samples + 1), canonical_out, args.replays,
                                        f"{args.label}-c{window:05}", str(saved), ghosts="representative")
            score = (canonical["greedy_finishes"] == 1 and canonical["sampled_finishes"] >= .8 * args.canonical_samples,
                     disturbed["disturbed_finishes"], canonical["sampled_finishes"], disturbed["greedy_finishes"])
            last = {"window": window, "checkpoint": str(saved), "score": score, "seed": args.seed, "eval_seed": seed,
                    "disturbed": disturbed, "canonical": canonical, "native_ticks": batch.native_ticks,
                    "seconds": perf_counter() - start, "demonstration_ticks": 0}
            if best is None or score > tuple(best["score"]):
                best = last
                write_json(args.out / "best.json", best)
            log(args.out / "evaluations.jsonl", last)
            print(json.dumps({key: last[key] for key in ("window", "score", "native_ticks", "seconds")}), flush=True)

        assess(0)
        status = "budget complete"
        for window in range(1, args.windows + 1):
            metrics = model.learn_window(model.n_steps * env.num_envs, env, callback=RecordDurations())
            log(args.out / "updates.jsonl", {"window": window, **metrics})
            if (args.out / "stop.requested").exists() or datetime.now(timezone.utc) >= args.deadline:
                status = "cooperative stop"
            if window % args.every == 0 or window == args.windows or status != "budget complete":
                assess(window)
            if status != "budget complete":
                break
        write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="fixed-course training run directory")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--eval-seed", type=positive, required=True)
    parser.add_argument("--samples", type=positive, default=12)
    parser.add_argument("--canonical-samples", type=positive, default=100)
    parser.add_argument("--canonical-slots", type=positive, default=16)
    parser.add_argument("--variants", type=positive, default=12)
    parser.add_argument("--windows", type=positive, default=400)
    parser.add_argument("--every", type=positive, default=40)
    parser.add_argument("--lr", type=float, default=.000025)
    parser.add_argument("--entropy", type=float, default=.002)
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.deadline.utcoffset() is None or args.variants > 72 or args.lr <= 0 or args.entropy < 0:
        parser.error("invalid deadline, number of spawn variants, or optimizer settings")
    run(args)


if __name__ == "__main__":
    main()
