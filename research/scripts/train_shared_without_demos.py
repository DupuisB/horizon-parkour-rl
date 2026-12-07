"""Train a route-conditioned PPO actor from random weights using geometry only."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

from horizon_parkour import Resources, _native
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.staged import ArrivalArchive
from horizon_parkour.staged_ppo import RecordDurations, make_model
from multicourse_policy import Evaluator, batch_for, digest, geometry, suite, suite_key
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive


def course_set(args):
    short, long = [], []
    excluded = {row["geometry_sha256"] for path in args.avoid_training
                for row in json.loads(path.read_bytes())["training"]}
    for directory in args.geometry_dir:
        for path in sorted(directory.glob("*.course.json")):
            raw = path.read_bytes()
            shape = geometry(raw)
            if shape in excluded:
                continue
            excluded.add(shape)
            course = json.loads(raw)
            length = len(course["route"]["targets"]) + 1
            (short if length < 6 else long).append((path, raw))
    rng = Random(args.seed)
    selected = rng.sample(short, args.groups - args.long_groups) + rng.sample(long, args.long_groups)
    return selected


def curriculum(model, groups, collectors, samples, seed):
    result = []
    for index, (group, collector) in enumerate(zip(groups, collectors)):
        rows, _, _ = evaluate(model, collector, samples, seed + index * (samples + 1))
        sampled = [row for row in rows if row["mode"] == "sampled"]
        reached = [sum(row["landings"] >= stage for row in sampled) for stage in range(1, group.stage_count + 1)]
        depth = group.depth
        while depth < group.stage_count and reached[depth - 1] >= .58 * samples:
            depth += 1
        group.set_depth(depth)
        result.append({"course": group.course_id, "reached": reached, "attempts": samples, "depth": depth})
    return result


def run(args):
    configure_runtime()
    selected = course_set(args)
    development = suite(args.dev_dir)
    if {geometry(raw) for _, raw in selected} & {geometry(raw) for _, raw in development}:
        raise ValueError("a training layout appears in development")
    start = perf_counter()
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        path, physics = stack.enter_context(physics_snapshot(source))
        resources = load_snapshot(Resources, path)
        groups, collectors = [], []
        for index, (_, raw) in enumerate(selected):
            archive = ArrivalArchive(32)
            groups.append(stack.enter_context(closing(batch_for(
                raw, args.slots, resources, args.layout, archive=archive, practice_probability=args.practice,
                progress_weight=.26, center_weight=.46, landing_weight=.12, crouch_penalty=.015,
                practice_lookback=args.practice_lookback, reset_seed=args.seed + args.slots * index,
            ))))
            collectors.append(stack.enter_context(closing(batch_for(raw, 8, resources, args.layout,
                                                                     archive=archive, record=True))))
        env = stack.enter_context(closing(ParkourVecEnv(MixedStagedBatch(groups))))
        if args.checkpoint:
            model = TimedPPO.load(args.checkpoint, env=env, device="cpu")
            model.set_random_seed(args.seed)
        else:
            model = make_model(env, args.seed)
        if args.lr is not None:
            model.learning_rate = args.lr
            model._setup_lr_schedule()
        model.ent_coef = args.entropy
        assay = Evaluator(args.out, args.replays, args.label, development, resources, args.layout, 16)
        write_json(args.out / "config.json", {
            **json.loads(json.dumps(vars(args), default=str)),
            "training": [{"course": str(path), "course_sha256": digest(raw),
                                       "geometry_sha256": geometry(raw)} for path, raw in selected],
            "development": [{"file": str(path), "sha256": digest(raw)} for path, raw in development],
            "physics": physics, "demonstration_ticks": 0, "practice": args.practice,
            "initialized_from": str(args.checkpoint) if args.checkpoint else "random",
            "source_sha256": digest(args.checkpoint.read_bytes()) if args.checkpoint else None,
            "native_sha256": digest(Path(_native.__file__).read_bytes()),
            "code_revision": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
            "runner_sha256": digest(Path(__file__).read_bytes()),
            "training_rewards": {"progress_weight": .26, "center_weight": .46,
                                 "landing_weight": .12, "crouch_penalty": .015},
        })
        best = last = None

        def checkpoint(window):
            nonlocal best, last
            name = args.out / f"window-{window:05}.zip"
            staging = name.with_name("." + name.name)
            model.save(staging)
            staging.replace(name)
            seed = args.eval_seed + window * (args.samples + 1) * len(development)
            rows = assay.run(model, name, args.samples, seed, trained_ticks=env.batch.policy_ticks)
            study = curriculum(model, groups, collectors, 24, seed + 9000000)
            model.set_env(env, force_reset=True)
            score = suite_key(rows)
            last = {"window": window, "checkpoint": str(name), "eval_seed": seed, "seed": args.seed,
                    "courses": rows, "score": score, "training_curriculum": study,
                    "native_ticks": env.batch.native_ticks, "policy_ticks": env.batch.policy_ticks,
                    "prefix_ticks": env.batch.prefix_ticks, "demonstration_ticks": 0,
                    "seconds": perf_counter() - start}
            if best is None or score > tuple(best["score"]):
                best = last
                write_json(args.out / "best.json", best)
            log(args.out / "evaluations.jsonl", last)
            print(json.dumps({"window": window, "score": score, "ticks": env.batch.native_ticks,
                              "depths": [group.depth for group in groups]}), flush=True)

        checkpoint(0)
        status = "budget complete"
        for window in range(1, args.windows + 1):
            metrics = model.learn_window(model.n_steps * env.num_envs, env, callback=RecordDurations())
            log(args.out / "updates.jsonl", {"window": window, **metrics})
            if (args.out / "stop.requested").exists() or datetime.now(timezone.utc) >= args.deadline:
                status = "cooperative stop"
            if window % args.every == 0 or window == args.windows or status != "budget complete":
                checkpoint(window)
            if status != "budget complete":
                break
        write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-dir", action="append", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="resume a compatible PPO policy without loading action labels")
    parser.add_argument("--avoid-training", action="append", type=Path, default=[],
                        help="exclude geometries listed in a previous run config")
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--eval-seed", type=positive, required=True)
    parser.add_argument("--groups", type=positive, default=20)
    parser.add_argument("--long-groups", type=int, default=6)
    parser.add_argument("--slots", type=positive, default=3)
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--windows", type=positive, default=2000)
    parser.add_argument("--every", type=positive, default=48)
    parser.add_argument("--practice", type=float, default=.55)
    parser.add_argument("--practice-lookback", type=positive, default=1)
    parser.add_argument("--entropy", type=float, default=.012)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--layout", choices=("ego", "clearance", "clearance_3d", "transition"), default="clearance")
    parser.add_argument("--deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if (args.deadline.utcoffset() is None or not 0 <= args.long_groups <= args.groups
            or (args.lr is not None and args.lr <= 0) or args.entropy < 0):
        parser.error("provide a timezone-aware deadline, valid training split and optimizer settings")
    run(args)


if __name__ == "__main__":
    main()
