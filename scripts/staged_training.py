"""Train and evaluate the fixed-course landing curriculum on the CPU."""

import argparse
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
from math import floor
import os
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import numpy as np
import torch

from best_recording import OptionalReplayPublication, replace_head, validate_recording
from horizon_parkour import Resources, _native
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.staged import ArrivalArchive, StagedBatch
from horizon_parkour.staged_ppo import RecordDurations, make_model
from overnight_report import write_bytes, write_json
from physics_provenance import load_snapshot, physics_snapshot
from safe_files import read_course_file


ARMS = ("tick", "hold")
SEEDS = (20261128, 20261129, 20261130)
PROJECT = Path(__file__).resolve().parents[1]


def log(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def finite(x):
    return float(x) if np.isfinite(x) else None


def evaluate(model, batch, samples, seed, *, on_episode=None):
    """Greedy and seeded sampled attempts, all from spawn on the full course."""
    rows = []
    best = None
    best_frames = None
    batch.set_depth(batch.stage_count)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for mode, count in (("greedy", 1), ("sampled", samples)):
            for start in range(0, count, batch.num_envs):
                active = np.arange(batch.num_envs) < min(batch.num_envs, count - start)
                obs, _ = batch.reset(seed=seed + start, mask=active)
                while active.any():
                    # Predict on active rows only. Unused slots never consume policy RNG.
                    actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
                    actions[active], _ = model.predict(obs[active], deterministic=mode == "greedy")
                    obs, _, terminated, truncated, info = batch.step(actions, active=active)
                    finished = active & (terminated | truncated)
                    for slot in np.flatnonzero(finished):
                        frames = batch.frames[slot]
                        takeoffs = [frame for frame in frames if frame["jumped"]]
                        row = {
                            "mode": mode, "index": start + int(slot), "world_seed": seed + start + int(slot),
                            "status": str(info["status"][slot]), "ticks": int(info["tick"][slot]),
                            "landings": int(info["passed"][slot]), "closest_to_next": finite(info["closest"][slot]),
                            "takeoffs": [{key: frame[key] for key in ("tick", "position", "velocity")}
                                         for frame in takeoffs],
                        }
                        rows.append(row)
                        if on_episode is not None:
                            on_episode(row, frames)
                        score = rank(row)
                        if best is None or score > rank(best):
                            best, best_frames = row, frames
                    active &= ~finished
    return rows, best, best_frames


def rank(row):
    distance = row["closest_to_next"]
    return (row["landings"], -(distance if distance is not None else 0), -row["ticks"])


def summarize(rows, depth, stage_count):
    result = {}
    for mode in ("greedy", "sampled"):
        attempts = [row for row in rows if row["mode"] == mode]
        result[mode] = {
            "episodes": len(attempts),
            "stage_rate": sum(row["landings"] >= depth for row in attempts) / len(attempts),
            "finish_rate": sum(row["landings"] == stage_count for row in attempts) / len(attempts),
            "most_landings": max(row["landings"] for row in attempts),
        }
    return result


def publish_ghost(root, name, raw_course, course, best, frames, checkpoint, batch, *, trained_ticks=None,
                  excluded_imitation_ticks=()):
    root.mkdir(parents=True, exist_ok=True)
    trace = {"course": course["id"], "action_version": 7, "frames": frames,
             "checkpoint": checkpoint, "trained_ticks": batch.policy_ticks if trained_ticks is None else trained_ticks,
             "env_ticks": batch.native_ticks, "world_seed": best.get("world_seed"), "mode": best.get("mode")}
    if excluded_imitation_ticks:
        trace["excluded_imitation_ticks"] = list(excluded_imitation_ticks)
    validate_recording(course, {**best, "env_ticks": max(batch.native_ticks, best["ticks"]),
                               "reward": best["landings"],
                               "route_progress": best["landings"] / batch.stage_count}, trace)
    course_file = root / f"{name}.course.json"
    if not course_file.exists():
        write_bytes(course_file, raw_course, replace=False)
    elif course_file.read_bytes() != raw_course:
        raise ValueError(f"ghost name is already used by a different course: {name}")
    write_json(root / f"{name}.json", trace, replace_using=replace_head)


def train(run, raw_course, settings, args, resources, *, warm_start=None):
    run.mkdir(parents=True, exist_ok=False)
    write_bytes(run / "course.json", raw_course)
    course = json.loads(raw_course)
    definition = raw_course.decode("utf-8")
    seed = settings["seed"]
    archive = ArrivalArchive() if warm_start is None else ArrivalArchive.from_json(
        json.loads((warm_start / "arrivals.json").read_text(encoding="utf-8")),
    )
    shared = {"variable_holds": settings["arm"] == "hold", "hop_ticks": settings["hop_ticks"],
              "fall_below_y": settings["fall_below_y"], "fixed_opening_yaw": settings["fixed_opening_yaw"],
              "progress_weight": settings["progress_weight"], "crouch_penalty": settings["crouch_penalty"],
              "reset_seed": seed, "resources": resources}
    write_json(run / "config.json", settings)
    start = perf_counter()
    with (closing(ParkourVecEnv(StagedBatch(definition, args.slots, archive=archive, **shared))) as env,
          closing(StagedBatch(definition, args.slots, record=True, **shared)) as eval_batch):
        model = (make_model(env, seed) if warm_start is None else
                 TimedPPO.load(warm_start / "last.zip", env=env, device="cpu"))
        batch = env.batch
        max_depth = 1 if args.command == "pilot" else batch.stage_count
        stage_rows = []
        timings = {"environment_step_seconds": 0.0, "environment_reset_seconds": 0.0,
                   "policy_forward_seconds": 0.0, "optimization_seconds": 0.0}
        evaluation_seconds = 0.0
        train_seconds = 0.0
        evaluation_ticks = 0
        overall_best = None
        eval_count = 0
        ghost_name = f"staged-{course['id'][:49]}"
        ghost_targets = [(run / "ghosts", "latest", OptionalReplayPublication())]
        if args.ghost_dir is not None:
            ghost_targets.append((args.ghost_dir, f"{ghost_name}-latest", OptionalReplayPublication()))

        def evaluate_checkpoint(depth):
            nonlocal evaluation_seconds, evaluation_ticks, eval_count, overall_best
            before = perf_counter()
            tick_before = eval_batch.native_ticks
            rows, best, frames = evaluate(model, eval_batch, args.eval_samples, args.eval_seed)
            evaluation_seconds += perf_counter() - before
            evaluation_ticks += eval_batch.native_ticks - tick_before
            eval_count += 1
            scores = summarize(rows, depth, batch.stage_count)
            data = {"native_ticks": batch.native_ticks, "policy_ticks": batch.policy_ticks,
                    "depth": depth, **scores}
            log(run / "evaluations.jsonl", data)
            for row in rows:
                log(run / "evaluation-episodes.jsonl", {"native_ticks": batch.native_ticks, "depth": depth, **row})
            checkpoint = f"eval-{eval_count:03}.zip"
            model.save(run / checkpoint)
            improved = overall_best is None or rank(best) > rank(overall_best)
            for root, name, publication in ghost_targets:
                def publish():
                    publish_ghost(root, name, raw_course, course, best, frames, checkpoint, batch)
                    if improved:
                        publish_ghost(root, name.removesuffix("latest") + "best", raw_course, course, best,
                                      frames, checkpoint, batch)
                publication.run(publish, eval_count)
            if improved:
                overall_best = best
            print(json.dumps({"run": run.name, **data}), flush=True)
            return scores

        for depth in range(1, max_depth + 1):
            batch.set_depth(depth)
            model.set_env(env)
            stage_start = batch.native_ticks
            practice_start = batch.practice_starts
            scores = evaluate_checkpoint(depth)

            def passed():
                return scores["greedy"]["stage_rate"] == 1 and scores["sampled"]["stage_rate"] >= args.pass_rate

            while batch.native_ticks - stage_start < args.ticks and (args.command == "pilot" or not passed()):
                boundary = min(stage_start + args.ticks, batch.native_ticks + args.eval_every)
                while batch.native_ticks < boundary:
                    ticks_before = batch.native_ticks
                    before = perf_counter()
                    stats = model.learn_window(model.n_steps * env.num_envs, env,
                                               callback=RecordDurations(adaptive_entropy=True))
                    train_seconds += perf_counter() - before
                    for key in timings:
                        timings[key] += stats[key]
                    stats["decisions"] = stats.pop("timesteps")
                    stats["decisions_per_second"] = stats.pop("training_ticks_per_second")
                    del stats["environment_ticks_per_second"]
                    stats["native_ticks_per_second"] = (batch.native_ticks - ticks_before) / stats["seconds"]
                    log(run / "training-updates.jsonl", {**stats, "native_ticks": batch.native_ticks,
                                                        "policy_ticks": batch.policy_ticks,
                                                        "prefix_ticks": batch.prefix_ticks, "depth": depth})
                scores = evaluate_checkpoint(depth)
            stage_rows.append({"depth": depth, "native_ticks": batch.native_ticks - stage_start,
                               "practice_starts": batch.practice_starts - practice_start,
                               "passed": passed(), **scores})
            write_json(run / "arrivals.json", archive.to_json())
            model.save(run / "last.zip")
            if not passed():
                break
        summary = {
            "arm": settings["arm"], "seed": seed, "stages": stage_rows, "stage_count": batch.stage_count,
            "native_ticks": batch.native_ticks, "policy_ticks": batch.policy_ticks, "prefix_ticks": batch.prefix_ticks,
            "decisions": model.num_timesteps, "training_first_landings": batch.first_landings,
            "archived_arrivals": {stage: len(entries) for stage, entries in archive.stages.items()},
            "evaluation_ticks": evaluation_ticks, "evaluation_seconds": evaluation_seconds,
            "training_seconds": train_seconds, "seconds": perf_counter() - start, **timings,
            "replay_publication": {str(root): publication.diagnostics
                                   for root, _, publication in ghost_targets},
            "full_course_passed": len(stage_rows) == batch.stage_count and stage_rows[-1]["passed"],
        }
        write_json(run / "summary.json", summary)
        return summary


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def select_pilot(results):
    def score(arm):
        runs = results[arm]
        return (sum(run["stages"][0]["sampled"]["stage_rate"] for run in runs),
                sum(run["stages"][0]["greedy"]["stage_rate"] for run in runs),
                -sum(run["training_first_landings"].get(1, run["native_ticks"] + 1) for run in runs))

    arm = max(ARMS, key=score)
    strongest = max(results[arm], key=lambda run: (
        run["stages"][0]["sampled"]["stage_rate"], run["stages"][0]["greedy"]["stage_rate"],
        -run["training_first_landings"].get(1, run["native_ticks"] + 1),
    ))
    return arm, strongest["seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--out", type=Path, required=True, help="new experiment directory")
    shared.add_argument("--ticks", type=positive, default=131_072, help="training physics ticks per stage, rounded to a full rollout")
    shared.add_argument("--eval-every", type=positive, default=32_768)
    shared.add_argument("--eval-samples", type=positive, default=100)
    shared.add_argument("--eval-seed", type=positive, default=92611)
    shared.add_argument("--pass-rate", type=float, default=0.8)
    shared.add_argument("--slots", type=positive, default=16)
    shared.add_argument("--hop-ticks", type=positive, default=80)
    shared.add_argument("--fixed-opening-yaw", action="store_true")
    shared.add_argument("--progress-weight", type=float, default=0.15)
    shared.add_argument("--crouch-penalty", type=float, default=0.02)
    commands = parser.add_subparsers(dest="command", required=True)
    pilot = commands.add_parser("pilot", parents=[shared], help="train matched fresh policies on the first jump")
    pilot.add_argument("--course", type=Path, required=True)
    pilot.add_argument("--seeds", type=positive, nargs="+", default=SEEDS)
    curriculum = commands.add_parser("course", parents=[shared], help="train successive ordered landings")
    source = curriculum.add_mutually_exclusive_group(required=True)
    source.add_argument("--course", type=Path)
    source.add_argument("--pilot", type=Path, help="continue the winning arm from this pilot")
    curriculum.add_argument("--seed", type=positive)
    curriculum.add_argument("--arm", choices=ARMS, help="override the pilot winner or choose the fresh arm")
    curriculum.add_argument("--ghost-dir", type=Path, help="also publish live Best and Latest standalone replay pairs")
    args = parser.parse_args()
    if not 0 < args.pass_rate <= 1 or args.hop_ticks > 1200:
        parser.error("pass rate must be in (0, 1] and hop ticks must be at most 1200")
    if args.progress_weight < 0 or args.crouch_penalty < 0:
        parser.error("progress weight and crouch penalty must be nonnegative")
    if args.command == "pilot":
        args.ghost_dir = None
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("pilot seeds must be distinct")
    configure_runtime()
    minecraft_resources = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    warm_start = None
    prior_settings = None
    if args.command == "course" and args.pilot:
        args.course = args.pilot / "course.json"
        prior = json.loads((args.pilot / "comparison.json").read_text(encoding="utf-8"))
        arm = args.arm or prior["selected_arm"]
        seed = args.seed or (prior["selected_seed"] if arm == prior["selected_arm"] else prior["seeds"][0])
        if seed not in prior["seeds"]:
            parser.error("selected seed is absent from the pilot")
        warm_start = args.pilot / f"{arm}-{seed}"
        prior_settings = json.loads((warm_start / "config.json").read_text(encoding="utf-8"))
        args.hop_ticks = prior_settings["hop_ticks"]
        args.fixed_opening_yaw = prior_settings["fixed_opening_yaw"]
        args.progress_weight = prior_settings.get("progress_weight", 0.0)
        args.crouch_penalty = prior_settings.get("crouch_penalty", 0.0)
    raw_course = read_course_file(args.course)
    course = json.loads(raw_course)
    code = check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    settings = {
        "schema": 1, "course_sha256": sha256(raw_course).hexdigest(),
        "code_revision": code, "native_sha256": sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "horizon_revision": "41f822b659789780f58d32c63ddfb6887ea1b8bf",
        "packages": {name: version(name) for name in ("stable-baselines3", "torch", "numpy", "gymnasium")},
        "hop_ticks": args.hop_ticks, "fixed_opening_yaw": args.fixed_opening_yaw,
        "progress_weight": args.progress_weight, "crouch_penalty": args.crouch_penalty,
        "fall_below_y": min(floor(course["spawn"]["position"][1]),
                            min(block["position"]["y"] for block in course["blocks"])) - 4,
        "slots": args.slots, "target_native_ticks": args.ticks, "eval_every": args.eval_every,
        "eval_samples": args.eval_samples, "eval_seed": args.eval_seed, "pass_rate": args.pass_rate,
    }
    with physics_snapshot(minecraft_resources) as (snapshot, manifest):
        resources = load_snapshot(Resources, snapshot)
        settings["physics"] = manifest
        if prior_settings:
            for key in ("schema", "course_sha256", "native_sha256", "physics"):
                if settings[key] != prior_settings.get(key):
                    parser.error(f"pilot run does not match current {key}")
        run_experiment(args, raw_course, settings, resources, warm_start,
                       (arm, seed) if warm_start else None)


def run_experiment(args, raw_course, settings, resources, warm_start, selection):
    if args.command == "course":
        arm, seed = selection or (args.arm or "hold", args.seed or SEEDS[0])
        train(args.out, raw_course, {**settings, "arm": arm, "seed": seed,
                                    "pilot_run": str(warm_start.resolve()) if warm_start else None},
              args, resources, warm_start=warm_start)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    write_bytes(args.out / "course.json", raw_course)
    results = {arm: [] for arm in ARMS}
    for seed in args.seeds:
        for arm in ARMS:
            summary = train(args.out / f"{arm}-{seed}", raw_course,
                            {**settings, "arm": arm, "seed": seed}, args, resources)
            results[arm].append(summary)
    arm, seed = select_pilot(results)
    comparison = {"seeds": args.seeds, "selected_arm": arm, "selected_seed": seed, "arms": results}
    write_json(args.out / "comparison.json", comparison)
    print(f"Pilot winner: {comparison['selected_arm']}. Results: {args.out / 'comparison.json'}")


if __name__ == "__main__":
    main()
