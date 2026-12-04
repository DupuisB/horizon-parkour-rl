"""Bootstrap a course policy and evaluate every checkpoint from its recorded spawn."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import floor
import os
from pathlib import Path
import re
from subprocess import check_output
from time import perf_counter

import numpy as np
import torch

from horizon_parkour import Resources, _native
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.staged import ArrivalArchive, StagedBatch
from horizon_parkour.staged_ppo import RecordDurations, make_model
from overnight_report import write_bytes, write_json
from physics_provenance import load_snapshot, physics_snapshot
from self_imitation import PolicyPrefixMemory
from staged_training import PROJECT, evaluate, log, positive, publish_ghost, rank


def digest(data):
    return sha256(data).hexdigest()


def demonstrations(batch, paths, seed):
    observations, actions = [], []
    for path in paths:
        trace = json.loads(path.read_bytes())
        if trace["course"] != batch.course_id or trace["action_version"] != 7:
            raise ValueError(f"expected an Action v7 trace for {batch.course_id}: {path}")
        obs, info = batch.reset(seed=trace.get("world_seed", seed))
        for index, frame in enumerate(trace["frames"]):
            if index:
                action = [*frame["action"], int(frame["crouch"]), frame["heading"], 0]
                observations.append(obs[0].copy())
                actions.append(action)
                obs, _, _, _, info = batch.step(np.asarray([action]))
            if (info["tick"][0] != frame["tick"]
                    or info["position"][0].tolist() != frame["position"]
                    or float(info["yaw"][0]) != frame["yaw"]):
                raise ValueError(f"demonstration does not replay at tick {index}: {path}")
        if batch.passed[0] != batch.stage_count or info["status"][0] != "success":
            raise ValueError(f"demonstration did not complete all ordered landings: {path}")
    return torch.from_numpy(np.stack(observations)), torch.tensor(actions, dtype=torch.long)


def clone_update(policy, optimizer, observations, actions):
    policy.set_training_mode(True)
    distribution = policy.get_distribution(observations)
    # Take the mean across states; each state's loss sums the discrete action heads.
    loss = -distribution.log_prob(actions).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def finished(row, stages):
    return row["status"] == "success" and row["landings"] == stages


class Evidence:
    def __init__(self, out, replay_root, raw_course, label, batch):
        self.out = out
        self.root = replay_root
        self.raw_course = raw_course
        self.course = json.loads(raw_course)
        self.label = label
        self.batch = batch
        self.depth = 0
        self.misses = {}
        self.first_finish = None
        self.best_key = None
        self.best = None

    def ghost(self, label, row, frames, checkpoint):
        name = f"{self.label}-{label}"
        publish_ghost(self.root, name, self.raw_course, self.course, row, frames,
                      checkpoint, self.batch)
        return str((self.root / f"{name}.json").resolve())

    def evaluate(self, model, evaluation_batch, settings, index, phase, update, start, loss,
                 *, rehearsal_ticks=0):
        checkpoint = f"eval-{index:03}.zip"
        temporary = self.out / f".{checkpoint}"
        model.save(temporary)
        temporary.replace(self.out / checkpoint)
        seed = settings["eval_seed"] + index * (settings["eval_samples"] + 1)
        ticks_before = evaluation_batch.native_ticks
        time_before = perf_counter()
        stages = self.batch.stage_count
        greedy = None

        def observe(row, frames):
            nonlocal greedy
            depth = row["landings"]
            if row["mode"] == "greedy":
                greedy = (row, frames)
                if index == 0:
                    self.ghost("early", row, frames, checkpoint)
            if depth > self.depth:
                self.depth = depth
                self.ghost(f"arrival-{depth:02}", row, frames, checkpoint)
            if finished(row, stages) and self.first_finish is None:
                ghost = self.ghost("first-finish", row, frames, checkpoint)
                self.first_finish = {"checkpoint": checkpoint, "ghost": ghost, **row}
                write_json(self.out / "first-finish.json", self.first_finish)
            if depth < stages:
                prior = self.misses.get(depth)
                if prior is None or rank(row) > prior:
                    self.misses[depth] = rank(row)
                    self.ghost(f"miss-{depth + 1:02}", row, frames, checkpoint)

        rows, deepest, deepest_frames = evaluate(model, evaluation_batch, settings["eval_samples"],
                                                  seed, on_episode=observe)
        sampled = [row for row in rows if row["mode"] == "sampled"]
        counts = [sum(row["landings"] >= target for row in sampled)
                  for target in range(1, stages + 1)]
        num_finishes = sum(finished(row, stages) for row in sampled)
        greedy_finish = finished(greedy[0], stages)
        result = {
            "index": index, "phase": phase, "update": update, "checkpoint": checkpoint,
            "training_depth": self.batch.depth,
            "train_seed": settings["seed"], "eval_seed": seed,
            "config_sha256": settings["config_sha256"],
            "native_ticks": self.batch.native_ticks, "policy_ticks": self.batch.policy_ticks,
            "prefix_ticks": self.batch.prefix_ticks,
            "self_imitation_ticks": rehearsal_ticks,
            "demonstration_ticks": settings["demonstration_ticks"],
            "evaluation_ticks": evaluation_batch.native_ticks - ticks_before,
            "seconds": perf_counter() - start,
            "evaluation_seconds": perf_counter() - time_before,
            "loss": loss, "greedy_finish": greedy_finish, "greedy_landings": greedy[0]["landings"],
            "sampled_finishes": num_finishes, "sampled_attempts": len(sampled),
            "sampled_finish_rate": num_finishes / len(sampled),
            "ordered_landing_counts": counts,
            "ordered_landing_rates": [count / len(sampled) for count in counts],
            "best_attempt": deepest,
        }
        for row in rows:
            log(self.out / "evaluation-episodes.jsonl", {"checkpoint": checkpoint, **row})
        log(self.out / "evaluations.jsonl", result)
        key = (greedy_finish and num_finishes >= 0.8 * len(sampled), num_finishes,
               greedy_finish, *reversed(counts), *rank(deepest))
        self.ghost("latest", *greedy, checkpoint)
        if self.best_key is None or key > self.best_key:
            self.best_key = key
            attempt, frames = greedy if greedy_finish else (deepest, deepest_frames)
            ghost = self.ghost("best", attempt, frames, checkpoint)
            self.best = {**result, "ghost": ghost}
            write_json(self.out / "best.json", self.best)
        print(json.dumps({key: value for key, value in result.items() if key != "best_attempt"}),
              flush=True)
        return result


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--demo", type=Path, action="append", default=[])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--eval-seed", type=positive, required=True)
    parser.add_argument("--eval-samples", type=positive, default=100)
    parser.add_argument("--slots", type=positive, default=16)
    parser.add_argument("--hop-ticks", type=positive, default=80)
    parser.add_argument("--hold", action="store_true", help="enable one-, four-, and eight-tick holds")
    parser.add_argument("--clone-updates", type=int, default=2500)
    parser.add_argument("--clone-every", type=positive, default=250)
    parser.add_argument("--clone-lr", type=float, default=0.003)
    parser.add_argument("--ppo-windows", type=int, default=0)
    parser.add_argument("--ppo-every", type=positive, default=16)
    parser.add_argument("--depth", type=positive)
    parser.add_argument("--curriculum", action="store_true",
                        help="advance PPO depth after greedy and 80% sampled arrival from spawn")
    parser.add_argument("--stage-pass-rate", type=float, default=.8)
    parser.add_argument("--sample-stage-pass", action="store_true",
                        help="allow the sampled threshold to advance depth before a greedy arrival")
    parser.add_argument("--practice", type=float, default=0.5)
    parser.add_argument("--practice-lookback", type=positive, default=1,
                        help="number of jumps before the current training target to begin practice")
    parser.add_argument("--practice-prefill", type=int, default=0,
                        help="collect this many sampled spawn attempts with the loaded policy for practice")
    parser.add_argument("--practice-archive", type=Path)
    parser.add_argument("--self-imitation-updates", type=int, default=0)
    parser.add_argument("--self-imitation-samples", type=positive, default=32)
    parser.add_argument("--self-imitation-lr", type=float, default=.00015)
    parser.add_argument("--self-imitation-full-course", action="store_true",
                        help="also rehearse successful full routes while focusing on intermediate stages")
    parser.add_argument("--progress-weight", type=float, default=0.15)
    parser.add_argument("--crouch-penalty", type=float, default=0.02)
    parser.add_argument("--center-weight", type=float, default=0.,
                        help="fraction of progress distance measured to the landing center")
    parser.add_argument("--launch-weight", type=float, default=0.,
                        help="bounded reward for improving the estimated landing from takeoff velocity")
    parser.add_argument("--fall-penalty", type=float, default=0.)
    parser.add_argument("--landing-weight", type=float, default=0.,
                        help="bonus for a native ordered landing centered within its target")
    parser.add_argument("--deadline-utc", type=datetime.fromisoformat)
    parser.add_argument("--continue-after-target", action="store_true")
    args = parser.parse_args()
    if args.clone_updates < 0 or args.ppo_windows < 0 or args.clone_lr <= 0:
        parser.error("invalid optimization budget or learning rate")
    if args.practice_prefill < 0 or (args.practice_prefill and args.checkpoint is None):
        parser.error("practice prefill requires a loaded checkpoint and a nonnegative count")
    if (args.practice_prefill or args.practice_archive) and not (args.ppo_windows and args.practice):
        parser.error("practice prefill or archive requires PPO with practice starts enabled")
    if not 0 < args.stage_pass_rate <= 1:
        parser.error("the stage pass rate must be in (0, 1]")
    if args.self_imitation_updates < 0 or args.self_imitation_lr <= 0:
        parser.error("invalid self-imitation optimizer settings")
    if args.self_imitation_updates and not args.ppo_windows:
        parser.error("self-imitation needs a PPO rollout budget")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,48}", args.label):
        parser.error("--label must be a short lowercase Studio replay name")
    if args.deadline_utc and args.deadline_utc.utcoffset() is None:
        parser.error("--deadline-utc requires a timezone offset")
    return args


def run(args):
    configure_runtime()
    raw = args.course.read_bytes()
    course = json.loads(raw)
    fall_below = min(floor(course["spawn"]["position"][1]),
                     min(block["position"]["y"] for block in course["blocks"])) - 4
    env_config = {"hop_ticks": args.hop_ticks, "fall_below_y": fall_below,
                  "variable_holds": args.hold, "progress_weight": args.progress_weight,
                  "crouch_penalty": args.crouch_penalty, "center_weight": args.center_weight,
                  "launch_weight": args.launch_weight, "fall_penalty": args.fall_penalty,
                  "landing_weight": args.landing_weight,
                  "practice_lookback": args.practice_lookback,
                  "reset_seed": args.seed}
    args.out.mkdir(parents=True, exist_ok=False)
    write_bytes(args.out / "course.json", raw)
    start = perf_counter()
    resource_dir = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    horizon_dir = Path(os.environ.get("HORIZON_DIR", PROJECT / "minecraft/horizon"))
    if not horizon_dir.is_dir() and "HORIZON_DIR" not in os.environ:
        horizon_dir = PROJECT.parent / "horizon"
    archive = ArrivalArchive() if args.ppo_windows and args.practice else None
    if args.practice_archive:
        archive = ArrivalArchive.from_json(json.loads(args.practice_archive.read_bytes()))
    with ExitStack() as stack:
        snapshot, physics = stack.enter_context(physics_snapshot(resource_dir))
        shared = dict(env_config, resources=load_snapshot(Resources, snapshot))
        train_batch = StagedBatch(raw.decode("utf-8"), args.slots, archive=archive,
                                  practice_probability=args.practice, **shared)
        env = ParkourVecEnv(train_batch)
        stack.callback(env.close)
        evaluation_batch = StagedBatch(raw.decode("utf-8"), args.slots, record=True, **shared)
        stack.callback(evaluation_batch.close)
        model = (TimedPPO.load(args.checkpoint, env=env, device="cpu") if args.checkpoint
                 else make_model(env, args.seed))
        model.set_random_seed(args.seed)
        memory = collector_for_imitation = imitation_optimizer = None
        if args.self_imitation_updates:
            memory = PolicyPrefixMemory()
            collector_for_imitation = StagedBatch(raw.decode("utf-8"), args.slots, **shared)
            stack.callback(collector_for_imitation.close)
            imitation_optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.self_imitation_lr)
            imitation_rng = np.random.default_rng(args.seed + 20000)
        collected_ticks = 0
        if args.practice_prefill:
            collector = StagedBatch(raw.decode("utf-8"), args.slots, record=True, archive=archive, **shared)
            stack.callback(collector.close)
            rows, _, _ = evaluate(model, collector, args.practice_prefill, args.seed + 10000)
            collected_ticks = collector.native_ticks
            collector.close()
            write_json(args.out / "practice-prefill.json", {
                "method": "continuous attempts by the loaded policy", "seed": args.seed + 10000,
                "ticks": collected_ticks, "episodes": len(rows),
                "archived_arrivals": {key: len(value) for key, value in archive.stages.items()},
            })
        demo_ticks = 0
        if args.demo:
            teacher = StagedBatch(raw.decode("utf-8"), 1, archive=archive, **shared)
            stack.callback(teacher.close)
            teacher.set_depth(teacher.stage_count)
            obs, actions = demonstrations(teacher, args.demo, args.seed)
            demo_ticks = teacher.native_ticks
        else:
            obs = actions = None

        train_batch.set_depth(args.depth or (1 if args.curriculum else train_batch.stage_count))
        settings = {
            **vars(args), **env_config, "training_depth": train_batch.depth,
            "course_sha256": digest(raw), "native_sha256": digest(Path(_native.__file__).read_bytes()),
            "code_revision": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
            "horizon_revision": check_output(
                ["git", "-C", str(horizon_dir), "rev-parse", "HEAD"], text=True,
            ).strip(),
            "runner_sha256": digest(Path(__file__).read_bytes()), "physics": physics,
            "demonstrations": [{"path": str(path.resolve()), "sha256": digest(path.read_bytes())}
                               for path in args.demo],
            "demonstration_ticks": demo_ticks,
            "practice_prefill_ticks": collected_ticks,
            "practice_archive_sha256": digest(args.practice_archive.read_bytes()) if args.practice_archive else None,
            "source_checkpoint_sha256": digest(args.checkpoint.read_bytes()) if args.checkpoint else None,
            "packages": {name: version(name) for name in ("stable-baselines3", "torch", "numpy", "gymnasium")},
            "ppo": {"batch_size": model.batch_size, "n_steps": model.n_steps, "n_epochs": model.n_epochs,
                    "gamma": model.gamma, "gae_lambda": model.gae_lambda, "ent_coef": model.ent_coef,
                    "learning_rate": model.learning_rate, "net_arch": model.policy.net_arch},
        }
        settings = json.loads(json.dumps(settings, default=str))
        settings["config_sha256"] = digest(json.dumps(settings, sort_keys=True).encode())
        write_json(args.out / "config.json", settings)
        evidence = Evidence(args.out, args.replay_root, raw, args.label, train_batch)
        index = 0
        last_checkpoint = None
        loss = None

        def checkpoint(phase, update):
            nonlocal index, last_checkpoint
            rehearsal_ticks = collector_for_imitation.native_ticks if collector_for_imitation else 0
            last_checkpoint = evidence.evaluate(model, evaluation_batch, settings, index,
                                                phase, update, start, loss, rehearsal_ticks=rehearsal_ticks)
            if archive is not None:
                write_json(args.out / "arrivals.json", archive.to_json())
            index += 1

        def stop_reason():
            if (args.out / "stop.requested").exists():
                return "stop requested"
            if args.deadline_utc and datetime.now(timezone.utc) >= args.deadline_utc:
                return "deadline"
            if (last_checkpoint and not args.continue_after_target
                    and last_checkpoint["greedy_finish"] and last_checkpoint["sampled_finish_rate"] >= 0.8):
                return "target met"
            return None

        def advance_depth():
            if not args.curriculum:
                return
            depth = train_batch.depth
            rates = last_checkpoint["ordered_landing_rates"]
            while depth < train_batch.stage_count:
                greedy_ok = args.sample_stage_pass or depth <= last_checkpoint["greedy_landings"]
                if rates[depth - 1] < args.stage_pass_rate or not greedy_ok:
                    break
                depth += 1
            if depth != train_batch.depth:
                log(args.out / "curriculum.jsonl", {
                    "checkpoint": last_checkpoint["checkpoint"], "old_depth": train_batch.depth,
                    "new_depth": depth, "native_ticks": train_batch.native_ticks,
                })
                train_batch.set_depth(depth)
                model.set_env(env, force_reset=True)

        def collect_rehearsal(window):
            if memory is None:
                return
            depths = {max(1, train_batch.depth - 1), train_batch.depth}
            groups = 2
            if args.self_imitation_full_course:
                depths.add(train_batch.stage_count)
                groups = 3
            seed = args.seed + 21000 + (args.self_imitation_samples + 1) * (groups * window)
            for index, depth in enumerate(sorted(depths)):
                row = memory.collect(model, collector_for_imitation, depth, args.self_imitation_samples,
                                     seed + index * (args.self_imitation_samples + 1))
                log(args.out / "self-imitation.jsonl", {"window": window, **row})

        checkpoint("initial", 0)
        if args.demo:
            optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.clone_lr)
            for update in range(1, args.clone_updates + 1):
                if stop_reason():
                    break
                loss = clone_update(model.policy, optimizer, obs, actions)
                if update % args.clone_every == 0 or update == args.clone_updates or stop_reason():
                    checkpoint("cloning", update)
        loss = None
        advance_depth()
        collect_rehearsal(0)
        for window in range(1, args.ppo_windows + 1):
            if stop_reason():
                break
            stats = model.learn_window(model.n_steps * env.num_envs, env,
                                       callback=RecordDurations(adaptive_entropy=True))
            for _ in range(args.self_imitation_updates):
                rehearsal = memory.batch(imitation_rng)
                if rehearsal is not None:
                    clone_update(model.policy, imitation_optimizer, *rehearsal)
            log(args.out / "training-updates.jsonl",
                {**stats, "native_ticks": train_batch.native_ticks, "window": window})
            if window % args.ppo_every == 0 or window == args.ppo_windows or stop_reason():
                checkpoint("ppo", window)
                advance_depth()
                if not stop_reason():
                    collect_rehearsal(window)
        write_json(args.out / "summary.json", {
            "status": stop_reason() or "budget complete", "seconds": perf_counter() - start,
            "best": evidence.best, "last": last_checkpoint, "first_finish": evidence.first_finish,
            "self_imitation_ticks": collector_for_imitation.native_ticks if collector_for_imitation else 0,
        })


if __name__ == "__main__":
    run(read_args())
