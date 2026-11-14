#!/usr/bin/env python3
"""Native local controller for detached, single-course PPO runs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from math import floor, prod
import process_lock as fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback
from uuid import uuid4
from time import monotonic, sleep
from safe_files import read_course_file
from migration_paths import historical_path
from resume_archive import archive_bytes, archive_json, resume_source

from best_recording import geometry_hash, immutable_bytes
import rl_config
from overnight_report import read_json, read_rows, run_status, write_json, write_report
from replay_retention import POLICY

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "artifacts/six-jump"
COURSES = ("six-jump", "ceiling-two-jump")
ROUTE_PROFILE = "six-jump-route"
DEFAULT_RESOURCES = ROOT / ".local/m7a-graphics"
VIEWER = ROOT / ("target/release/replay-viewer.exe" if os.name == "nt" else "target/release/replay-viewer")
MAX_COURSE_BYTES = 4 * 1024 * 1024
STARTUP_SECONDS = 15


def windows_python():
    # CPython's venv redirector starts another process without our creation flags.
    # Use its underlying runtime and the same venv selection variable it sets.
    executable = sys._base_executable
    if not executable or not Path(executable).is_file():
        raise RuntimeError("cannot locate the base Python interpreter")
    env = {**os.environ, "__PYVENV_LAUNCHER__": sys.executable}
    return executable, env


def wait_windows_ready(child, run, launch_id, deadline):
    while True:
        if child.poll() is not None:
            raise RuntimeError(f"training worker exited during startup: {run / 'train.log'}")
        try:
            ready = read_json(run / "worker.ready")
        except FileNotFoundError:
            ready = None
        if ready == {"pid": child.pid, "launch_id": launch_id}:
            return
        if monotonic() >= deadline:
            raise TimeoutError("training worker did not acknowledge its lifetime locks")
        sleep(0.025)



def custom_config(args, definition, resources, expected_id):
    from horizon_parkour import ParkourBatch
    from horizon_parkour.custom_course import (
        ACTION_VERSION, AWAY_REWARD_VERSION, REWARD_VERSION, ControlRewards, GoalRewards, schemas,
    )
    from horizon_parkour import route_course
    from horizon_parkour.six_jump import Rewards

    course = json.loads(definition)
    if not isinstance(course, dict):
        raise ValueError("expected an M1 course object")
    if expected_id is not None and course.get("id") != expected_id:
        raise ValueError(f"export ID must match the selected course name {expected_id!r}")
    requested = args.custom_profile == "m9a"
    ordered = args.custom_profile == ROUTE_PROFILE
    away = args.away_reward
    if away is None:
        away = -0.01 if args.custom_profile == "legacy" else 0.0
    if away != 0 and args.custom_profile != "legacy":
        raise ValueError("a nonzero --away-reward requires --custom-profile legacy")
    coefficients = {key: getattr(args, f"{key}_reward") for key in ("finish", "progress", "fell", "timeout")}
    if ordered:
        if not course.get("route"):
            raise ValueError("six-jump-route requires explicit intermediate targets in course.route")
        if args.tick_reward not in (None, 0.0):
            raise ValueError("six-jump-route has no per-tick reward")
        rewards = Rewards(landing=args.landing_reward, **coefficients)
        versions = {"reward_version": route_course.REWARD_VERSION,
                    "action_version": route_course.ACTION_VERSION,
                    "observation_version": route_course.OBSERVATION_VERSION}
    else:
        if args.landing_reward != 1.0:
            raise ValueError("goal-distance courses have no intermediate landing reward")
        reward_type = ControlRewards if requested else GoalRewards
        tick = -0.0001 if args.tick_reward is None else args.tick_reward
        rewards = reward_type(away=away, tick=tick, **coefficients)
        versions = {"reward_version": REWARD_VERSION if requested else AWAY_REWARD_VERSION,
                    "action_version": ACTION_VERSION if requested else 4}
        _, versions["observation_version"] = schemas(versions)
    if args.episode_ticks > 1200:
        raise ValueError("custom episode ticks must be within 1..1200")
    axes = validate_custom_geometry(course)
    # Native M1 parsing, block registry and spawn-hitbox checks run before detaching.
    try:
        batch = ParkourBatch([definition.decode("utf-8")], resources=resources,
                             action_version=versions["action_version"])
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"cannot train on the selected M1 course: {error}") from error
    batch.close()
    lowest = min(floor(course["spawn"]["position"][1]), min(axes[1]))
    return {
        "course_id": course["id"], **versions, "reward": vars(rewards),
        "episode": {"max_ticks": args.episode_ticks, "fall_below_y": float(lowest - 4)},
    }


def validate_custom_geometry(course):
    blocks = course.get("blocks")
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 8192:
        raise ValueError("custom courses require between 1 and 8192 blocks")
    try:
        axes = [[block["position"][axis] for block in blocks] for axis in "xyz"]
    except (KeyError, TypeError):
        raise ValueError("expected integer M1 block coordinates") from None
    if not all(type(value) is int for axis in axes for value in axis):
        raise ValueError("expected integer M1 block coordinates")
    sides = [max(axis) - min(axis) + 1 for axis in axes]
    if max(sides) > 64 or prod(sides) > 16384:
        raise ValueError("custom course block box exceeds 64 blocks per axis or 16384 cells")
    return axes


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def budget_flags(parser):
    parser.add_argument("--seconds", type=positive, default=8 * 60 * 60)
    parser.add_argument("--steps", type=positive, help="maximum additional training ticks across all slots")


def config_for(args):
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    if args.envs * args.rollout < 2:
        raise ValueError("PPO requires at least two ticks in a rollout")
    rollout_ticks = args.envs * args.rollout
    batch_size = min(256, rollout_ticks)
    if rollout_ticks % batch_size:
        raise ValueError("envs Ã— rollout must be divisible by the minibatch size (up to 256)")
    return {
        "schema": 1, "course_id": args.course or "six-jump",
        "record_attempts": args.record_attempts,
        "replay_retention": POLICY.copy(),
        "seed": args.seed, "envs": args.envs,
        "episode": {"max_ticks": 200, "fall_below_y": 60.0},
        "ppo": {
            "n_steps": args.rollout, "batch_size": batch_size, "n_epochs": 4,
            "learning_rate": 0.0003, "gamma": 0.995, "gae_lambda": 0.95,
            "clip_range": 0.2, "ent_coef": 0.015, "policy_kwargs": {"net_arch": [128, 128]},
        },
        "reward": {key: getattr(args, key + "_reward")
                   for key in ("landing", "finish", "progress", "fell", "timeout")},
        "evaluation": {"every_ticks": args.eval_every, "every_seconds": args.eval_seconds,
                       "sampled_episodes": args.eval_samples, "policy_seed": 61337, "world_seed": 92611},
    }


def find_run(path, root, *, resolve=True):
    if path is None:
        path = max((p for p in root.glob("run-*") if (p / "config.json").is_file()), default=None)
    if path is None or not (path / "config.json").is_file():
        raise ValueError(f"no overnight run found at {path or root}")
    return path.resolve() if resolve else path.absolute()


def launch(args, parent=None, *, on_create=None, lifetime_lock=None, course_sha256=None, expected_course_id=None):
    resolved = None
    if parent:
        source = resume_source(parent, args.checkpoint_ticks, trusted=args.trust_local_archive,
                               allow_legacy=args.allow_legacy_physics)
        status = run_status(parent)
        if status["active"]:
            raise ValueError("stop the source run and wait for it to exit before resuming")
        config = archive_json(archive_bytes(parent, "config.json"))
        payload = rl_config.read_run(parent, config)
        config["seed"] = (config["seed"] + 1) % (2**32)
        if payload is not None:
            source[rl_config.IDENTITY] = config[rl_config.IDENTITY]
            payload["training"].update(seed=config["seed"], seconds=args.seconds, steps=args.steps)
            resolved = rl_config.resolve(payload)
        course = parent / "course.json"
    elif getattr(args, "resolved_config", None) is not None:
        path = args.resolved_config.absolute()
        resolved = archive_bytes(path.parent, path.name, rl_config.MAX_BYTES)
        payload = rl_config.load(resolved, args.config_sha256)
        config = {"schema": 1, **rl_config.projection(payload)}
        args.seconds, args.steps = config["seconds"], config["steps"]
        source = None
        named = payload["task"]["version"] == rl_config.NAMED_TASK
        if named != (args.course_file is None):
            raise ValueError("named-route tasks use a named fixture, and custom tasks require --course-file")
        if named:
            expected_course_id = args.course or "six-jump"
            course = ROOT / "fixtures/courses" / f"{expected_course_id}.json"
        else:
            course = args.course_file
    else:
        if args.custom_profile == ROUTE_PROFILE and args.course_file is None:
            raise ValueError("six-jump-route requires --course-file")
        config = config_for(args)
        course = args.course_file or ROOT / "fixtures/courses" / f"{config['course_id']}.json"
        source = None

    definition = read_course_file(course)
    fingerprint = sha256(definition).hexdigest()
    if course_sha256 is not None and fingerprint != course_sha256:
        raise ValueError(f"course changed after verification: {course}")
    config.update(seconds=args.seconds, steps=args.steps, resume=source, replay_retention=POLICY.copy())
    resource_dir = Path(os.environ.get("HORIZON_RESOURCES") or
                        historical_path(config.get("resources", DEFAULT_RESOURCES))).resolve()
    if not (resource_dir / "horizon-resources.json").is_file():
        raise ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")
    config["resources"] = str(resource_dir)
    parsed = json.loads(definition) if resolved is None else archive_json(definition)
    if resolved is not None:
        if expected_course_id is not None and parsed.get("id") != expected_course_id:
            raise ValueError("course ID differs from the selected course")
        if not isinstance(parsed.get("id"), str):
            raise ValueError("expected an M1 course ID")
        config["course_id"] = parsed["id"]
        config[rl_config.IDENTITY] = sha256(resolved).hexdigest()
    if not parent and args.course_file:
        from horizon_parkour import Resources
        from physics_provenance import load_snapshot, physics_snapshot
        with physics_snapshot(resource_dir) as (snapshot, _):
            resources = load_snapshot(Resources, snapshot)
        if resolved is None:
            config.update(custom_config(args, definition, resources, expected_course_id))
        else:
            from horizon_parkour import ParkourBatch
            from horizon_parkour.full_map import FullMapBatch
            from horizon_parkour.route_course import REWARD_VERSION as ORDERED_REWARD
            if config.get("policy_version") == rl_config.FULL_MAP_POLICY:
                FullMapBatch(definition.decode("utf-8"), 1, resources=resources,
                             task=config["task_version"], reward_version=config["reward_version"],
                             termination_version=config.get("termination_version"), **config["episode"]).close()
            else:
                if config["reward_version"] == ORDERED_REWARD and not parsed.get("route"):
                    raise ValueError("marked-route task requires explicit intermediate targets in course.route")
                validate_custom_geometry(parsed)
                ParkourBatch([definition.decode("utf-8")], resources=resources,
                             action_version=config["action_version"], **config["episode"]).close()
    geometry = geometry_hash(parsed)
    if parent and (config.get("course_sha256", fingerprint) != fingerprint
                   or config.get("geometry_sha256", geometry) != geometry):
        raise ValueError("source course differs from its frozen hashes")
    config.update(course_sha256=fingerprint, geometry_sha256=geometry)
    if args.steps is not None and args.steps < config["envs"]:
        raise ValueError("the step limit must allow at least one synchronous tick")
    args.root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = Path(tempfile.mkdtemp(prefix=f"run-{stamp}-", dir=args.root)).resolve()
    with (run / "worker.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            (run / "course.json").write_bytes(definition)
            write_json(run / "state.json", {"status": "starting", "ticks": 0, "seconds": 0})
            if resolved is not None:
                immutable_bytes(run / rl_config.RESOLVED, resolved)
            write_json(run / "config.json", config)
            versioned_env = {} if resolved is None else {
                rl_config.LAUNCH_IDENTITY: config[rl_config.IDENTITY],
                rl_config.LAUNCH_SETTINGS: rl_config.settings_identity(config),
            }
            if on_create is not None and os.name != "nt":
                on_create(run)
            fds = (lock.fileno(),)
            if lifetime_lock is not None:
                fds += (lifetime_lock.fileno(),)
            with (run / "train.log").open("ab", buffering=0) as log:
                if os.name == "nt":
                    # Keep the controller transaction locked until the child owns
                    # both lifetime locks. Windows locks cannot be inherited.
                    executable, env = windows_python()
                    env.update(versioned_env)
                    launch_id = uuid4().hex
                    deadline = monotonic() + STARTUP_SECONDS
                    paths = [str(run / "worker.lock")]
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    if lifetime_lock is not None:
                        paths.append(str(Path(lifetime_lock.name).resolve()))
                        fcntl.flock(lifetime_lock, fcntl.LOCK_UN)
                    child = subprocess.Popen(
                        [executable, "-u", __file__, "_windows_worker", str(run),
                         launch_id, str(deadline), sys.prefix, *paths],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                        # Detached, new process group, outside the controller's job.
                        # A job that forbids breakaway must fail rather than silently
                        # tying training to its controller's lifetime.
                        creationflags=0x01000208, close_fds=True, env=env,
                    )
                    try:
                        wait_windows_ready(child, run, launch_id, deadline)
                        if on_create is not None:
                            on_create(run)
                    except BaseException:
                        (run / "stop.requested").touch(exist_ok=True)
                        # This handle belongs to this launch, never a recorded PID.
                        if child.poll() is None:
                            child.terminate()
                        child.wait(timeout=5)
                        raise
                else:
                    subprocess.Popen(
                        [sys.executable, "-u", __file__, "_worker", str(run), *map(str, fds)],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                        start_new_session=True, pass_fds=fds,
                        env={**os.environ, **versioned_env} if versioned_env else None,
                    )
        except Exception as error:
            write_json(run / "state.json", {"status": "failed", "error": str(error)})
            raise
    return run


def request_stop(run):
    with (run / "worker.lock").open("r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            flag = run / "stop.requested"
            try:
                fd = os.open(flag, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            except FileExistsError:
                metadata = flag.lstat()
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                    raise ValueError("unsafe stop.requested file")
            else:
                os.close(fd)
            return True
        return False


def worker(run, *lock_fds):
    # The detached worker owns the inherited flocks for its entire lifetime.
    for fd in lock_fds:
        os.set_inheritable(fd, False)
    state_path = run / "state.json"
    try:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        from overnight_train import train
        train(run)
        write_report(run, ROOT)
    except BaseException as error:
        traceback.print_exc()
        state = read_json(state_path)
        write_json(state_path, {**state, "status": "failed", "error": str(error),
                                "error_kind": getattr(error, "error_kind", "worker_failure")})
        try:
            write_report(run, ROOT)
        except Exception:
            traceback.print_exc()
        return 1
    finally:
        for fd in lock_fds:
            os.close(fd)
    return 0


def open_report(path):
    if os.name == "nt":
        os.startfile(str(path))
        return 0
    if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
        windows_path = subprocess.check_output(["wslpath", "-w", path], text=True).strip()
        # Explorer can return 1 when it dispatches successfully to an existing window.
        return 0 if subprocess.call(["explorer.exe", windows_path]) in (0, 1) else 1
    return subprocess.call(["xdg-open", path])


def watch(args, run):
    config = read_json(run / "config.json")
    row = None
    for candidate in read_rows(run / "replays.jsonl"):
        if args.attempt in candidate["roles"] or args.attempt == Path(candidate["trace"]).stem:
            row = candidate
    if config.get("replay_retention") == POLICY:
        from reconcile_recordings import HEADS, TRAINING, read_manifest, verified_bytes
        if row is None:
            for name, aliases in zip(HEADS, ({"live_best", "deepest"}, {"live_latest"})):
                try:
                    head = read_manifest(run / name)
                except FileNotFoundError:
                    continue
                if args.attempt == head["id"] or args.attempt in aliases:
                    row = head
                    break
        if row is None and (match := TRAINING.fullmatch(args.attempt)):
            episode = int(match[1])
            if episode > 0 and args.attempt == f"train-{episode:08}":
                try:
                    head = read_manifest(run / "latest-attempt.json")
                except FileNotFoundError:
                    pass
                else:
                    offset = head["episode"] - episode
                    if episode <= head["retired_through"]:
                        raise ValueError(f"{args.attempt} is outside the retained attempt window")
                    if 0 <= offset < POLICY["recent_attempts"] and head["available_attempts"] & (1 << offset):
                        row = read_manifest(run / "attempts" / f"{args.attempt}.json")
                        if row["id"] != args.attempt:
                            raise ValueError("attempt manifest identity mismatch")
        if row is not None:
            path = f"replays/{row['id']}.json"
            if row["trace"] != path or Path(path).name != f"{row['id']}.json":
                raise ValueError("unexpected managed replay path")
            verified_bytes(run / path, row["trace_sha256"], POLICY["trace_bytes"])
    if row is None:
        raise ValueError(f"no saved replay for {args.attempt!r} in {run}")
    env = {**os.environ, "HORIZON_RESOURCES": config["resources"]}
    command = [VIEWER, "--course", run / "course.json", "--trace", run / row["trace"], "--camera", "fixed"]
    if args.snapshot:
        command.extend(["--snapshot", *args.snapshot])
    return subprocess.call(command, env=env)


def parser_for_commands():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="start a randomly initialized policy")
    budget_flags(start)
    course = start.add_mutually_exclusive_group()
    course.add_argument("--course", choices=COURSES, help="named fixture (default six-jump)")
    course.add_argument("--course-file", type=Path, help="validated exported M1 course JSON")
    start.add_argument("--episode-ticks", type=positive, default=600, help="custom course timeout")
    start.add_argument("--record-attempts", action="store_true", help="publish the bounded live attempt feed")
    start.add_argument("--custom-profile", choices=("m9a", "legacy", "reward-only", ROUTE_PROFILE), default="m9a",
                       help="custom course controls and rewards (default m9a)")
    start.add_argument("--envs", type=positive, default=8)
    start.add_argument("--rollout", type=positive, default=256)
    start.add_argument("--seed", type=int, default=20261107)
    start.add_argument("--eval-every", type=positive, default=131072, metavar="TICKS")
    start.add_argument("--eval-seconds", type=positive, default=300)
    start.add_argument("--eval-samples", type=positive, default=15)
    for name, default in (("landing", 1.0), ("finish", 10.0), ("progress", 0.1),
                          ("fell", -0.2), ("timeout", -0.2), ("tick", None), ("away", None)):
        start.add_argument(f"--{name}-reward", type=float, default=default)
    versioned = sub.add_parser("start-config", help="start from canonical JSON and its SHA-256")
    versioned.add_argument("resolved_config", type=Path)
    versioned.add_argument("config_sha256")
    course = versioned.add_mutually_exclusive_group()
    course.add_argument("--course", choices=COURSES, help="named-route fixture (default six-jump)")
    course.add_argument("--course-file", type=Path, help="M1 course for a custom task")
    for name, help_text in (
        ("status", "show training progress"), ("stop", "request a safe stop"),
        ("report", "regenerate the standalone HTML"), ("open", "open the report in the host browser"),
        ("resume", "start a new run from the source run's latest checkpoint"),
        ("watch", "play an archived attempt in Horizon"),
        ("reconcile", "inspect artifacts of an inactive managed run without changing them"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run", type=Path, nargs="?", help="run directory (defaults to newest)")
        if name == "resume":
            budget_flags(command)
            command.add_argument("--trust-local-archive", action="store_true",
                                 help="required: attest you trust the local archive and its executable SB3 checkpoint")
            command.add_argument("--checkpoint-ticks", type=int,
                                 help="select a checkpoint by trained ticks (default latest published)")
            command.add_argument("--allow-legacy-physics", action="store_true",
                                 help="allow a historical archive with only partial physics provenance")
        if name == "watch":
            command.add_argument("--attempt", default="deepest", help="replay role or exact trace ID")
            command.add_argument("--snapshot", nargs=2, metavar=("TICK", "PNG"))
        if name == "reconcile":
            command.add_argument("--restore-missing-heads", action="store_true",
                                 help="restore a missing head from its verified backup in an interrupted or failed run")
    for command in sub.choices.values():
        command.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                             help="experiment directory (default artifacts/six-jump)")
    return parser


def windows_worker(run, launch_id, deadline, prefix, paths):
    from contextlib import ExitStack
    try:
        with ExitStack() as stack:
            if Path(sys.prefix).resolve() != Path(prefix).resolve():
                raise RuntimeError("detached worker did not preserve the Python environment")
            cancelled = lambda: (run / "stop.requested").exists()
            for path in paths:
                lock = stack.enter_context(Path(path).open("r+b"))
                fcntl.acquire_until(lock, deadline, cancelled)
            if cancelled() or monotonic() >= deadline:
                raise TimeoutError("worker startup cancelled or expired")
            write_json(run / "worker.ready", {"pid": os.getpid(), "launch_id": launch_id})
            return worker(run)
    except BaseException as error:
        traceback.print_exc()
        state = read_json(run / "state.json")
        write_json(run / "state.json", {**state, "status": "failed", "error": str(error)})
        return 1


def main():
    if len(sys.argv) in (7, 8) and sys.argv[1] == "_windows_worker":
        return windows_worker(Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6:])
    if len(sys.argv) in (4, 5) and sys.argv[1] == "_worker":
        return worker(Path(sys.argv[2]), *map(int, sys.argv[3:]))
    args = parser_for_commands().parse_args()
    try:
        if args.command in ("start", "start-config"):
            print(launch(args))
            return 0
        run = find_run(args.run, args.root, resolve=args.command != "resume")
        match args.command:
            case "resume":
                print(launch(args, run))
            case "status":
                status = run_status(run)
                print(run)
                print(json.dumps(status, indent=2, sort_keys=True))
                return int(status["status"] in {"failed", "interrupted"})
            case "stop":
                if request_stop(run):
                    print(f"Stop requested for {run}. Check status for finalization.")
                else:
                    print(f"Run is inactive: {run}")
            case "report":
                print(write_report(run, ROOT))
            case "open":
                return open_report(write_report(run, ROOT))
            case "watch":
                return watch(args, run)
            case "reconcile":
                from reconcile_recordings import inspect_run
                corrupt = False

                def emit(path, status, detail):
                    nonlocal corrupt
                    corrupt |= status == "corrupt"
                    print(json.dumps({"path": path, "status": status, "detail": detail}))

                inspect_run(run, emit, restore_missing_heads=args.restore_missing_heads)
                return int(corrupt)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"overnight: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
