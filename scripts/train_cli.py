#!/usr/bin/env python3
"""Native Windows controller for detached, single-course full-map PPO runs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from math import floor, isfinite, prod
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import traceback
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from best_recording import geometry_hash, immutable_bytes
from train_report import read_json, run_status, write_json, write_report
import process_lock as fcntl
from replay_retention import POLICY
from resume_archive import archive_bytes, archive_json, resume_source
import rl_config
from safe_files import read_course_file
from studio_config import canonical_profile_id, profiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "artifacts/training"
DEFAULT_RESOURCES = ROOT / "minecraft/resources/26.3"
STARTUP_SECONDS = 15


def windows_python():
    # CPython's venv redirector starts another process without our creation flags.
    # Use its underlying runtime and the same venv selection variable it sets.
    executable = getattr(sys, "_base_executable", None)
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


def validate_custom_geometry(course):
    blocks = course.get("blocks")
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 8192:
        raise ValueError("custom courses require between 1 and 8192 blocks")
    try:
        axes = [[block["position"][axis] for block in blocks] for axis in "xyz"]
    except (KeyError, TypeError):
        raise ValueError("expected integer course v1 block coordinates") from None
    if not all(type(value) is int for axis in axes for value in axis):
        raise ValueError("expected integer course v1 block coordinates")
    sides = [max(axis) - min(axis) + 1 for axis in axes]
    if max(sides) > 64 or prod(sides) > 16384:
        raise ValueError("custom course block box exceeds 64 blocks per axis or 16384 cells")
    return axes


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def budget_flags(parser):
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=nonnegative, help="time limit in seconds (0 disables it)")
    duration.add_argument("--unlimited", action="store_const", const=0, dest="seconds",
                          help="run without a time limit")
    parser.add_argument("--steps", type=positive, help="maximum additional training ticks across all slots")


def find_run(path, root, *, resolve=True):
    if path is None:
        path = max((p for p in root.glob("run-*") if (p / "config.json").is_file()), default=None)
    if path is None or not (path / "config.json").is_file():
        raise ValueError(f"no training run found at {path or root}")
    return path.resolve() if resolve else path.absolute()


def resolve_cli_start(args, parsed):
    axes = validate_custom_geometry(parsed)
    fall_below_y = float(min(floor(parsed["spawn"]["position"][1]), min(axes[1])) - 4)
    if not isfinite(fall_below_y):
        raise ValueError("course fall cutoff must be finite")
    values = {
        "training.seconds": "null" if args.seconds == 0 else args.seconds,
        "training.steps": args.steps,
        "training.seed": args.seed,
        "training.envs": args.envs,
        "training.record_attempts": "true" if args.record_attempts else None,
        "training.evaluation.every_ticks": args.eval_every,
        "training.evaluation.every_seconds": args.eval_seconds,
        "training.evaluation.sampled_episodes": args.eval_samples,
        "task.fall_below_y": fall_below_y,
        "task.max_ticks": args.episode_ticks,
    }
    overrides = [f"{key}={value}" for key, value in values.items() if value is not None]
    return rl_config.resolve(rl_config.compose_config(args.profile, overrides))


def launch(args, parent=None, *, on_create=None, lifetime_lock=None, course_sha256=None, expected_course_id=None):
    if parent:
        source = resume_source(parent, args.checkpoint_ticks, trusted=args.trust_local_archive)
        status = run_status(parent)
        if status["active"]:
            raise ValueError("stop the source run and wait for it to exit before resuming")
        config = archive_json(archive_bytes(parent, "config.json"))
        payload = rl_config.read_run(parent, config)
        config["seed"] = (config["seed"] + 1) % (2**32)
        source[rl_config.IDENTITY] = config[rl_config.IDENTITY]
        seconds = (rl_config.compose_config("A1")["training"]["seconds"]
                   if args.seconds is None else args.seconds or None)
        payload["training"].update(seed=config["seed"], seconds=seconds, steps=args.steps)
        resolved = rl_config.resolve(payload)
        config.update(rl_config.projection(payload))
        course = parent / "course.json"
        definition = read_course_file(course)
        parsed = archive_json(definition)
    elif getattr(args, "resolved_config", None) is not None:
        path = args.resolved_config.absolute()
        resolved = archive_bytes(path.parent, path.name, rl_config.MAX_BYTES)
        payload = rl_config.load(resolved, args.config_sha256)
        config: dict[str, Any] = {"schema": 1, **rl_config.projection(payload)}
        source = None
        course = args.course_file
        definition = read_course_file(course)
        parsed = archive_json(definition)
    else:
        course = args.course_file or ROOT / "fixtures/courses" / f"{args.course}.json"
        definition = read_course_file(course)
        parsed = archive_json(definition)
        resolved = resolve_cli_start(args, parsed)
        payload = rl_config.load(resolved, sha256(resolved).hexdigest())
        config: dict[str, Any] = {"schema": 1, **rl_config.projection(payload)}
        source = None

    fingerprint = sha256(definition).hexdigest()
    if course_sha256 is not None and fingerprint != course_sha256:
        raise ValueError(f"course changed after verification: {course}")
    if expected_course_id is not None and parsed.get("id") != expected_course_id:
        raise ValueError("course ID differs from the selected course")
    if not isinstance(parsed.get("id"), str):
        raise ValueError("expected an course v1 ID")
    config.update(
        course_id=parsed["id"],
        resume=source,
        replay_retention=POLICY.copy(),
    )
    config[rl_config.IDENTITY] = sha256(resolved).hexdigest()
    resource_dir = Path(os.environ.get("HORIZON_RESOURCES") or config.get("resources", DEFAULT_RESOURCES)).resolve()
    if not (resource_dir / "horizon-resources.json").is_file():
        raise ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")
    config["resources"] = str(resource_dir)

    if not parent:
        from horizon_parkour import Resources
        from physics_provenance import load_snapshot, physics_snapshot

        with physics_snapshot(resource_dir) as (snapshot, _):
            resources = load_snapshot(Resources, snapshot)
        if config["task_version"] == "staged_parkour_v1":
            from horizon_parkour.experimental_rewards import reward_coefficients
            from horizon_parkour.staged import StagedBatch
            StagedBatch(
                definition.decode("utf-8"), 1, resources=resources,
                variable_holds=False, hop_ticks=config["episode"]["max_ticks"],
                fall_below_y=config["episode"]["fall_below_y"],
                fixed_opening_yaw=False,
                **reward_coefficients(config["reward_version"], config["reward"]),
            ).close()
        else:
            from horizon_parkour.full_map import FullMapBatch
            FullMapBatch(
                definition.decode("utf-8"), 1, resources=resources,
                task=config["task_version"], reward_version=config["reward_version"],
                reward_overrides=config["reward"], force_forward=config.get("force_forward", False),
                termination_version=config["termination_version"], **config["episode"],
            ).close()

    geometry = geometry_hash(parsed)
    if parent and (config.get("course_sha256", fingerprint) != fingerprint
                   or config.get("geometry_sha256", geometry) != geometry):
        raise ValueError("source course differs from its frozen hashes")
    config.update(course_sha256=fingerprint, geometry_sha256=geometry)
    if config["steps"] is not None and config["steps"] < config["envs"]:
        raise ValueError("the step limit must allow at least one synchronous tick")
    args.root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = Path(tempfile.mkdtemp(prefix=f"run-{stamp}-", dir=args.root)).resolve()
    with (run / "worker.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            (run / "course.json").write_bytes(definition)
            write_json(run / "state.json", {"status": "starting", "ticks": 0, "seconds": 0})
            immutable_bytes(run / rl_config.RESOLVED, resolved)
            write_json(run / "config.json", config)
            versioned_env = {
                rl_config.LAUNCH_IDENTITY: config[rl_config.IDENTITY],
                rl_config.LAUNCH_SETTINGS: rl_config.settings_identity(config),
            }
            with (run / "train.log").open("ab", buffering=0) as log:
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
                    creationflags=0x01000208, close_fds=True, env=env,
                )
                try:
                    wait_windows_ready(child, run, launch_id, deadline)
                    if on_create is not None:
                        on_create(run)
                except BaseException:
                    (run / "stop.requested").touch(exist_ok=True)
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=5)
                    raise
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


def worker(run):
    state_path = run / "state.json"
    try:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        from train_worker import train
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
    return 0


def open_report(path):
    os.startfile(str(path))
    return 0


def parser_for_commands():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="start a PPO run from a managed training profile")
    budget_flags(start)
    start.add_argument("--profile", choices=profiles(), type=canonical_profile_id, default="A1",
                       help="managed training profile (default A1)")
    course = start.add_mutually_exclusive_group()
    course.add_argument("--course", default="six-jump", help="fixture name under fixtures/courses/ (default six-jump)")
    course.add_argument("--course-file", type=Path, help="validated exported course v1 JSON")
    start.add_argument("--episode-ticks", type=positive, default=None, help="episode tick limit (1..1200)")
    start.add_argument("--record-attempts", action="store_true", help="publish the bounded live attempt feed")
    start.add_argument("--envs", type=positive)
    start.add_argument("--seed", type=int)
    start.add_argument("--eval-every", type=positive, metavar="TICKS")
    start.add_argument("--eval-seconds", type=positive)
    start.add_argument("--eval-samples", type=positive)

    versioned = sub.add_parser("start-config", help="start from canonical JSON and its SHA-256")
    versioned.add_argument("resolved_config", type=Path)
    versioned.add_argument("config_sha256")
    versioned.add_argument("--course-file", required=True, type=Path, help="validated course v1 JSON")

    for name, help_text in (
        ("status", "show training progress"),
        ("stop", "request a safe stop"),
        ("report", "regenerate the standalone HTML"),
        ("open", "open the report in the host browser"),
        ("resume", "start a new run from the source run's latest checkpoint"),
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
        if name == "reconcile":
            command.add_argument("--restore-missing-heads", action="store_true",
                                 help="restore a missing head from its verified backup in an interrupted or failed run")
    for command in sub.choices.values():
        command.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                             help="experiment directory (default artifacts/training)")
    return parser


def windows_worker(run, launch_id, deadline, prefix, paths):
    from contextlib import ExitStack
    try:
        with ExitStack() as stack:
            if Path(sys.prefix).resolve() != Path(prefix).resolve():
                raise RuntimeError("detached worker did not preserve the Python environment")
            def cancelled():
                return (run / "stop.requested").exists()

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
        print(f"parkour training: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
