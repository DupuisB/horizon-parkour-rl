#!/usr/bin/env python3
"""Linux/WSL controller for detached, single-course PPO runs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback

from overnight_report import read_json, read_rows, run_status, write_json, write_report

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "artifacts/six-jump"
COURSES = ("six-jump", "ceiling-two-jump")
DEFAULT_RESOURCES = ROOT / ".local/m7a-graphics"
VIEWER = ROOT / "target/release/replay-viewer"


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
        raise ValueError("envs × rollout must be divisible by the minibatch size (up to 256)")
    return {
        "schema": 1, "course_id": args.course,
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


def find_run(path, root):
    if path is None:
        path = max((p for p in root.glob("run-*") if (p / "config.json").is_file()), default=None)
    if path is None or not (path / "config.json").is_file():
        raise ValueError(f"no overnight run found at {path or root}")
    return path.resolve()


def launch(args, parent=None, *, on_create=None, lifetime_lock=None, course_sha256=None):
    if parent:
        status = run_status(parent)
        if status["active"]:
            raise ValueError("stop the source run and wait for it to exit before resuming")
        checkpoints = list(read_rows(parent / "checkpoints.jsonl"))
        if not checkpoints:
            raise ValueError("the source run has no saved checkpoint")
        config = read_json(parent / "config.json")
        source = {"run": str(parent), **checkpoints[-1]}
        config["seed"] = (config["seed"] + 1) % (2**32)
        course = parent / "course.json"
    else:
        config = config_for(args)
        course = ROOT / "fixtures/courses" / f"{args.course}.json"
        source = None

    definition = course.read_bytes()
    if course_sha256 is not None and sha256(definition).hexdigest() != course_sha256:
        raise ValueError(f"course differs from the verified preset: {course}")
    config.update(seconds=args.seconds, steps=args.steps, resume=source)
    resource_dir = Path(os.environ.get("HORIZON_RESOURCES") or
                        config.get("resources", DEFAULT_RESOURCES)).resolve()
    if not (resource_dir / "horizon-resources.json").is_file():
        raise ValueError("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")
    config["resources"] = str(resource_dir)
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
            write_json(run / "config.json", config)
            if on_create is not None:
                on_create(run)
            fds = (lock.fileno(),)
            if lifetime_lock is not None:
                fds += (lifetime_lock.fileno(),)
            with (run / "train.log").open("ab", buffering=0) as log:
                subprocess.Popen(
                    [sys.executable, "-u", __file__, "_worker", str(run), *map(str, fds)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True, pass_fds=fds,
                )
        except Exception as error:
            write_json(run / "state.json", {"status": "failed", "error": str(error)})
            raise
    return run


def request_stop(run):
    with (run / "worker.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            flag = run / "stop.requested"
            try:
                fd = os.open(flag, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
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
        write_json(state_path, {**state, "status": "failed", "error": str(error)})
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
    if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
        windows_path = subprocess.check_output(["wslpath", "-w", path], text=True).strip()
        # Explorer can return 1 when it dispatches successfully to an existing window.
        return 0 if subprocess.call(["explorer.exe", windows_path]) in (0, 1) else 1
    return subprocess.call(["xdg-open", path])


def watch(args, run):
    config = read_json(run / "config.json")
    rows = list(read_rows(run / "replays.jsonl"))
    row = next((row for row in reversed(rows) if args.attempt in row["roles"]
                or args.attempt == Path(row["trace"]).stem), None)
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
    start.add_argument("--course", choices=COURSES, default="six-jump")
    start.add_argument("--envs", type=positive, default=8)
    start.add_argument("--rollout", type=positive, default=256)
    start.add_argument("--seed", type=int, default=20261107)
    start.add_argument("--eval-every", type=positive, default=131072, metavar="TICKS")
    start.add_argument("--eval-seconds", type=positive, default=300)
    start.add_argument("--eval-samples", type=positive, default=15)
    for name, default in (("landing", 1.0), ("finish", 10.0), ("progress", 0.1),
                          ("fell", -0.2), ("timeout", -0.2)):
        start.add_argument(f"--{name}-reward", type=float, default=default)
    for name, help_text in (
        ("status", "show training progress"), ("stop", "request a safe stop"),
        ("report", "regenerate the standalone HTML"), ("open", "open the report in the host browser"),
        ("resume", "start a new run from the source run's latest checkpoint"),
        ("watch", "play an archived attempt in Horizon"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run", type=Path, nargs="?", help="run directory (defaults to newest)")
        if name == "resume":
            budget_flags(command)
        if name == "watch":
            command.add_argument("--attempt", default="deepest", help="replay role or exact trace ID")
            command.add_argument("--snapshot", nargs=2, metavar=("TICK", "PNG"))
    for command in sub.choices.values():
        command.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                             help="experiment directory (default artifacts/six-jump)")
    return parser


def main():
    if len(sys.argv) in (4, 5) and sys.argv[1] == "_worker":
        return worker(Path(sys.argv[2]), *map(int, sys.argv[3:]))
    args = parser_for_commands().parse_args()
    try:
        if args.command == "start":
            print(launch(args))
            return 0
        run = find_run(args.run, args.root)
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
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"overnight: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
