"""Capture Studio through the hidden Horizon renderer and game-local control API."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from overnight_report import write_json
from process_lock import LOCK_EX, LOCK_NB, flock

WORLD = "Studio-Visual"
RUN = "run-20261108T120000.000000Z-studio_ux"


def wait_for(check, timeout, failure):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.1)
    raise TimeoutError(failure)


def windows_world_id(save):
    # Rust's Windows canonicalize uses the verbatim path before hashing it.
    path = str(save.resolve())
    if path.startswith("\\\\?\\"):
        verbatim = path
    elif path.startswith("\\\\"):
        verbatim = "\\\\?\\UNC\\" + path[2:]
    else:
        verbatim = "\\\\?\\" + path
    nonce = (save / "parkour-save-id").read_bytes()
    return sha256(verbatim.encode() + b"\0" + nonce).hexdigest()


def training_fixture(scratch, stack):
    """Hold the fixture's lifetime lock and write its heartbeat without launching PPO."""
    run = scratch / "training" / RUN
    course = (ROOT / "fixtures/courses/six-jump.json").read_bytes()
    digest = sha256(course).hexdigest()
    world_id = windows_world_id(scratch / "saves" / WORLD)
    run.mkdir()
    (run / "course.json").write_bytes(course)
    write_json(run / "config.json", {
        "schema": 1, "course_id": "six-jump", "course_sha256": digest,
        "action_version": 5, "observation_version": 4, "reward_version": "m1_goal_distance_v4",
    })
    write_json(run / "save-association.json", {
        "world_id": world_id, "run": RUN, "course_sha256": digest,
    })
    lock = stack.enter_context((run / "worker.lock").open("a+b"))
    flock(lock, LOCK_EX | LOCK_NB)
    heartbeat(run, improved=False)
    write_json(scratch / "train-control" / f"world-{world_id}.json", RUN)
    write_json(scratch / "train-control/latest.json", RUN)


def heartbeat(run, *, improved):
    ticks = 49_152 if improved else 24_576
    write_json(run / "state.json", {
        "status": "running", "ticks": ticks + 2_048, "trained_ticks": ticks, "seconds": 18.5,
        "training_episodes": 128 if improved else 62, "training_successes": 12 if improved else 0,
        "best_training_progress": 0.95, "best_training_reward": 7.81,
        "latest_evaluation": {"trained_ticks": ticks, "sampled_success_rate": 0.5 if improved else 0.25,
                              "greedy_success_rate": 0.25 if improved else 0.0},
    })


def copy_archive(source, destination):
    """Copy one retained success and its metadata into the disposable archive."""
    index = json.loads((source / "parkour-runs.json").read_text(encoding="utf-8"))
    run = next(run for run in index["runs"] if run["id"] == "six-jump-long")
    snapshot = next(row for row in run["snapshots"] if row["outcome"] == "success")
    run["snapshots"] = [snapshot]
    run["metrics"] = []
    paths = [run["course"]["path"], snapshot["trajectory"]["path"], snapshot["checkpoint"]]
    for field in ("config", "report", "best_checkpoint", "latest_checkpoint"):
        run[field] = None
    for name in paths:
        original = (source / name).resolve()
        if not original.is_relative_to(source):
            raise ValueError("archive fixture references a path outside its source")
        target = destination / original.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    write_json(destination / "parkour-runs.json", {"version": 1, "runs": [run]})


def stage_destination(send):
    """Clear a bounded footprint in the disposable world and add a camera perch."""
    for command in (
        "time set noon",
        "weather clear",
        "fill -4 60 -4 7 75 25 minecraft:air",
        "setblock -3 67 -3 minecraft:stone",
        "tp @s -2.5 68 -2.5 -34 31",
    ):
        send("command " + command)


def import_fixture(scratch):
    course = json.loads((ROOT / "fixtures/courses/six-jump.json").read_bytes())
    course["id"] = "ridge-practice"
    write_json(scratch / "courses/_imports/ridge-practice.json", course)


def capture(args):
    workspace = ROOT / ".local/studio-visual"
    workspace.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="capture-", dir=workspace))
    for name in ("courses/_imports", "courses/_exports", "replays", "archive", "training", "train-control"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    write_json(scratch / "archive/parkour-runs.json", {"version": 1, "runs": []})
    env = dict(os.environ, HORIZON_TELEMETRY_URL="off", HORIZON_NO_DISCORD="1",
               PARKOUR_EXPORT_DIR=str(scratch / "courses"), PARKOUR_REPLAY_DIR=str(scratch / "replays"),
               PARKOUR_EXPERIMENT_DIR=str(scratch / "archive"), PARKOUR_TRAIN_DIR=str(scratch / "training"),
               PARKOUR_TRAIN_CONTROL=str(scratch / "train-control"), PARKOUR_EXPORTER=str(args.exporter),
               PARKOUR_TRAIN_PYTHON=sys.executable, PARKOUR_TRAIN_HELPER=str(ROOT / "scripts/horizon_training.py"))
    width, height = args.size
    endpoint = scratch / "endpoint.json"
    command = [str(args.client), "--offscreen", "--control-socket", str(endpoint),
               "--resources", str(args.resources), "--world", WORLD, "--seed", "42", "--creative",
               "--width", str(round(width / args.dpi_scale)), "--height", str(round(height / args.dpi_scale)),
               "--render-distance", "4", "--test-terrain", "--home", str(scratch), "--game-dir", str(scratch)]
    print(f"Disposable save and client log: {scratch}", flush=True)
    with ExitStack() as stack:
        log = stack.enter_context((scratch / "client.log").open("wb"))
        process = subprocess.Popen(command, cwd=scratch, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)

        def stop_client():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)

        stack.callback(stop_client)

        def started():
            if process.poll() is not None:
                raise RuntimeError(f"Horizon exited during startup ({process.returncode}). See {log.name}")
            return endpoint.exists()

        wait_for(started, 120, "Control endpoint did not appear")
        auth = json.loads(endpoint.read_text(encoding="utf-8"))
        conn = stack.enter_context(socket.create_connection(("127.0.0.1", auth["port"]), timeout=45))
        channel = stack.enter_context(conn.makefile("r", encoding="utf-8"))

        def send(line):
            conn.sendall((line + "\n").encode())
            response = channel.readline()
            if not response:
                raise RuntimeError(f"Horizon closed the control connection. See {log.name}")
            reply = json.loads(response)
            if "error" in reply:
                if line.startswith("auth "):
                    raise RuntimeError("Horizon rejected the isolated endpoint token")
                raise RuntimeError(f"{line}: {reply['error']}")
            return reply

        send("auth " + auth["token"])

        def ready():
            state = send("state")
            return state.get("screen") == "playing" and state.get("player") is not None

        wait_for(ready, 80, "Disposable Creative world did not open")
        args.output.mkdir(parents=True, exist_ok=True)
        for step in args.steps:
            if step.startswith("shot "):
                name = step.removeprefix("shot ")
                if not name or not all(char.isascii() and (char.isalnum() or char == "-") for char in name):
                    raise ValueError(f"invalid screenshot name {name!r}")
                target = args.output / f"{width}x{height}-{name}.png"
                reply = send(f"screenshot {target}")
                if (reply.get("width"), reply.get("height")) != (width, height):
                    raise RuntimeError(f"Unexpected framebuffer size {reply}. Check --dpi-scale.")
            elif step == "fixture training":
                training_fixture(scratch, stack)
                reply = {"fixture": RUN}
            elif step == "fixture improve":
                heartbeat(scratch / "training" / RUN, improved=True)
                reply = {"fixture": RUN, "optimized_ticks": 49_152}
            elif step == "fixture archive":
                if args.archive is None:
                    raise ValueError("fixture archive requires --archive")
                copy_archive(args.archive, scratch / "archive")
                reply = {"fixture": "historical six-jump success"}
            elif step == "fixture destination":
                stage_destination(send)
                reply = {"fixture": "cleared six-jump footprint in disposable save"}
            elif step == "fixture import":
                import_fixture(scratch)
                reply = {"fixture": "ridge-practice course JSON"}
            elif step.startswith("wait "):
                time.sleep(float(step.removeprefix("wait ")))
                continue
            else:
                reply = send(step)
            print(step, reply, flush=True)
            time.sleep(0.25)
        send("quit")
        if process.wait(timeout=30) != 0:
            raise RuntimeError(f"Horizon did not exit cleanly. See {log.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640))
    parser.add_argument("--dpi-scale", type=float, default=1)
    parser.add_argument("steps", nargs="+", help=(
        "Control commands or shot NAME, wait SECONDS, fixture training/improve/archive/destination/import"
    ))
    args = parser.parse_args()
    for name in ("client", "exporter", "resources", "archive", "output"):
        if path := getattr(args, name):
            setattr(args, name, path.resolve())
    capture(args)


if __name__ == "__main__":
    main()
