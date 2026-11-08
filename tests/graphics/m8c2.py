"""Bounded PPO smoke through real Horizon chat on X11. Run with a prepared client environment."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "artifacts/horizon-training"
CONTROL = ROOT / ".local/m8c2-training"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    control, output = args.socket.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    course = json.loads((ROOT / "fixtures/courses/six-jump.json").read_text())
    transcript = []
    world = f"Parkour-M8c2-{time.time_ns()}"
    client = None
    log = None
    run = None

    def record(action, response):
        transcript.append({"action": action, "response": response})
        print(action, response, flush=True)
        (output / "in-game-transcript.json").write_text(json.dumps(transcript, indent=2) + "\n")

    def call(line):
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(25)
            conn.connect(str(control))
            conn.sendall((line + "\n").encode())
            with conn.makefile() as messages:
                data = json.loads(messages.readline())
        assert "error" not in data, (line, data)
        return data

    def wait(check, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if result := check():
                return result
            time.sleep(0.06)
        raise AssertionError(f"Timed out in {check.__name__}")

    def x11(*words):
        return subprocess.check_output(["xdotool", *words], text=True)

    def start_client(label):
        nonlocal client, log
        assert not control.exists(), control
        log = (output / f"horizon-{label}.log").open("wb")
        client = subprocess.Popen([
            "./scripts/native-client.sh", "launch", "--world", world, "--seed", "42", "--creative",
            "--render-distance", "4", "--width", "960", "--height", "640", "--control-socket", str(control),
        ], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log)

        def ready():
            assert client.poll() is None, f"Horizon exited. See {log.name}"
            if not control.exists():
                return False
            try:
                status = call("status")
            except OSError:
                return False
            return status["screen"] == "playing" and status["creative"]

        wait(ready, 85)
        window = x11("search", "--onlyvisible", "--name", "Horizon").splitlines()[0]
        x11("windowfocus", "--sync", window)
        record(label, {"pid": client.pid, "world": world})

    def chat(line, *expected, typed=False):
        previous = call("messages 35")["chat"]
        if typed:
            x11("key", "t")
            wait(lambda: call("status")["screen"] == "chat")
            x11("type", "--clearmodifiers", "--delay", "1", line)
            x11("key", "Return")
        else:
            call("chat " + line)

        def replies():
            current = call("messages 35")["chat"]
            added = next((n for n in range(len(current) + 1) if current[n:] == previous[:len(current) - n]),
                         len(current))
            lines = current[:added]
            return lines if all(any(re.search(pattern, line) for line in lines) for pattern in expected) else None

        try:
            response = wait(replies)
        except AssertionError:
            record(line, {"expected": expected, "messages": call("messages 35")["chat"]})
            raise
        record(line, response)
        return response

    def command(words):
        record("/" + words, call("command " + words))

    def shot(name, show_chat=False):
        if show_chat:
            x11("key", "t")
            wait(lambda: call("status")["screen"] == "chat")
        record(name, {**call(f"screenshot {output / name}"), "path": name})
        if show_chat:
            x11("key", "Escape")
            wait(lambda: call("status")["screen"] == "playing")

    def state():
        return json.loads((run / "state.json").read_text())

    def active():
        with (run / "worker.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    try:
        start_client("initial")
        command("tp @s 10.5 99 10.5")
        wait(lambda: call("block 0 63 0")["loaded"])
        command("time set noon")
        command("fill -7 54 -7 10 96 29 minecraft:air")
        command("fill 6 63 -2 8 63 26 minecraft:polished_andesite")
        command("fill -5 58 0 -3 58 7 minecraft:polished_andesite")
        for block in course["blocks"]:
            pos = " ".join(str(block["position"][axis]) for axis in "xyz")
            command(f"setblock {pos} {block['id']}")
        command("tp @s 6.5 64 8.5 74.744881 24.682490")
        wait(lambda: call("status")["player"]["position"] == [6.5, 64.0, 8.5])
        chat("/parkour train presets", "ceiling-two-jump", "six-jump-smoke", typed=True)
        chat("/parkour train start ../six-jump", "1–64 character name", typed=True)
        chat("/parkour train start ceiling-two-jump", "Restore ceiling-two-jump in this save")
        command("setblock 0 64 4 minecraft:stone")
        chat("/parkour train start six-jump-smoke", "expected minecraft:air, found minecraft:stone")
        command("setblock 0 64 4 minecraft:air")
        command("gamemode survival @s")
        chat("/parkour train start six-jump-smoke", "requires the local Creative owner")
        command("gamemode creative @s")

        reply = chat("/parkour train start six-jump-smoke", "Training started: horizon-", typed=True)
        experiment = next(re.search(r"Training started: (horizon-[a-z0-9_-]+)", line)[1]
                          for line in reply if "Training started:" in line)
        run = RUNS / json.loads((CONTROL / "latest.json").read_text())
        before = {path.name for path in RUNS.glob("run-*")}
        chat("/parkour train start six-jump-smoke", "worker is already active", typed=True)
        assert {path.name for path in RUNS.glob("run-*")} == before

        wait(lambda: state()["ticks"] >= 16_384, 22)
        chat("/parkour train status", f"{experiment}.*running", r"Mean training reward [-0-9]",
             r"Evaluation success rate at \d+ optimized ticks", r"Checkpoint ticks-\d+\.zip",
             r"Latest replay eval-", r"Heartbeat [0-9.]+s old", typed=True)
        shot("live-training.png", show_chat=True)
        assert active()
        chat("/parkour runs refresh", "Experiment index ready", typed=True)
        chat(f"/parkour runs snapshots {experiment}", "Step 0", "Step 16384")
        evaluations = [json.loads(line) for line in (run / "evaluations.jsonl").read_bytes().split(b"\n")[:-1]]
        attempt = next(row["summary"]["best_attempt"] for row in evaluations if row["trained_ticks"] == 16384)
        trace = json.loads((run / "replays" / f"{attempt}.json").read_text())
        target = trace["frames"][0]["position"]
        dx, dy, dz = target[0] + 4.5, target[1] + 0.9 - 59 - 1.62, target[2] - 2.5
        command(f"tp @s -4.5 59 2.5 {math.degrees(math.atan2(-dx, dz))} "
                f"{-math.degrees(math.atan2(dy, math.hypot(dx, dz)))}")
        chat(f"/parkour runs play {experiment} {attempt}", "Playing tick 0/", typed=True)
        chat("/parkour replay reset", "Paused tick 0/", r"XYZ \[0.5, 64.0, 0.5\]")
        step = trace["frames"][1]
        pose = json.dumps(step["position"])
        chat("/parkour replay step", r"Paused tick 1/", re.escape(f"XYZ {pose}"))
        shot("training-replay.png")
        start = call("status")["player"]["position"]
        x11("keydown", "s")
        try:
            def moved():
                position = call("status")["player"]["position"]
                return position if math.dist(position, start) > 0.35 else None

            end = wait(moved)
        finally:
            x11("keyup", "s")
        record("Real player moved with training and ghost active", {"before": start, "after": end})

        before_quit = state()["ticks"]
        record("quit", call("quit"))
        assert client.wait(timeout=18) == 0
        log.close()
        client = None
        assert active()
        wait(lambda: state()["ticks"] > before_quit, 10)
        record("No Horizon process, same worker still advancing",
               {"before_ticks": before_quit, "without_horizon_ticks": state()["ticks"], "worker_active": active()})

        start_client("reopened")
        chat("/parkour train status", f"{experiment}.*running", "Worker active", typed=True)
        assert state()["ticks"] > before_quit
        chat("/parkour train logs", "Worker log for .* is in the Horizon log", typed=True)
        chat("/parkour train stop", f"Stop requested for {experiment}", typed=True)
        wait(lambda: not active(), 20)
        stopped = state()
        assert stopped["status"] == "stopped" and stopped["reason"] == "stop requested", stopped
        assert (run / "report.html").stat().st_size
        assert (run / stopped["latest_checkpoint"]["checkpoint"]).stat().st_size
        assert (run / "training-updates.jsonl").stat().st_size
        assert (run / "evaluations.jsonl").stat().st_size
        chat("/parkour train status", f"{experiment}.*stopped", "Worker inactive", typed=True)
        chat("/parkour runs refresh", "Experiment index ready")
        chat(f"/parkour runs report {experiment}", "report.html")
        chat(f"/parkour runs play {experiment} final", "Playing tick 0/")
        record("Saved bounded run", {"id": experiment, "directory": run.name, "state": stopped})
        record("quit", call("quit"))
        assert client.wait(timeout=18) == 0
    finally:
        if client is not None and client.poll() is None:
            try:
                call("quit")
                client.wait(timeout=12)
            except (AssertionError, OSError, subprocess.TimeoutExpired):
                client.terminate()
                client.wait(timeout=12)
        if log and not log.closed:
            log.close()
        if run and run.is_dir() and active():
            subprocess.run(["./scripts/overnight.sh", "stop", str(run)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
