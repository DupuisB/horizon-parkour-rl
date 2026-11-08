"""Windows graphical workflow via Horizon's authenticated local control API.

This checks game/server integration. It does not certify physical mouse input.
"""

import argparse
import json
import math
from pathlib import Path
import re
import socket
import os
import sys
from hashlib import sha256
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import process_lock as fcntl
from best_recording import BestRecording
from horizon_training import experiment_id
from overnight_report import read_rows, write_json, write_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy-run", type=Path, help="archived M8c3 run on the same test course")
    args = parser.parse_args()
    control, output = args.socket.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs, controller = output / "runs", output / "control"
    legacy = None
    if args.legacy_run:
        legacy = runs / args.legacy_run.name
        shutil.copytree(args.legacy_run, legacy)
    transcript = []
    world = f"Parkour-M8c3-{time.time_ns()}"
    name = f"m8c3-gap-{time.time_ns()}"
    client = None
    log = None
    run = None

    def record(action, response):
        transcript.append({"action": action, "response": response})
        print(action, response, flush=True)
        (output / "in-game-transcript.json").write_text(json.dumps(transcript, indent=2) + "\n")

    def call(line):
        endpoint = json.loads(control.read_text())
        with socket.create_connection(("127.0.0.1", endpoint["port"]), timeout=25) as conn:
            with conn.makefile("r", encoding="utf-8") as messages:
                conn.sendall(("auth " + endpoint["token"] + "\n").encode())
                assert "ok" in json.loads(messages.readline()), "control authentication failed"
                conn.sendall((line + "\n").encode())
                data = json.loads(messages.readline())
        assert "error" not in data, (line, data)
        return data

    def wait(check, timeout=12, interval=0.06):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if result := check():
                return result
            time.sleep(interval)
        raise AssertionError(f"Timed out in {check.__name__}")

    def native_input(*words):
        if words[0] in ("search", "windowfocus"):
            return "native-control"
        if words[0] == "type":
            return call("type " + words[-1])
        action = {"key": "tap", "keydown": "down", "keyup": "up"}[words[0]]
        key = {"Return": "enter", "Escape": "esc"}.get(words[1], words[1])
        return call(f"key {key} {action}")

    def start_client(label, fixture=None):
        nonlocal client, log
        assert not control.exists(), control
        log = (output / f"horizon-{label}.log").open("wb")
        home = output / "game"
        command = [str(ROOT / ".local/windows/target/fast/horizon-client.exe"),
                   "--resources", os.environ["HORIZON_RESOURCES"], "--game-dir", str(home), "--home", str(home)]
        env = {**os.environ,
               "PARKOUR_EXPORTER": str(ROOT / "target/debug/parkour-export.exe"),
               "PARKOUR_EXPORT_DIR": str(output / "courses"),
               "PARKOUR_REPLAY_DIR": str(ROOT / "artifacts/replays"),
               "PARKOUR_TRAIN_PYTHON": sys.executable,
               "PARKOUR_TRAIN_HELPER": str(ROOT / "scripts/horizon_training.py"),
               "PARKOUR_TRAIN_DIR": str(runs), "PARKOUR_TRAIN_CONTROL": str(controller),
               "PARKOUR_EXPERIMENT_DIR": str(ROOT / "artifacts")}
        os.environ["PARKOUR_EXPORT_DIR"] = env["PARKOUR_EXPORT_DIR"]
        Path(env["PARKOUR_EXPORT_DIR"]).mkdir(parents=True, exist_ok=True)
        if fixture:
            env.update(PARKOUR_TRAIN_DIR=str(fixture / "runs"), PARKOUR_TRAIN_CONTROL=str(fixture / "control"),
                       PARKOUR_BEST_HOLD_TICKS="36")
        client = subprocess.Popen([
            *command, "--world", world, "--seed", "42", "--creative",
            "--render-distance", "4", "--width", "960", "--height", "640", "--control-socket", str(control),
        ], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)

        def ready():
            assert client.poll() is None, f"Horizon exited. See {log.name}"
            if not control.exists():
                return False
            try:
                status = call("status")
            except OSError:
                return False
            return status["screen"] == "playing" and status["creative"]

        wait(ready, 120)
        window = native_input("search", "--onlyvisible", "--name", "Horizon").splitlines()[0]
        native_input("windowfocus", "--sync", window)
        record(label, {"pid": client.pid, "world": world})

    def chat(line, *expected, typed=False):
        previous = call("messages 35")["chat"]
        if typed:
            native_input("key", "t")
            wait(lambda: call("status")["screen"] == "chat")
            native_input("type", "--clearmodifiers", "--delay", "1", line)
            native_input("key", "Return")
        else:
            call("chat " + line)

        def replies():
            current = call("messages 35")["chat"]
            added = next((n for n in range(len(current) + 1) if current[n:] == previous[:len(current) - n]),
                         len(current))
            lines = current[:added]
            return lines if all(any(re.search(pattern, line) for line in lines) for pattern in expected) else None

        try:
            response = wait(replies, 40)
        except AssertionError:
            record(line, {"expected": expected, "messages": call("messages 35")["chat"]})
            raise
        record(line, response)
        return response

    def command(words):
        record("/" + words, call("command " + words))

    def shot(name, show_chat=False):
        if show_chat:
            native_input("key", "t")
            wait(lambda: call("status")["screen"] == "chat")
        record(name, {**call(f"screenshot {output / name}"), "path": name})
        if show_chat:
            native_input("key", "Escape")
            wait(lambda: call("status")["screen"] == "playing")

    def state():
        return json.loads((run / "state.json").read_text())

    def active():
        with (run / "worker.lock").open("r+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def quit_client():
        nonlocal client
        record("quit", call("quit"))
        assert client.wait(timeout=25) == 0
        client = None
        log.close()

    def check_files():
        manifest = json.loads((run / "latest-best.json").read_text())
        frozen = (run / "course.json").read_bytes()
        assert manifest["course_sha256"] == sha256(frozen).hexdigest()
        trace = (run / manifest["trace"]).read_bytes()
        assert manifest["trace_sha256"] == sha256(trace).hexdigest()
        recording = json.loads(trace)
        assert recording["action_version"] == 5
        frames = recording["frames"]
        assert all(type(frame["crouch"]) is bool for frame in frames[1:])
        assert manifest["stream"] == "training"
        assert len(frames) == manifest["ticks"] + 1
        assert frames[0]["position"] == [33.5, 111.0, 32.5] and frames[0]["yaw"] == 22.5
        assert frames[-1]["status"] == manifest["outcome"]
        return manifest

    def best_status(*patterns, timeout=12):
        def match():
            lines = call("command parkour best status")["chat"]
            return lines if all(any(re.search(pattern, line) for line in lines)
                                for pattern in patterns) else None

        result = wait(match, timeout, interval=0.22)
        record("/parkour best status", result)
        return result

    try:
        start_client("initial")
        command("tp @s 33.5 111 32.5 22.5 -8")
        wait(lambda: call("block 33 110 32")["loaded"])
        command("time set noon")
        command("fill 31 106 29 35 115 44 minecraft:air")
        command("fill 32 110 31 34 110 34 minecraft:stone")
        command("fill 32 110 36 34 110 42 minecraft:cobblestone")
        command("fill 23 110 32 26 110 42 minecraft:polished_andesite")
        command("tp @s 33.5 111 32.5 22.5 -8")
        chat("/parkour pos1 32 110 31", r"pos1 .*32, 110, 31", typed=True)
        chat("/parkour pos2 34 113 42", r"pos2 .*34, 113, 42", typed=True)
        chat("/parkour spawn", r"spawn .*33.5, 111.0, 32.5.*yaw 22.50 pitch -8.00", typed=True)
        chat("/parkour goal 33 110 41", r"goal .*33, 110, 41", typed=True)
        chat(f"/parkour export {name}", "Saved 33 blocks", typed=True)
        (export,) = Path(os.environ["PARKOUR_EXPORT_DIR"]).glob(f"*/{name}.json")
        definition = export.read_bytes()
        course = json.loads(definition)
        assert course["spawn"] == {"position": [33.5, 111.0, 32.5], "yaw": 22.5, "pitch": -8.0}
        assert course["goal"]["min"] == course["goal"]["max"] == {"x": 33, "y": 110, "z": 41}
        assert {row["id"] for row in course["blocks"]} == {"minecraft:stone", "minecraft:cobblestone"}
        chat("/parkour train start ../invalid", "1–64 character name", typed=True)
        command("setblock 33 110 35 minecraft:stone")
        chat(f"/parkour train start {name}", "expected minecraft:air, found minecraft:stone", typed=True)
        command("setblock 33 110 35 minecraft:air")
        command("gamemode survival @s")
        chat(f"/parkour train start {name}", "requires the local Creative owner")
        command("gamemode creative @s")
        reply = chat(f"/parkour train start {name}", "Training started: horizon-", typed=True)
        experiment = next(re.search(r"Training started: (horizon-[a-z0-9_-]+)", line)[1]
                          for line in reply if "Training started:" in line)
        run = runs / json.loads((controller / "latest.json").read_text())
        config = json.loads((run / "config.json").read_text())
        assert (config["action_version"], config["observation_version"], config["reward_version"]) == (
            5, 4, "m1_goal_distance_v4",
        )
        assert config["reward"]["away"] == 0
        assert config["record_attempts"]
        assert (run / "course.json").read_bytes() == definition
        record("Frozen export", {"experiment": experiment, "course": course["id"],
                                "sha256": sha256(definition).hexdigest(), "spawn": course["spawn"],
                                "goal": course["goal"], "blocks": len(course["blocks"])})
        command("tp @s 25.5 111 36.5 -90 6")
        chat("/parkour best loop", "Best replay loop enabled", typed=True)
        before = {path.name for path in runs.glob("run-*")}
        chat(f"/parkour train start {name}", "worker is already active", typed=True)
        assert before == {path.name for path in runs.glob("run-*")}
        wait(lambda: (run / "latest-best.json").exists(), 20)
        record("First observed published training best", check_files())
        best_status(r"Training .*running", r"Applied [1-9][0-9]+ ticks",
                    r"Best shaped return -?[0-9]", r"Best ghost train-.*Playback")
        shot("live-best.png")
        start = call("status")["player"]["position"]
        native_input("keydown", "s")
        try:
            end = wait(lambda: (position if math.dist(position, start) > 0.35 else None)
                       if (position := call("status")["player"]["position"]) else None)
        finally:
            native_input("keyup", "s")
        record("Real player moved while best replay loop was enabled", {"before": start, "after": end})
        best_status(r"Best ghost train-")

        before_quit = state()["ticks"]
        quit_client()
        assert active()
        advanced = wait(lambda: state()["ticks"] if state()["ticks"] > before_quit else None, 12)
        record("Worker advanced with Horizon closed", {"before": before_quit, "after": advanced})
        start_client("reopened")
        chat("/parkour best loop", "Best replay loop enabled", typed=True)
        best_status(experiment, r"Training .*running", r"Best ghost train-")
        chat("/parkour train stop", "Stop requested", typed=True)
        wait(lambda: not active(), 40)
        assert state()["status"] == "stopped", state()
        episode_count = state()["training_episodes"]
        head = json.loads((run / "latest-attempt.json").read_bytes())
        assert head["episode"] == episode_count
        assert sorted(path.stem for path in (run / "attempts").glob("*.json")) == [
            f"train-{episode:08}" for episode in range(1, episode_count + 1)
        ]
        record("All completed training episodes published", {"episodes": episode_count})
        record("Cooperative stop", state())
        best_status(r"Training .*stopped", r"Best ghost train-")
        shot("stopped-best.png")
        final = check_files()
        best_status(rf"Best ghost {final['id']} .*Playback", timeout=35)
        assert (run / "report.html").is_file()
        latest = state()["latest_checkpoint"]
        assert sha256((run / latest["checkpoint"]).read_bytes()).hexdigest() == latest["sha256"]
        record("Final best and checkpoint validated", {"best": final, "checkpoint": latest})
        chat("/parkour best stop", "ghost cleared", typed=True)
        best_status("loop is off")
        chat("/parkour runs refresh", "Experiment index ready")
        for archived in (run, legacy):
            if archived is None:
                continue
            run_id = experiment_id(archived)
            snapshot = list(read_rows(archived / "evaluations.jsonl"))[-1]["summary"]["best_attempt"]
            chat(f"/parkour runs show {run_id}", r"[1-9][0-9]* snapshots")
            chat(f"/parkour runs play {run_id} {snapshot}", rf"{snapshot} \| Playing tick 0/")
            chat("/parkour replay reset", rf"{snapshot} \| Paused tick 0/")
            chat("/parkour replay step", rf"{snapshot} \| Paused tick 1/")
            chat("/parkour replay stop", "cleared")
        quit_client()

        # Isolated deterministic publisher. Copy real episode frames from this run;
        # the fixture publication sequence never touches its genuine artifacts.
        fixture = output / "test-publisher"
        control_dir = fixture / "control"
        control_dir.mkdir(parents=True)
        test_run = fixture / "runs" / run.name
        (test_run / "replays").mkdir(parents=True)
        for file in ("course.json", "state.json", "save-association.json"):
            shutil.copyfile(run / file, test_run / file)
        config = json.loads((run / "config.json").read_text())
        config.pop("replay_retention", None)  # The isolated fixture uses the Wave 1 publisher.
        write_json(test_run / "config.json", config)
        (test_run / "worker.lock").touch()
        write_json(control_dir / "latest.json", test_run.name)
        world_id = json.loads((test_run / "save-association.json").read_text())["world_id"]
        write_json(control_dir / f"world-{world_id}.json", test_run.name)
        best = json.loads((run / "latest-best.json").read_text())
        best_source = {**best, "status": best["outcome"], "route_progress": best["progress"]}
        publisher = BestRecording(test_run, course, final["course_sha256"], record_attempts=True)

        def publish(n, *, best=True, source=None):
            row = source if source is not None else best_source
            source_id = row["id"]
            trace = json.loads((run / "replays" / f"{source_id}.json").read_text())
            row = {**row, "id": f"train-{n:08}"}
            publisher.publish(n, row, trace, best=best)
            record("Test publisher generation", {"generation": n, "source_training_episode": source_id,
                                                 "ticks": row["ticks"]})
            return row

        def adoption(label):
            return re.findall(r"Parkour best replay (.*?) -> (train-\d+) tick 0/(\d+)",
                              (output / f"horizon-{label}.log").read_text(errors="replace"))

        first = publish(1)
        start_client("test-publisher", fixture)
        chat("/parkour best loop", "Best replay loop enabled", typed=True)
        wait(lambda: adoption("test-publisher"))
        best_status(rf"Best ghost train-00000001 \| Playback {first['ticks']}/")
        best_status(r"Best ghost train-00000001 \| Playback [0-9]/")
        record("Unchanged best replay looped back to the start", {"id": "train-00000001"})
        # Corrupt metadata must leave the current complete replay usable.
        write_text(test_run / "latest-best.json", "{broken")
        best_status(r"Best ghost train-00000001", r"New recording unavailable")
        publish(2)
        publish(3)
        adopted = wait(lambda: next((event for event in adoption("test-publisher")
                                      if event[1] == "train-00000003"), None))
        assert adopted[0] == f"train-00000001 tick {first['ticks']}", adopted
        assert all(event[1] != "train-00000002" for event in adoption("test-publisher"))
        record("Test publisher switched to newest at the previous terminal tick",
               {"previous": adopted[0], "current": adopted[1], "start_tick": 0, "total_ticks": int(adopted[2])})
        best_status(r"Best ghost train-00000003")
        shot("boundary-best.png")

        publish(4, best=False)
        chat("/parkour latest loop", "Latest replay loop enabled")
        best_status(r"Latest ghost train-00000004")
        for n in (5, 6):
            publish(n, best=False)
        best_status(r"Latest ghost train-00000006")
        assert "-> train-00000005 " not in (output / "horizon-test-publisher.log").read_text(errors="replace")

        chat("/parkour latest swarm loop", "Latest swarm replay loop enabled")
        best_status(r"Latest swarm \| 1 ghosts")
        short_attempts = [row for row in read_rows(run / "training-episodes.jsonl")
                          if row["ticks"] <= 80 and (run / "replays" / f"{row['id']}.json").is_file()]
        assert len(short_attempts) >= 3
        for n, source in zip((7, 8, 9), short_attempts):
            publish(n, best=False, source=source)
        expected = "Parkour latest swarm 3 attempts train-00000007..train-00000009 at tick 0"
        wait(lambda: expected in (output / "horizon-test-publisher.log").read_text(errors="replace"))
        best_status(r"Latest swarm \| 3 ghosts")
        record("Swarm started every buffered attempt together", {"episodes": [7, 8, 9], "start_tick": 0})
        shot("latest-swarm.png")

        chat("/parkour best loop", "Best replay loop enabled")
        best_status(r"Best ghost train-00000003")
        chat("/parkour latest stop", "ghost cleared")
        chat("/parkour latest status", "loop is off")
        quit_client()
    finally:
        if run is not None and active():
            (run / "stop.requested").touch(exist_ok=True)
        if client is not None:
            client.terminate()
            client.wait(timeout=25)
            log.close()


if __name__ == "__main__":
    main()
