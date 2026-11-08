"""Exercise M8c1 in a fresh six-jump X11 Creative test world via Horizon's control socket."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, out = args.experiment_root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    transcript = []

    def record(action, response):
        transcript.append({"action": action, "response": response})
        print(action, response, flush=True)
        (out / "in-game-transcript.json").write_text(json.dumps(transcript, indent=2) + "\n")

    def call(line):
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(35)
            client.connect(str(args.socket))
            client.sendall((line + "\n").encode())
            with client.makefile() as messages:
                data = json.loads(messages.readline())
        if "error" in data:
            raise RuntimeError((line, data))
        return data

    def wait(check, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = check()
            if result:
                return result
            time.sleep(0.05)
        raise RuntimeError("Timed out waiting for the client")

    def x11(*command):
        return subprocess.check_output(["xdotool", *command], text=True)

    def chat(line, *expected, typed=False):
        previous = call("messages 25")["chat"]
        if typed:
            x11("key", "t")
            wait(lambda: call("status")["screen"] == "chat")
            x11("type", "--clearmodifiers", "--delay", "3", line)
            x11("key", "Return")
        else:
            call("chat " + line)

        def replies():
            current = call("messages 25")["chat"]
            if current == previous:
                return None
            added = next(i for i in range(1, len(current) + 1)
                         if current[i:] == previous[:len(current) - i])
            new_messages = current[:added]
            if all(any(part in msg for msg in new_messages) for part in expected):
                return new_messages

        try:
            matches = wait(replies)
        except RuntimeError:
            record(line, {"expected": expected, "messages": call("messages 25")["chat"]})
            raise
        record(line, matches)
        return matches[0]

    def runs(command, *expected, typed=False):
        return chat("/parkour runs " + command, *expected, typed=typed)

    def replay(command, expected):
        return chat("/parkour replay " + command, expected)

    def command(line):
        record("/" + line, call("command " + line))

    def aim(feet, target):
        x, y, z = feet
        dx, dy, dz = target[0] - x, target[1] - y - 1.62, target[2] - z
        yaw = math.degrees(math.atan2(-dx, dz))
        pitch = -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
        command(f"tp @s {x} {y} {z} {yaw:.6f} {pitch:.6f}")
        wait(lambda: call("status")["player"]["position"] == list(feet))
        time.sleep(0.3)

    def shot(name, with_chat=False):
        x11("key", "t")
        wait(lambda: call("status")["screen"] == "chat")
        if not with_chat:
            x11("key", "Escape")
            wait(lambda: call("status")["screen"] == "playing")
        time.sleep(0.15)
        data = call(f"screenshot {out / name}")
        record(name, {**data, "path": name})
        if with_chat:
            x11("key", "Escape")
            wait(lambda: call("status")["screen"] == "playing")

    def pose(reply, frame, course):
        match = re.search(r"tick (\d+)/\d+ \| XYZ (\[[^\]]+\]) yaw (\S+) pitch (\S+)", reply)
        tick, xyz, yaw, pitch = match.groups()
        assert (int(tick), json.loads(xyz), float(yaw), float(pitch)) == (
            frame["tick"], frame["position"], frame.get("yaw", course["spawn"]["yaw"]), course["spawn"]["pitch"],
        ), (reply, frame)

    def load_json(path):
        return json.loads(path.read_text())

    name = "six-jump-stopped"
    index = load_json(root / "parkour-runs.json")
    run = next(run for run in index["runs"] if run["id"] == name)
    course_path = root / run["course"]["path"]
    course = load_json(course_path)
    state = load_json(course_path.with_name("state.json"))
    config = load_json(course_path.with_name("config.json"))
    archived = [json.loads(line) for line in course_path.with_name("evaluations.jsonl").read_text().splitlines()]
    latest = archived[-1]
    assert run["env_ticks"] == state["ticks"]
    assert run["elapsed_seconds"] == state["seconds"]
    assert run["best_progress"] == state["max_progress"]
    assert run["seed"] == config["seed"]
    assert run["latest_evaluation"]["training_ticks"] == latest["trained_ticks"]
    for mode in ("sampled", "greedy"):
        assert run["latest_evaluation"][mode] == {
            key: latest["summary"][mode][key] for key in ("episodes", "successes")
        }

    wait(lambda: (status := call("status"))["screen"] == "playing" and status["creative"], timeout=80)
    window = x11("search", "--onlyvisible", "--name", "Horizon").splitlines()[0]
    x11("windowfocus", "--sync", window)
    command("tp @s 10.5 99 10.5")
    wait(lambda: call("status")["player"]["position"][0] == 10.5)
    wait(lambda: call("block 0 63 0")["loaded"])
    command("time set noon")
    command("fill -7 54 -7 10 96 29 minecraft:air")
    command("fill 6 63 -2 8 63 26 minecraft:polished_andesite")
    command("fill -5 58 0 -3 58 7 minecraft:polished_andesite")
    for block in course["blocks"]:
        pos = " ".join(str(block["position"][axis]) for axis in "xyz")
        command(f"setblock {pos} {block['id']}")
    aim((6.5, 64, 8.5), (1, 63, 10.0))
    actual = call("blocks -2 59 -2 5 69 24")
    expected = sorted([*[block["position"][axis] for axis in "xyz"], block["id"]] for block in course["blocks"])
    assert sorted(actual["blocks"]) == expected, actual
    record("Client block census", actual)

    runs("refresh", "Experiment index ready", typed=True)
    runs("list", "Experiments | Page 1/", typed=True)
    first_page = call("command parkour runs list")["chat"]
    pages = next(int(match[1]) for line in first_page
                 if (match := re.search(r"Experiments \| Page 1/(\d+)", line)))
    listed = list(first_page)
    for page in range(2, pages + 1):
        listed.extend(call(f"command parkour runs list {page}")["chat"])
    assert all(any(archive in line for line in listed) for archive in ("six-jump-long", "six-jump-stopped"))
    record("Archived experiments listed across all pages", listed)
    runs("snapshots " + name, "Page 1/3", "(early) | Step 0 | Fell | 17.2%")
    runs("snapshots " + name + " 3", "Page 3/3", "(best, latest, final) | Step 1689600 | Success | 100.0%")
    runs("show " + name, "Duration 5m 52.3s | Environment ticks 1690504 | Best progress 100.0%",
         "Sampled 15/15 (100.0%) | Greedy 1/1 (100.0%)", "Seed 20261107", typed=True)
    shot("training-history.png", with_chat=True)
    runs("report " + name, str(root / run["report"]))
    runs("show absent", "Experiment absent is unavailable")
    runs("play " + name + " absent", "has no available recorded trace")
    runs("play " + name + " ../trace", "character name")
    command("setblock 0 64 4 minecraft:stone")
    runs("play " + name + " early", "expected minecraft:air, found minecraft:stone")
    command("setblock 0 64 4 minecraft:air")
    runs("play ceiling-two-jump early", "Replay geometry mismatch")

    def attempt(tag, feet, screenshot=None):
        snapshot = next(snap for snap in run["snapshots"] if tag in snap["tags"] or tag == snap["id"])
        frames = load_json(root / snapshot["trajectory"]["path"])["frames"]
        evaluation = next(row for row in archived if row["trained_ticks"] == snapshot["training_ticks"])
        assert evaluation["summary"]["best_attempt"] == snapshot["id"]
        assert evaluation["summary"]["best_attempt_progress"] == snapshot["progress"]
        assert evaluation["summary"]["best_attempt_status"] == snapshot["outcome"] == frames[-1]["status"]
        target = frames[-1]["position"]
        aim(feet, (target[0], target[1] + 0.8, target[2]))
        pose(runs(f"play {name} {tag}", "Playing tick 0/", typed=True), frames[0], course)
        time.sleep(len(frames) / 20 + 0.7)
        pose(replay("pause", f"Paused tick {frames[-1]['tick']}/"), frames[-1], course)
        if screenshot:
            time.sleep(12)
            shot(screenshot)
        return frames

    early = attempt("early", (-4.5, 59, 2.5), "early-ghost.png")
    pose(replay("reset", "Paused tick 0/"), early[0], course)
    pose(replay("step", "Paused tick 1/"), early[1], course)
    pose(replay("restart", "Playing tick 0/"), early[0], course)
    before = call("status")["player"]["position"]
    x11("keydown", "s")
    try:
        wait(lambda: math.dist(call("status")["player"]["position"], before) >= 0.4)
    finally:
        x11("keyup", "s")
    after = call("status")["player"]["position"]
    pause = replay("pause", "Paused tick")
    paused_tick = int(re.search(r"Paused tick (\d+)", pause)[1])
    assert 0 < paused_tick < early[-1]["tick"], pause
    pose(pause, early[paused_tick], course)
    time.sleep(0.25)
    pose(replay("pause", "Paused tick"), early[paused_tick], course)
    record("Real player moved during independent ghost playback", {"before": before, "after": after, "replay_tick": paused_tick})

    attempt("eval-000000131072-sampled-11", (6.5, 64, 13.5))
    late = attempt("best", (6.5, 64, 21.5), "final-ghost.png")
    pose(replay("play", "Playing tick 0/"), late[0], course)
    replay("stop", "ghost cleared")

    chat("/parkour pos1 0 63 0", "pos1 [0, 63, 0]")
    chat("/parkour pos2 3 67 23", "pos2 [3, 67, 23]")
    chat("/parkour goal 3 64 23", "goal [3, 64, 23]")
    command("tp @s 0.5 64 0.5 0 0")
    wait(lambda: call("status")["player"]["position"] == [0.5, 64.0, 0.5])
    chat("/parkour spawn", "spawn [0.5, 64.0, 0.5]")
    name = f"m8c1-six-jump-{time.time_ns()}"
    chat(f"/parkour export {name}", "Saved 8 blocks to")
    exports = Path(os.environ.get("PARKOUR_EXPORT_DIR", Path(__file__).resolve().parents[2] / "artifacts/courses"))
    (path,) = exports.glob(f"*/{name}.json")
    data = load_json(path)
    assert data["blocks"] == course["blocks"] and data["spawn"] == course["spawn"] and data["goal"] == course["goal"]
    chat("/parkour clear", "Selection cleared.")
    record("M8a re-export matched the archive's blocks, spawn and goal", path.name)


if __name__ == "__main__":
    main()
