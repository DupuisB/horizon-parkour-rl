"""Verify exported ghosts in an isolated native Creative world."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from studio_visual_windows import ROOT, wait_for

sys.path.insert(0, str(ROOT / "scripts"))
from overnight_report import write_json


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def expect_cursor(reply, name, length, *, playing=None):
    lines = reply["chat"]
    pattern = re.compile(rf"{re.escape(name)} \| (Paused|Playing) tick (\d+)/{length}\b")
    match = next((pattern.search(line) for line in lines if pattern.search(line)), None)
    if match is None or (playing is not None and (match[1] == "Playing") != playing):
        raise RuntimeError(f"Studio did not load or play {name}: {lines}")
    return int(match[2])


def playback(send, root, entry):
    name = entry["name"]
    course_path = root / entry["course"]
    trace_path = root / entry["trace"]
    if digest(course_path) != entry["course_sha256"] or digest(trace_path) != entry["trace_sha256"]:
        raise ValueError(f"exported ghost or geometry changed: {name}")
    course = json.loads(course_path.read_bytes())
    low, high = entry["bounds"]
    x, _, z = [(a + b) / 2 + .5 for a, b in zip(low, high)]
    send(f"command tp @s {x} {max(high[1] + 7, 96)} {z} 0 60")
    a = " ".join(str(v - 1 if i != 1 else max(-64, v - 1)) for i, v in enumerate(low))
    b = " ".join(str(v + 1 if i != 1 else min(319, v + 1)) for i, v in enumerate(high))
    forced = send(f"command forceload add {low[0] - 1} {low[2] - 1} {high[0] + 1} {high[2] + 1}")
    cleared = send(f"command fill {a} {b} minecraft:air")
    print(json.dumps({"name": name, "forceload": forced["chat"], "clear": cleared["chat"]}), flush=True)
    for block in course["blocks"]:
        point = " ".join(str(block["position"][axis]) for axis in "xyz")
        send(f"command setblock {point} {block['id']}")
    length = entry["verified_ticks"]
    loaded = send(f"command parkour replay load {name}")
    if expect_cursor(loaded, name, length, playing=False) != 0:
        raise RuntimeError("Studio loaded the replay after its original spawn")
    played = send("command parkour replay play")
    expect_cursor(played, name, length, playing=True)
    time.sleep(.25)
    paused = send("command parkour replay pause")
    cursor = expect_cursor(paused, name, length, playing=False)
    if cursor == 0:
        raise RuntimeError("Studio playback cursor did not advance")
    advanced = cursor
    deadline = time.monotonic() + max(30., length / 10.)
    while cursor < length:
        send("command parkour replay play")
        time.sleep(min(5., (length - cursor) / 20. + .25))
        paused = send("command parkour replay pause")
        cursor = expect_cursor(paused, name, length, playing=False)
        if time.monotonic() >= deadline and cursor < length:
            raise RuntimeError(f"Studio playback did not reach the final tick of {name}")
    send("command parkour replay stop")
    send("command forceload remove all")
    return {"name": name, "course_id": course["id"], "load": loaded["chat"], "play": played["chat"],
            "end": paused["chat"], "first_advance_ticks": advanced, "final_tick": cursor, "recorded_ticks": length}


def verify(args):
    root = args.ghosts.resolve(strict=True)
    entries = json.loads((root / "manifest.json").read_bytes())["ghosts"]
    if not entries:
        raise ValueError("Studio verification needs at least one exported ghost")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scratch = out / "disposable"
    scratch.mkdir()
    endpoint = scratch / "endpoint.json"
    client = args.client.resolve(strict=True)
    resources = args.resources.resolve(strict=True)
    env = {**os.environ, "HORIZON_TELEMETRY_URL": "off", "HORIZON_NO_DISCORD": "1", "PARKOUR_REPLAY_DIR": str(root)}
    command = [str(client), "--offscreen", "--control-socket", str(endpoint), "--resources", str(resources),
               "--world", "Parkour-Ghost-Audit", "--seed", "42", "--creative", "--render-distance", "6",
               "--test-terrain", "--width", "640", "--height", "400", "--home", str(scratch), "--game-dir", str(scratch)]
    results = []
    with ExitStack() as stack:
        log = stack.enter_context((out / "client.log").open("wb"))
        process = subprocess.Popen(command, cwd=scratch, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)

        def stop_failed_client():
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

        stack.callback(stop_failed_client)
        wait_for(endpoint.exists, 90, "Studio's offscreen control endpoint did not appear")
        credentials = json.loads(endpoint.read_bytes())
        connection = stack.enter_context(socket.create_connection(("127.0.0.1", credentials["port"]), timeout=35))
        stream = stack.enter_context(connection.makefile("r", encoding="utf-8"))

        def send(line):
            connection.sendall((line + "\n").encode())
            encoded = stream.readline()
            if not encoded:
                raise RuntimeError("Studio closed its control connection")
            reply = json.loads(encoded)
            if "error" in reply:
                raise RuntimeError("Studio control command failed" if line.startswith("auth ") else reply["error"])
            return reply

        send("auth " + credentials["token"])

        def world_ready():
            state = send("state")
            return state.get("screen") == "playing" and state.get("player") is not None

        wait_for(world_ready, 60, "Studio Creative world did not open")
        send("command gamemode spectator @s")
        send("command time set noon")
        for entry in entries:
            checked = playback(send, root, entry)
            results.append(checked)
            print(json.dumps(checked), flush=True)
        send("quit")
        if process.wait(timeout=30) != 0:
            raise RuntimeError("Studio did not close cleanly after verification")
    write_json(out / "summary.json", {"client_sha256": digest(client), "ghosts": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghosts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--client", type=Path, default=ROOT / ".local/windows/target/fast/horizon-client.exe")
    parser.add_argument("--resources", type=Path, default=ROOT / "minecraft/resources/26.3")
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
