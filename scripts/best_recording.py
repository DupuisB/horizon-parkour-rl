"""Versioned publication of complete native training episodes."""

import ctypes
from hashlib import sha256
import json
from math import isfinite

from overnight_report import write_json


def geometry_hash(course):
    # Same compact tuple encoding as the frozen benchmark. Spawn and identity
    # are covered separately by the SHA-256 of the complete course file.
    def cell(position):
        return {axis: position[axis] for axis in "xyz"}

    blocks = [{"position": cell(block["position"]), "id": block["id"]}
              for block in course["blocks"]]
    blocks.sort(key=lambda block: tuple(block["position"].values()))
    goal = {corner: cell(course["goal"][corner]) for corner in ("min", "max")}
    payload = (course["format_version"], blocks, goal)
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def validate_recording(course, row, trace):
    frames = trace["frames"]
    spawn = course["spawn"]
    yaw = ctypes.c_float(spawn["yaw"]).value
    if yaw == 180.0:
        yaw = -180.0
    action_version = trace["action_version"]
    if (trace["course"] != course["id"] or action_version not in (3, 4, 5)
            or not 1 <= row["ticks"] <= 1200 or len(frames) != row["ticks"] + 1
            or frames[0]["position"] != spawn["position"] or frames[0]["yaw"] != yaw
            or row["status"] not in {"success", "fell", "truncated"}
            or frames[-1]["status"] != row["status"]
            or not 0 <= row["route_progress"] <= 1 or not isfinite(row["reward"])
            or type(row["env_ticks"]) is not int or row["env_ticks"] < row["ticks"]):
        raise ValueError("invalid completed native training episode")
    for index, frame in enumerate(frames):
        action, heading = frame["action"], frame["heading"]
        if (frame["tick"] != index or (frame["status"] == "running") != (index < len(frames) - 1)
                or len(frame["position"]) != 3 or not all(map(isfinite, frame["position"]))
                or not -180 <= frame["yaw"] < 180
                or (action_version == 5 and not valid_crouch(frame, index))
                or (index == 0 and (action is not None or heading is not None))
                or (index > 0 and (not isinstance(action, list) or len(action) != 4 or not all(
                    type(value) is int and 0 <= value <= limit
                    for value, limit in zip(action, (2, 2, 1, 1)))
                    or type(heading) is not int or not 0 <= heading <= (6 if action_version >= 4 else 5)))):
            raise ValueError(f"invalid native replay frame at tick {index}")


def valid_crouch(frame, index):
    crouch = frame.get("crouch")
    return crouch is None if index == 0 else type(crouch) is bool


class BestRecording:
    def __init__(self, run, course, course_sha256, *, record_attempts=False):
        self.run = run
        self.course = course
        self.course_sha256 = course_sha256
        self.geometry_sha256 = geometry_hash(course)
        self.episode = 0
        self.record_attempts = record_attempts
        if record_attempts:
            (run / "attempts").mkdir()

    def publish(self, episode, row, trace, *, best=True):
        if (episode <= self.episode or row["stream"] != "training"
                or (self.record_attempts and episode != self.episode + 1)
                or row["id"] != f"train-{episode:08}"):
            raise ValueError("expected a newer native training episode")
        if not (best or self.record_attempts):
            return
        validate_recording(self.course, row, trace)
        relative = f"replays/{row['id']}.json"
        write_json(self.run / relative, trace, pretty=False, replace=False)
        replay_sha256 = sha256((self.run / relative).read_bytes()).hexdigest()
        manifest = {
            "version": 1, "stream": "training", "episode": episode, "id": row["id"],
            "env_ticks": row["env_ticks"], "reward": row["reward"], "ticks": row["ticks"],
            "outcome": row["status"], "success": row["status"] == "success",
            "progress": row["route_progress"], "course_id": self.course["id"],
            "course_sha256": self.course_sha256, "geometry_sha256": self.geometry_sha256,
            "trace": relative, "trace_sha256": replay_sha256,
        }
        if self.record_attempts:
            # Readers can follow this cursor only after the trace and its
            # sequential manifest have both been committed.
            write_json(self.run / f"attempts/{row['id']}.json", manifest, pretty=False, replace=False)
            write_json(self.run / "latest-attempt.json", manifest, pretty=False)
        if best:
            write_json(self.run / "latest-best.json", manifest, pretty=False)
        self.episode = episode
