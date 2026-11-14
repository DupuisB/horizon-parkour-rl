"""Versioned publication of complete native training episodes."""

import ctypes
from hashlib import sha256
import json
from math import isfinite
import os
import stat
from time import sleep

from overnight_report import json_text, windows_replace, write_bytes, write_json
from safe_files import open_shared_read


class ReplayConflict(ValueError):
    """An immutable name already contains different bytes; never adopt it."""


def immutable_bytes(path, expected, *, staging=None):
    try:
        write_bytes(path, expected, replace=False, staging=staging)
    except FileExistsError:
        pass
    else:
        # The atomic create published exactly the bytes we serialized. Only
        # an existing name needs read-back verification before adoption.
        return
    verify_immutable(path, expected)


def verify_immutable(path, expected):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ReplayConflict(f"immutable replay is not a regular non-reparse file: {path}")
    with open_shared_read(path, binary=True) as file:
        if file.read(len(expected) + 1) != expected:
            raise ReplayConflict(f"immutable replay content mismatch: {path}")
        if os.fstat(file.fileno()).st_nlink != 1:
            raise ReplayConflict(f"immutable replay has multiple links: {path}")


def immutable_json(path, data):
    expected = json_text(data, pretty=False).encode("utf-8")
    try:
        write_json(path, data, pretty=False, replace=False)
    except FileExistsError:
        pass
    verify_immutable(path, expected)
    return sha256(expected).hexdigest()


def replace_head(source, destination):
    if os.name != "nt" or not destination.exists():
        source.replace(destination)
        return
    # ReplaceFileW permits existing shared readers to finish on the old file.
    # A backup changes 1176 to leave both original names intact; on 1177 the
    # old head is at the backup name. Never blindly retry a partial replacement.
    backup = source.with_name(source.name + ".previous")
    try:
        windows_replace(source, destination, backup)
    except OSError as error:
        if getattr(error, "winerror", None) == 1177:
            # Destination is absent in this documented state. Restore by rename,
            # never by copying over a head. Keep backup if restoration fails.
            try:
                backup.replace(destination)
            except OSError as restore_error:
                failure = OSError(f"live replay head recovery failed; previous head retained at {backup}: {restore_error}")
                failure.winerror = 1177
                raise failure from error
        raise
    else:
        backup.unlink(missing_ok=True)


class OptionalReplayPublication:
    """Bound I/O recovery without swallowing core persistence/programming errors.

    Exhaustion disables recording for this run. Legacy feeds require contiguous
    manifests, and managed feeds must stop when a storage failure leaves unknown state.
    """
    def __init__(self):
        self.diagnostics = {"status": "healthy", "failures": 0, "retries": 0}

    def run(self, operation, episode):
        if self.diagnostics["status"] == "disabled":
            return False
        for attempt in range(3):
            try:
                operation()
                return True
            except (OSError, ReplayConflict) as error:
                code = getattr(error, "winerror", None)
                self.diagnostics.update(
                    failures=self.diagnostics["failures"] + 1,
                    episode=episode, error=str(error), winerror=code,
                    error_kind="replay_integrity" if isinstance(error, ReplayConflict) else "optional_replay_io",
                )
                # 1175 preserves both names. Sharing/access/open races may clear.
                # 1176/1177, disk-full, invalid paths and unknown errors are NOT
                # blindly retried. Required writes never pass through this guard.
                if code in {2, 5, 32, 33, 1175} and attempt < 2:
                    self.diagnostics["retries"] += 1
                    sleep(0.01)
                    continue
                self.diagnostics["status"] = "disabled"
                print(f"Optional live replay publication disabled at episode {episode}: {error}. "
                      "PPO and required persistence continue; replay heads may be stale.", flush=True)
                return False


def training_manifest(course, course_sha256, geometry_sha256, episode, row, replay_sha256):
    return {
        "version": 1, "stream": "training", "episode": episode, "id": row["id"],
        "env_ticks": row["env_ticks"], "reward": row["reward"], "ticks": row["ticks"],
        "outcome": row["status"], "success": row["status"] == "success",
        "progress": row["route_progress"], "course_id": course["id"],
        "course_sha256": course_sha256, "geometry_sha256": geometry_sha256,
        "trace": f"replays/{row['id']}.json", "trace_sha256": replay_sha256,
    }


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
    if (trace["course"] != course["id"] or action_version not in (3, 4, 5, 7)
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
                or (action_version in (5, 7) and not valid_crouch(frame, index))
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
        self.committed_manifest = None
        self.committed_best = None
        self.record_attempts = record_attempts

    def publish(self, episode, row, trace, *, best=True):
        if (episode < self.episode or episode < 1 or row["stream"] != "training"
                or (self.record_attempts and episode not in (self.episode, self.episode + 1))
                or row["id"] != f"train-{episode:08}"):
            raise ValueError("expected a newer native training episode")
        if not (best or self.record_attempts):
            return
        validate_recording(self.course, row, trace)
        relative = f"replays/{row['id']}.json"
        replay_sha256 = immutable_json(self.run / relative, trace)
        manifest = training_manifest(self.course, self.course_sha256, self.geometry_sha256,
                                     episode, row, replay_sha256)
        if self.record_attempts:
            # Readers can follow this cursor only after the trace and its
            # sequential manifest have both been committed.
            (self.run / "attempts").mkdir(exist_ok=True)
            immutable_json(self.run / f"attempts/{row['id']}.json", manifest)
        if episode == self.episode:
            if manifest != self.committed_manifest or best != self.committed_best:
                raise ReplayConflict("completed replay retry differs from committed publication")
            return
        if self.record_attempts:
            write_json(self.run / "latest-attempt.json", manifest, pretty=False, replace_using=replace_head)
        if best:
            write_json(self.run / "latest-best.json", manifest, pretty=False, replace_using=replace_head)
        self.episode = episode
        self.committed_manifest = manifest
        self.committed_best = best
