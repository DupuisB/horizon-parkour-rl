#!/usr/bin/env python3
"""Build a compact Horizon browser index from explicit, read-only overnight archives."""

import argparse
from datetime import datetime
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import sys

from overnight_report import read_json, read_rows, run_status, write_text
from best_recording import valid_crouch


INDEX = "parkour-runs.json"
MAX_JSON_BYTES = 4 * 1024 * 1024
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
PART = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
OUTCOMES = {"success", "fell", "truncated", "invalid_player_state", "physics_error"}
METRICS = ("training-updates.jsonl", "training-episodes.jsonl", "evaluations.jsonl",
           "evaluation-episodes.jsonl", "checkpoints.jsonl", "replays.jsonl")


def relative_file(root, path):
    """Return a plain, contained archive path with no symbolic links."""
    relative = path.relative_to(root).as_posix()
    if len(relative) > 512 or not all(PART.fullmatch(part) for part in relative.split("/")):
        raise ValueError(f"unsupported archive path {relative!r}")
    if path.resolve() != path:
        raise ValueError(f"symbolic link in archive path {relative!r}")
    if not path.is_file() or path.stat().st_nlink != 1 or not path.stat().st_size:
        raise ValueError(f"missing, empty or linked archive file {relative!r}")
    return relative


def artifact(root, path):
    relative = relative_file(root, path)
    with path.open("rb") as file:
        data = file.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{relative} exceeds 4 MiB")
    return {"path": relative, "sha256": sha256(data).hexdigest()}, json.loads(data)


def complete_evaluation(summary, mode):
    row = summary.get(mode)
    if row is None:
        return None
    count, successes = row["episodes"], row["successes"]
    if not count > 0 or not 0 <= successes <= count or row["success_rate"] != successes / count:
        raise ValueError(f"inconsistent {mode} full-course completion counts")
    return {"episodes": count, "successes": successes}


def snapshot(root, run, course, checkpoint, evaluation, replay):
    snapshot_id = evaluation["summary"]["best_attempt"]
    if not NAME.fullmatch(snapshot_id):
        raise ValueError(f"invalid trace ID {snapshot_id!r}")
    if (replay["id"] != snapshot_id or replay["checkpoint"] != evaluation["checkpoint"]
            or "evaluation" not in replay["roles"] or replay["stream"] != "evaluation"):
        raise ValueError("replay row does not match the completed evaluation")
    if replay["trace"] != f"replays/{snapshot_id}.json":
        raise ValueError("unexpected replay path")
    trajectory, episode = artifact(root, run / replay["trace"])
    if "trace_sha256" in replay and replay["trace_sha256"] != trajectory["sha256"]:
        raise ValueError("archived replay SHA-256 mismatch")
    frames = episode["frames"]
    action_version = episode.get("action_version")
    if action_version not in (None, 1, 2, 3, 4, 5, 7) or (
        action_version in (2, 3, 4, 5, 7) and any(
            frame.get("yaw") is None
            or (action_version >= 3 and i > 0 and frame.get("heading") is None)
            or (action_version in (5, 7) and (
                not valid_crouch(frame, i)
                or (i > 0 and (type(frame["heading"]) is not int or not 0 <= frame["heading"] <= 6))
            ))
            for i, frame in enumerate(frames)
        )
    ):
        raise ValueError("unsupported action version or missing recorded control data")
    outcome = evaluation["summary"]["best_attempt_status"]
    progress = evaluation["summary"]["best_attempt_progress"]
    if (episode["course"] != course["id"] or len(frames) < 2
            or frames[0]["position"] != course["spawn"]["position"]
            or len(frames) != replay["ticks"] + 1
            or outcome not in OUTCOMES or frames[-1]["status"] != outcome
            or outcome != replay["status"] or progress != replay["route_progress"]
            or not 0 <= progress <= 1
            or any(frame["tick"] != i or (frame["status"] == "running") != (i < len(frames) - 1)
                   for i, frame in enumerate(frames))):
        raise ValueError("incomplete trace or course, outcome or progress mismatch")
    return {"id": snapshot_id, "training_ticks": evaluation["trained_ticks"],
            "outcome": outcome, "progress": progress,
            "trajectory": trajectory, "checkpoint": checkpoint, "tags": []}


def started_utc(run):
    match = re.fullmatch(r"run-(\d{8}T\d{6}\.\d{6}Z)-[a-z0-9_]+", run.name)
    return (datetime.strptime(match[1], "%Y%m%dT%H%M%S.%fZ").isoformat() + "Z"
            if match else None)


def build_run(root, run, name, *, state=None):
    if not NAME.fullmatch(name):
        raise ValueError(f"invalid experiment ID {name!r}")
    course_ref, course = artifact(root, run / "course.json")
    config_ref = relative_file(root, run / "config.json")
    config = read_json(run / "config.json")
    if (config["schema"] != 1 or course["format_version"] != 1
            or not NAME.fullmatch(course["id"]) or config.get("course_id", course["id"]) != course["id"]):
        raise ValueError("expected overnight schema 1 with a matching M1 course")
    provenance = run / "provenance.json"
    if provenance.exists() and read_json(provenance)["course_sha256"] != course_ref["sha256"]:
        raise ValueError("course differs from training provenance")

    # Snapshot the atomic heartbeat before reading the append-only journals.
    # Newer evaluation rows belong to a subsequent refresh.
    if state is None:
        state = run_status(run)
    ticks, trained = state.get("ticks"), state.get("trained_ticks")
    elapsed, progress = state.get("seconds"), state.get("max_progress")
    if ((elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0))
            or (progress is not None and not 0 <= progress <= 1)):
        raise ValueError("invalid elapsed time or best route progress")
    warnings = []
    warning_count = 0

    def warn(message):
        nonlocal warning_count
        warning_count += 1
        if len(warnings) < 32:
            warnings.append(message)

    replay_rows = {}
    for row in read_rows(run / "replays.jsonl"):
        if row["stream"] != "evaluation" or "evaluation" not in row["roles"]:
            continue
        replay_rows[row["id"]] = row
        if len(replay_rows) > 1024:
            raise ValueError("run exceeds 1,024 evaluation recordings")
    best_path = state.get("best_checkpoint")
    latest_path = (state.get("latest_checkpoint") or {}).get("checkpoint")
    referenced = {best_path, latest_path, *(row["checkpoint"] for row in replay_rows.values())}
    checkpoints = {}
    for row in read_rows(run / "checkpoints.jsonl"):
        if trained is None or row["trained_ticks"] > trained or row["env_ticks"] > ticks:
            continue
        checkpoint = row["checkpoint"]
        try:
            if checkpoint != f"checkpoints/ticks-{row['trained_ticks']:012}.zip":
                raise ValueError("unexpected checkpoint path")
            relative = relative_file(root, run / checkpoint)
            if "replay_retention" in config and checkpoint not in referenced:
                continue
            with (run / checkpoint).open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("checkpoint SHA-256 mismatch")
        except (OSError, ValueError) as error:
            warn(f"{checkpoint}: {error}")
            continue
        if checkpoint in referenced:
            checkpoints[checkpoint] = relative, row["trained_ticks"]

    snapshots = []
    latest_evaluation = None
    last_eval_step = -1
    for row in read_rows(run / "evaluations.jsonl"):
        step = row["trained_ticks"]
        if trained is None or step > trained or row["env_ticks"] > ticks:
            continue
        if step <= last_eval_step:
            raise ValueError("evaluation steps must be unique and increasing")
        last_eval_step = step
        latest_evaluation = {
            "training_ticks": step,
            **{mode: complete_evaluation(row["summary"], mode) for mode in ("sampled", "greedy")},
        }
        snapshot_id = row["summary"]["best_attempt"]
        if row["summary"].get("best_attempt_archived") is False:
            if snapshot_id in replay_rows:
                warn(f"{snapshot_id}: evaluation archive flag disagrees with replay journal")
            continue
        try:
            checkpoint, checkpoint_step = checkpoints[row["checkpoint"]]
            if step != checkpoint_step:
                raise ValueError("evaluation and checkpoint steps differ")
            entry = snapshot(root, run, course, checkpoint, row, replay_rows[snapshot_id])
        except (KeyError, IndexError, OSError, TypeError, ValueError) as error:
            warn(f"{snapshot_id}: unavailable recorded snapshot ({error})")
            continue
        if row["phase"] == "initial":
            entry["tags"].append("early")
        snapshots.append(entry)

    best = checkpoints.get(best_path, (None, None))[0]
    latest = checkpoints.get(latest_path, (None, None))[0]
    for entry in snapshots:
        if entry["checkpoint"] == best:
            entry["tags"].append("best")
        if entry["training_ticks"] == last_eval_step:
            entry["tags"].append("latest")
            if state["status"] in {"completed", "stopped"} and entry["checkpoint"] == latest:
                entry["tags"].append("final")
    if warning_count > len(warnings):
        warnings.append(f"{warning_count - len(warnings)} additional archive warnings omitted")

    def optional_file(name):
        try:
            return relative_file(root, run / name)
        except (OSError, ValueError):
            return None

    return {
        "id": name, "archive_id": run.name, "course_id": course["id"], "course": course_ref,
        "status": state["status"], "env_ticks": ticks, "elapsed_seconds": elapsed, "best_progress": progress,
        "seed": config.get("seed"), "started_utc": started_utc(run), "config": config_ref,
        "report": optional_file("report.html"), "metrics": [path for name in METRICS if (path := optional_file(name))],
        "best_checkpoint": best, "latest_checkpoint": latest, "latest_evaluation": latest_evaluation,
        "snapshots": snapshots,
    }, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help=f"experiment directory containing the output {INDEX}")
    parser.add_argument("--run", action="append", required=True, metavar="ID=RELATIVE_RUN_DIRECTORY")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if any((root / name).exists() for name in ("config.json", "state.json", "course.json")):
            raise ValueError("the index root must be separate from the run archives")
        entries = {}
        for spec in args.run:
            name, sep, path = spec.partition("=")
            if not sep or not path or name in entries:
                raise ValueError(f"expected a unique ID=RELATIVE_RUN_DIRECTORY, got {spec!r}")
            run = (root / path).resolve()
            if not run.is_relative_to(root) or run == root:
                raise ValueError("run directory must be below the experiment root")
            entry, warnings = build_run(root, run, name)
            for warning in warnings:
                print(f"{name}: {warning}", file=sys.stderr)
            entries[name] = entry
        if len(entries) > 128:
            raise ValueError("index exceeds 128 runs")
        data = json.dumps({"version": 1, "runs": [entries[name] for name in sorted(entries)]},
                          indent=2, allow_nan=False) + "\n"
        if len(data.encode()) > MAX_JSON_BYTES:
            raise ValueError("index exceeds 4 MiB")
        write_text(root / INDEX, data)
        print(f"Indexed {len(entries)} experiments and {sum(len(run['snapshots']) for run in entries.values())} snapshots: {root / INDEX}")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Could not index runs: {error}\n")


if __name__ == "__main__":
    main()
