"""Trusted local controller for the Horizon Creative training commands."""

from contextlib import contextmanager
import process_lock as fcntl
from heapq import nlargest
import json
import math
import os
from pathlib import Path
import re
import sys
from time import time

from index_runs import MAX_JSON_BYTES, build_run
from overnight import ROOT, launch, parser_for_commands, request_stop
from overnight_report import read_json, run_status, write_json

PRESETS = ROOT / "native/parkour-ai/training-presets.json"
RUNS = ROOT / "artifacts/horizon-training"
CONTROL = ROOT / ".local/m8c2-training"
RUN_NAME = re.compile(r"run-\d{8}T\d{6}\.\d{6}Z-[a-z0-9_]+")
COURSE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
RECENT_RUNS = 8
TAIL_BYTES = 64 * 1024


def experiment_id(run):
    return "horizon-" + run.name.removeprefix("run-").lower().replace(".", "-")


def tail(path, limit):
    """Read only complete trailing lines, including with a concurrent append."""
    with path.open("rb") as file:
        size = file.seek(0, 2)
        offset = max(0, size - limit)
        file.seek(offset)
        rows = file.read(size - offset).split(b"\n")
        return rows[int(offset > 0):-1]


def last_reward(run, state, age):
    try:
        rows = tail(run / "training-updates.jsonl", TAIL_BYTES)
    except FileNotFoundError:
        return None
    for line in reversed(rows):
        try:
            row = json.loads(line)
            if row["env_ticks"] <= state["ticks"]:
                reward, seconds = row["mean_reward"], row["seconds"]
                if reward is None:
                    continue
                if math.isfinite(reward) and 0 <= seconds <= state["seconds"]:
                    return {"mean": reward, "ticks": row["env_ticks"],
                            "age": age + state["seconds"] - seconds}
        except (KeyError, TypeError, ValueError):
            continue
    return None


class Controller:
    def __init__(self, root, control):
        self.root = root
        self.control = control

    @contextmanager
    def transaction(self):
        self.control.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.control / "controller.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def latest(self):
        try:
            name = read_json(self.control / "latest.json")
        except FileNotFoundError:
            raise ValueError("No Horizon training run recorded. Use /parkour train presets.") from None
        if not isinstance(name, str) or not RUN_NAME.fullmatch(name):
            raise ValueError("Invalid local training metadata.")
        run = self.root / name
        if not run.is_dir() or run.resolve() != run:
            raise ValueError(f"Experiment directory is missing or unavailable: {run}")
        return run

    def start(self, name, expected_hash):
        preset = read_json(PRESETS).get(name)
        if preset is None or preset["sha256"] != expected_hash:
            raise ValueError("Unknown or incompatible preset. Rebuild the client and use /parkour train presets.")
        args = parser_for_commands().parse_args([
            "start", "--root", str(self.root), "--course", preset["course"],
            "--record-attempts",
            "--seconds", str(preset["seconds"]), "--steps", str(preset["steps"]),
            "--eval-every", str(preset["eval_every"]), "--eval-samples", str(preset["eval_samples"]),
        ])
        return self.launch(args, expected_hash)

    def start_custom(self, name, expected_hash):
        if not COURSE_NAME.fullmatch(name) or not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
            raise ValueError("Invalid exported course name or fingerprint.")
        directory = os.environ.get("PARKOUR_EXPORT_DIR")
        if not directory:
            raise ValueError("PARKOUR_EXPORT_DIR is unavailable.")
        args = parser_for_commands().parse_args([
            "start", "--root", str(self.root), "--course-file", str(Path(directory) / f"{name}.json"),
            "--record-attempts",
            "--seconds", "600", "--steps", "1048576", "--eval-samples", "3",
        ])
        return self.launch(args, expected_hash, name)

    def launch(self, args, expected_hash, expected_course_id=None):
        with self.transaction(), (self.control / "active.lock").open("ab") as active:
            try:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("A Horizon training worker is already active. Check /parkour train status.") from None
            run = launch(args, lifetime_lock=active, course_sha256=expected_hash,
                         expected_course_id=expected_course_id,
                         on_create=lambda run: write_json(self.control / "latest.json", run.name))
        return f"Training started: {experiment_id(run)}. Use /parkour train status."

    def stop(self):
        with self.transaction():
            run = self.latest()
            state = run_status(run)
            if state["status"] in {"starting", "running", "finalizing"} and request_stop(run):
                return f"Stop requested for {experiment_id(run)}. Check status for finalization."
            return f"{experiment_id(run)} is {state['status']}. No stop needed."

    def status(self):
        with self.transaction():
            run = self.latest()
            # A concurrent atomic replacement can only make this age conservative.
            modified = (run / "state.json").stat().st_mtime
            state = run_status(run)
        age = max(0, time() - modified)
        entry, warnings = build_run(self.root, run, experiment_id(run), state=state)
        return {
            "run": entry, "active": state["active"], "heartbeat_age": age,
            "stop_requested": (run / "stop.requested").is_file(),
            "error": state.get("error"),
            "reward": last_reward(run, state, age),
            "warning": warnings[-1] if warnings else None,
        }

    def logs(self):
        with self.transaction():
            run = self.latest()
        path = run / "train.log"
        try:
            rows = tail(path, 4096)
        except FileNotFoundError:
            rows = []
        lines = [line.decode(errors="replace")[-240:] for line in rows[-4:]]
        return "\n".join([f"Training log: {path}", *(lines or ["No complete log lines yet."])])

    def refresh(self):
        candidates = (path for path in self.root.glob("run-*")
                      if RUN_NAME.fullmatch(path.name) and path.is_dir() and path.resolve() == path)
        entries, warnings = [], []
        for run in nlargest(RECENT_RUNS, candidates):
            try:
                entry, issues = build_run(self.root, run, experiment_id(run))
                entries.append(entry)
                if issues:
                    warnings.append(f"{entry['id']}: {issues[-1]}")
            except (KeyError, OSError, TypeError, ValueError) as error:
                warnings.append(f"{run.name}: {error}")
        return {"index": {"version": 1, "runs": entries}, "warning": warnings[0] if warnings else None}


def main(words):
    controller = Controller(
        Path(os.environ.get("PARKOUR_TRAIN_DIR", RUNS)).resolve(),
        Path(os.environ.get("PARKOUR_TRAIN_CONTROL", CONTROL)).resolve(),
    )
    try:
        match words:
            case ["start", preset, sha256]:
                result = controller.start(preset, sha256)
            case ["start-custom", name, sha256]:
                result = controller.start_custom(name, sha256)
            case ["stop"]:
                result = controller.stop()
            case ["status"]:
                result = controller.status()
            case ["logs"]:
                result = controller.logs()
            case ["refresh"]:
                result = controller.refresh()
            case _:
                raise ValueError("Unsupported training operation.")
        output = result if isinstance(result, str) else json.dumps(result, allow_nan=False)
        if len(output.encode()) > MAX_JSON_BYTES:
            raise ValueError("Training response exceeds 4 MiB.")
        print(output)
        return 0
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Training: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
