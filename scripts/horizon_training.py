"""Trusted local controller for the Horizon Creative training commands."""

from contextlib import contextmanager
from hashlib import sha256
import process_lock as fcntl
from heapq import nlargest
import json
from math import floor, isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import sleep, time

from index_runs import MAX_JSON_BYTES, build_run
from overnight import ROOT, ROUTE_PROFILE, launch, parser_for_commands, request_stop, validate_custom_geometry
from overnight_report import read_json, run_status, write_json
from resume_archive import archive_json
from safe_files import read_course_file
import studio_config

PRESETS = ROOT / "native/parkour-ai/training-presets.json"
RUNS = ROOT / "artifacts/horizon-training"
CONTROL = ROOT / ".local/m8c2-training"
RUN_NAME = re.compile(r"run-\d{8}T\d{6}\.\d{6}Z-[a-z0-9_]+")
COURSE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
WORLD_ID = re.compile(r"[a-f0-9]{64}")
STALE_SECONDS = 10
ASSOCIATION = "save-association.json"
RECENT_RUNS = 8
TAIL_BYTES = 64 * 1024


def experiment_id(run):
    return "horizon-" + run.name.removeprefix("run-").lower().replace(".", "-")


class ChatError(ValueError):
    """A short actionable error safe to return to the native chat client."""


def profile(config):
    # The original preset schema omits the versions. It uses the six-jump
    # contract. Custom runs freeze all three versions in config.json.
    reward = config.get("reward_version", "six_jump_route_v1")
    label = {
        "six_jump_route_v1": "Six-jump route",
        "m1_ordered_route_v1": "Six-jump-style route",
        "m1_goal_distance_v4": "M9a",
    }.get(reward, "Custom course")
    observation = 3 if reward.startswith("m1_goal_distance_") else 2
    return {"name": label, "action": config.get("action_version", 3),
            "observation": config.get("observation_version", observation), "reward": reward}


def profile_line(config):
    info = profile(config)
    return (f"{info['name']} | Action v{info['action']} | Observation v{info['observation']}\n"
            f"Reward {info['reward']}")


def archived_profile(run, config):
    try:
        return studio_config.archive_lines(run, config) or profile_line(config)
    except (OSError, TypeError, ValueError, KeyError) as error:
        print(f"Archived Studio configuration is unavailable: {error}", file=sys.stderr)
        return "Archived effective configuration unavailable"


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
                if isfinite(reward) and 0 <= seconds <= state["seconds"]:
                    return {"mean": reward, "ticks": row["env_ticks"],
                            "age": age + state["seconds"] - seconds}
        except (KeyError, TypeError, ValueError):
            continue
    return None


def read_worker_state(run):
    # ReplaceFileW can briefly hide the destination from an independent read.
    # Retry only a missing file and preserve a real missing or invalid heartbeat.
    for attempt in range(4):
        try:
            modified = (run / "state.json").stat().st_mtime
            return run_status(run), modified
        except FileNotFoundError:
            if attempt == 3:
                raise
            sleep(0.01)


class Controller:
    def __init__(self, root, control, world_id=None):
        self.root = root
        self.control = control
        if world_id is not None and not WORLD_ID.fullmatch(world_id):
            raise ChatError("World identity is invalid. Reopen the save and try again.")
        self.world_id = world_id

    @contextmanager
    def transaction(self):
        self.control.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.control / "controller.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def pointer(self, filename):
        try:
            name = read_json(self.control / filename)
        except FileNotFoundError:
            return None
        if not isinstance(name, str) or not RUN_NAME.fullmatch(name):
            raise ChatError("Invalid local training metadata.")
        run = self.root / name
        if not run.is_dir() or run.resolve() != run:
            raise ChatError(f"Experiment directory is missing or unavailable for {experiment_id(run)}.")
        return run

    def latest(self):
        run = self.pointer("latest.json")
        if run is None:
            raise ChatError("No Horizon training run recorded. Use /parkour train presets.")
        return run

    def world_pointer(self):
        return f"world-{self.world_id}.json"

    @staticmethod
    def bound_world(run):
        try:
            binding = read_json(run / ASSOCIATION)
        except FileNotFoundError:
            return None
        if (binding["run"] != run.name or not WORLD_ID.fullmatch(binding["world_id"])
                or not WORLD_ID.fullmatch(binding["course_sha256"])
                or binding["course_sha256"] != read_json(run / "config.json")["course_sha256"]):
            raise ChatError("Run association metadata is invalid.")
        return binding["world_id"]

    def associated(self):
        if self.world_id is None:
            return self.latest()
        run = self.pointer(self.world_pointer())
        if run is not None and self.bound_world(run) != self.world_id:
            raise ChatError("Run association does not match this save. Check controller metadata.")
        return run

    def background(self, own):
        try:
            run = self.pointer("latest.json")
            if run is None or run == own:
                return None
            world = self.bound_world(run)
            state = run_status(run)
        except (KeyError, OSError, TypeError, ValueError) as error:
            print(f"Training background run unavailable: {error}", file=sys.stderr)
            return "Background run metadata unavailable"
        if own is not None and not state["active"]:
            return None
        if world == self.world_id:
            label = "Latest run has no verified save association"
        elif world:
            label = "Run belongs to another save"
        else:
            label = "Legacy or CLI run has no save association"
        return f"{label} | {experiment_id(run)} | {state['status']}"

    def start(self, name, expected_hash):
        preset = read_json(PRESETS).get(name)
        if preset is None or preset["sha256"] != expected_hash:
            raise ChatError("Unknown or incompatible preset. Rebuild the client and use /parkour train presets.")
        args = parser_for_commands().parse_args([
            "start", "--root", str(self.root), "--course", preset["course"],
            "--record-attempts",
            "--seconds", str(preset["seconds"]), "--steps", str(preset["steps"]),
            "--eval-every", str(preset["eval_every"]), "--eval-samples", str(preset["eval_samples"]),
        ])
        return self.launch(args, expected_hash)

    def course_path(self, name, expected_hash):
        if not COURSE_NAME.fullmatch(name) or not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
            raise ChatError("Invalid export name. Use lowercase letters, digits, hyphens or underscores.")
        directory = os.environ.get("PARKOUR_EXPORT_DIR")
        if not directory:
            raise ChatError("Course export directory is unavailable. Relaunch Parkour AI.")
        directory = Path(directory)
        if self.world_id is not None:
            directory = directory / self.world_id
        course = directory / f"{name}.json"
        if self.world_id is not None and not course.is_file():
            raise ChatError(f"Export {name} in this save with /parkour export {name} first.")
        return course

    def start_custom(self, name, expected_hash, profile_name="m9a", seconds=600):
        if type(seconds) is not int or not 15 <= seconds <= 600:
            raise ChatError("Use a training duration of 15 to 600 seconds.")
        course = self.course_path(name, expected_hash)
        args = parser_for_commands().parse_args([
            "start", "--root", str(self.root), "--course-file", str(course),
            "--custom-profile", profile_name,
            "--record-attempts",
            "--seconds", str(seconds), "--steps", "1048576", "--eval-samples", "3",
        ])
        return self.launch(args, expected_hash, name)

    def start_studio(self, name, expected_hash, profile_id, seconds):
        if self.world_id is None:
            raise ChatError("Studio training requires an active save.")
        profile = studio_config.profiles().get(profile_id)
        if profile is None:
            raise ChatError("Unknown Studio training combination. Choose a listed training mode.")
        if seconds not in (30, 60, 180, 600):
            raise ChatError("Choose a Studio duration of 30, 60, 180 or 600 seconds.")
        fall_below_y = None
        if profile["task"] == "named_route_v1":
            preset = read_json(PRESETS)["six-jump-smoke"]
            if (name, expected_hash, seconds) != (preset["course"], preset["sha256"], preset["seconds"]):
                raise ChatError("The original smoke run requires the built-in six-jump course and 60 seconds.")
            course_args = ["--course", name]
            steps, eval_every, eval_samples = (preset[key] for key in ("steps", "eval_every", "eval_samples"))
        else:
            course = self.course_path(name, expected_hash)
            data = read_course_file(course)
            if sha256(data).hexdigest() != expected_hash:
                raise ChatError("The export changed. Verify the course and start it again.")
            definition = archive_json(data)
            if definition.get("id") != name:
                raise ChatError("The export ID must match the selected course.")
            if profile["requires_route"] and not definition.get("route"):
                raise ChatError("This mode needs valid authored intermediate targets. Edit and export the course.")
            axes = validate_custom_geometry(definition)
            fall_below_y = float(min(floor(definition["spawn"]["position"][1]), min(axes[1])) - 4)
            if not isfinite(fall_below_y):
                raise ChatError("The course fall cutoff must be finite.")
            course_args = ["--course-file", str(course)]
            steps, eval_every, eval_samples = 1048576, 131072, 3
        with TemporaryDirectory(prefix="parkour-studio-") as scratch:
            output = Path(scratch) / "resolved-config.json"
            identity = studio_config.resolve(profile, output, seconds=seconds, steps=steps,
                                             eval_every=eval_every, eval_samples=eval_samples,
                                             fall_below_y=fall_below_y)
            args = parser_for_commands().parse_args([
                "start-config", str(output), identity, "--root", str(self.root), *course_args,
            ])
            return self.launch(args, expected_hash, name)

    def launch(self, args, expected_hash, expected_course_id=None):
        def publish(run):
            if self.world_id is not None:
                write_json(run / ASSOCIATION, {"run": run.name, "world_id": self.world_id,
                                               "course_sha256": expected_hash})
                write_json(self.control / self.world_pointer(), run.name)
            write_json(self.control / "latest.json", run.name)

        with self.transaction(), (self.control / "active.lock").open("ab") as active:
            try:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                notice = self.background(self.associated()) if self.world_id is not None else None
                if notice:
                    notice = notice.split(" | ", 1)[0]
                raise ChatError(f"A worker is already active. Check /parkour train status."
                                + (f" {notice}." if notice else "")) from None
            run = launch(args, lifetime_lock=active, course_sha256=expected_hash,
                         expected_course_id=expected_course_id, on_create=publish)
            config = read_json(run / "config.json")
        summary = "\n".join(archived_profile(run, config).splitlines()[:2])
        return f"Training started: {experiment_id(run)}\n{config['course_id']} | starting | {summary}"

    def stop(self):
        with self.transaction():
            run = self.associated()
            if run is None:
                notice = self.background(None)
                return "No worker for this save. No stop sent." + (f"\n{notice}" if notice else "")
            state, _ = read_worker_state(run)
            if state["status"] in {"starting", "running", "finalizing"} and request_stop(run):
                return f"Stop requested for {experiment_id(run)}. Check status for finalization."
            notice = self.background(run) if self.world_id is not None else None
            return (f"{experiment_id(run)} is {state['status']}. No stop needed."
                    + (f"\n{notice}" if notice else ""))

    def status(self):
        with self.transaction():
            run = self.associated()
            background = self.background(run) if self.world_id is not None else None
            if run is None:
                return {"run": None, "notice": "No training run for this save.", "background": background}
            state, modified = read_worker_state(run)
            config = read_json(run / "config.json")
        age = max(0, time() - modified)
        entry, warnings = build_run(self.root, run, experiment_id(run), state=state)
        return {
            "run": entry, "active": state["active"], "heartbeat_age": age,
            "stop_requested": (run / "stop.requested").is_file(),
            "error": state.get("error"),
            "reward": last_reward(run, state, age),
            "warning": warnings[-1] if warnings else None,
            "profile": archived_profile(run, config),
            "optimized_ticks": state.get("trained_ticks"),
            "native_successes": state.get("training_successes"),
            "training_episodes": state.get("training_episodes"),
            "best_return": state.get("best_training_reward"),
            "training_proximity": state.get("best_training_progress"),
            "custom_course": config.get("reward_version", "").startswith("m1_goal_distance_"),
            "task_version": config.get("task_version"),
            "stale": state["active"] and age >= STALE_SECONDS,
            "background": background,
        }

    def logs(self):
        with self.transaction():
            run = self.associated()
            if run is None:
                return "No training log for this save. Check /parkour train status."
        path = run / "train.log"
        try:
            rows = tail(path, 4096)
        except FileNotFoundError:
            rows = []
        if self.world_id is not None:
            print(f"Parkour worker log: {path}", file=sys.stderr)
            for line in rows[-4:]:
                print(line.decode(errors="replace")[-240:], file=sys.stderr)
            return f"Worker log for {experiment_id(run)} is in the Horizon log."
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
    scoped = words[:1] == ["--world"]
    try:
        world = None
        if scoped:
            if len(words) < 3:
                raise ChatError("Missing save identity. Reopen the save and try again.")
            world, *words = words[1:]
        controller = Controller(
            Path(os.environ.get("PARKOUR_TRAIN_DIR", RUNS)).resolve(),
            Path(os.environ.get("PARKOUR_TRAIN_CONTROL", CONTROL)).resolve(),
            *([world] if scoped else []),
        )
        match words:
            case ["start", preset, sha256]:
                result = controller.start(preset, sha256)
            case ["start-custom", name, sha256]:
                result = controller.start_custom(name, sha256)
            case ["start-custom", name, sha256, profile_name] if profile_name == ROUTE_PROFILE:
                result = controller.start_custom(name, sha256, profile_name)
            case ["start-custom", name, sha256, profile_name, seconds] if profile_name in {"m9a", ROUTE_PROFILE}:
                if not re.fullmatch(r"[0-9]{1,3}", seconds):
                    raise ChatError("Use a training duration of 15 to 600 seconds.")
                result = controller.start_custom(name, sha256, profile_name, int(seconds))
            case ["start-studio", name, sha256, profile_id, seconds] if seconds in {"30", "60", "180", "600"}:
                result = controller.start_studio(name, sha256, profile_id, int(seconds))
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
    except (KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        print(f"Training: {error}", file=sys.stderr)
        if scoped:
            if isinstance(error, ChatError):
                message = str(error)
            elif words[0] in {"start", "start-custom", "start-studio"}:
                if "prepared Minecraft 26.3 bundle" in str(error):
                    message = "Install the prepared Minecraft 26.3 bundle, then relaunch. See docs/HORIZON_INTEGRATION.md."
                elif "changed after verification" in str(error):
                    message = "The export changed. Verify the course and start it again."
                else:
                    message = "Worker could not start. See the Horizon log for details."
            else:
                message = "Training data is unavailable. See the Horizon log for details."
            print(message)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
