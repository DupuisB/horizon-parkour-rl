"""Trusted local controller for the Horizon Creative training commands."""

from contextlib import closing, contextmanager, redirect_stdout
from hashlib import sha256
from heapq import nlargest
import json
from math import floor, isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep, time
from uuid import uuid4

from index_runs import MAX_JSON_BYTES, build_run
from train_cli import ROOT, launch, parser_for_commands, request_stop, validate_custom_geometry
from train_report import read_json, run_status, write_json
import process_lock as fcntl
from resume_archive import archive_json
from safe_files import read_course_file
import studio_config

RUNS = ROOT / "artifacts/horizon-training"
LEGACY_CONTROL = ROOT / ".local/m8c2-training"
CONTROL = ROOT / ".local/studio-training"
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


def archived_profile(run, config):
    try:
        return studio_config.archive_lines(run, config) or "Archived effective configuration unavailable"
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
    for attempt in range(4):
        try:
            modified = (run / "state.json").stat().st_mtime
            return run_status(run), modified
        except OSError as error:
            # ReplaceFileW can briefly deny a shared read while publishing a heartbeat.
            transient = isinstance(error, FileNotFoundError) or getattr(error, "winerror", None) in (32, 33)
            if not transient or attempt == 3:
                raise
            sleep(0.01)


EVALUATION_MODELS = {
    "diverse-voxel": (
        "PARKOUR_EVAL_DIVERSE_VOXEL",
        "artifacts/diverse-voxel-10k/overnight/final/actor.pt",
        "voxel",
    ),
    "diverse-voxel-best": (
        "PARKOUR_EVAL_DIVERSE_VOXEL_BEST",
        "artifacts/diverse-voxel-10k/overnight/best-dev/actor.pt",
        "voxel",
    ),
    "diverse-runway": (
        "PARKOUR_EVAL_DIVERSE_RUNWAY",
        "artifacts/diverse-plr-scale/stage-b/final/actor.pt",
        "clearance_3d_runway",
    ),
    "voxel": ("PARKOUR_EVAL3", "artifacts/v4-voxel/frozen/voxel.pt", "voxel"),
    "runway": ("PARKOUR_EVAL2", "artifacts/v3-campaign/frozen/candidate.pt", "clearance_3d_runway"),
    "clearance": ("PARKOUR_EVAL", "artifacts/night/frozen/policy.pt", "clearance"),
}

EVALUATION_LABELS = {
    "diverse-voxel": "Diverse Voxel 10k (Final)",
    "diverse-voxel-best": "Diverse Voxel 10k (Best Dev)",
    "diverse-runway": "Diverse Runway 5M",
    "voxel": "V4 Voxel (Frozen)",
    "runway": "V3 Runway (Frozen)",
    "clearance": "Clearance (Frozen)",
}

CHECKPOINT_WIDTH_LAYOUTS = {
    44: "clearance",
    89: "clearance_3d",
    103: "clearance_3d_route",
    197: "clearance_3d_runway",
    269: "clearance_3d_flanks",
}

_LAYOUT_CACHE = {}


def infer_checkpoint_layout(checkpoint):
    """Infer the observation layout of a saved JointPolicy checkpoint."""
    resolved = Path(checkpoint).resolve()
    stat = resolved.stat()
    key = (resolved, stat.st_mtime_ns, stat.st_size)
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key]
    import torch
    from horizon_parkour.research.voxel_observation import VOXEL_LAYOUT, VOXEL_WIDTH

    saved = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "observation_width" not in saved or "state" not in saved:
        raise ChatError(f"Unsupported checkpoint format at {resolved}.")
    width = saved["observation_width"]
    if saved.get("voxel_encoder") or width == VOXEL_WIDTH:
        layout = VOXEL_LAYOUT
    elif width in CHECKPOINT_WIDTH_LAYOUTS:
        layout = CHECKPOINT_WIDTH_LAYOUTS[width]
    else:
        raise ChatError(f"Unknown checkpoint observation width {width} in {resolved}.")
    _LAYOUT_CACHE[key] = layout
    return layout


def evaluation_model(selection):
    if selection in EVALUATION_MODELS:
        env, default, layout = EVALUATION_MODELS[selection]
        path = os.environ.get(f"{env}_CHECKPOINT", default)
        layout = os.environ.get(f"{env}_LAYOUT", layout)
        checkpoint = (ROOT / path).resolve()
        if not checkpoint.is_file():
            raise ChatError(f"Frozen checkpoint not found at {checkpoint}.")
        return checkpoint, layout
    if "=" in selection:
        layout, _, path = selection.partition("=")
        if not path or Path(path).suffix.lower() != ".pt":
            raise ChatError(
                "Choose clearance, runway, voxel, diverse-runway, diverse-voxel, "
                "diverse-voxel-best, PATH.pt, or LAYOUT=PATH.pt."
            )
        checkpoint = (ROOT / path).resolve()
        if not checkpoint.is_file():
            raise ChatError(f"Frozen checkpoint not found at {checkpoint}.")
        return checkpoint, layout
    if Path(selection).suffix.lower() == ".pt":
        checkpoint = (ROOT / selection).resolve()
        if not checkpoint.is_file():
            raise ChatError(f"Frozen checkpoint not found at {checkpoint}.")
        return checkpoint, infer_checkpoint_layout(checkpoint)
    raise ChatError(
        "Choose clearance, runway, voxel, diverse-runway, diverse-voxel, "
        "diverse-voxel-best, PATH.pt, or LAYOUT=PATH.pt."
    )


def _display_label(relative):
    parts = [part for part in relative.with_suffix("").parts if part != "artifacts"]
    if parts and parts[-1] == "actor":
        parts = parts[:-1]
    return " / ".join(parts) if parts else relative.stem


def discover_evaluation_models(artifacts_root=None):
    """List curated and discovered policy checkpoints available for in-game evaluation."""
    root = Path(artifacts_root).resolve() if artifacts_root is not None else (ROOT / "artifacts").resolve()
    models = []
    seen = set()
    for name, (env, default, default_layout) in EVALUATION_MODELS.items():
        path = os.environ.get(f"{env}_CHECKPOINT", default)
        layout = os.environ.get(f"{env}_LAYOUT", default_layout)
        checkpoint = (ROOT / path).resolve()
        if not checkpoint.is_file() or checkpoint in seen:
            continue
        seen.add(checkpoint)
        try:
            rel = checkpoint.relative_to(ROOT).as_posix()
        except ValueError:
            rel = str(checkpoint)
        models.append({
            "id": name,
            "label": EVALUATION_LABELS.get(name, name),
            "path": rel,
            "layout": layout,
        })
    if not root.is_dir():
        return models
    skip_dirs = {"courses", "replays", "logs", "batches", "dataset", "sealed", "dev", "train", "previews"}
    candidates = []
    models_dir = root / "models"
    if models_dir.is_dir():
        candidates.extend(sorted(models_dir.glob("*.pt")))
    for current, dirs, files in os.walk(root):
        base = Path(current)
        dirs[:] = sorted(
            d for d in dirs
            if d not in skip_dirs
            and "smoke" not in d
            and not d.startswith(("train-pool", "evaluation", "batches", "data-", "stage-a-gate", "stage-a-held", "baseline-"))
            and not d.startswith(".")
        )
        if base.name in {"final", "best-dev", "frozen"}:
            candidates.extend(sorted(base / f for f in files if f.endswith(".pt")))
            dirs[:] = []
    for checkpoint in candidates:
        resolved = checkpoint.resolve()
        if resolved in seen or resolved.name in {"resume.pt", "dataset.pt"}:
            continue
        try:
            layout = infer_checkpoint_layout(resolved)
        except (ChatError, OSError, RuntimeError, TypeError, ValueError):
            continue
        seen.add(resolved)
        try:
            rel_path = resolved.relative_to(ROOT)
            rel = rel_path.as_posix()
            label = _display_label(rel_path)
        except ValueError:
            rel = str(resolved)
            label = resolved.stem
        models.append({
            "id": rel,
            "label": label,
            "path": rel,
            "layout": layout,
        })
    return models


class EvalCache:
    """In-process cache of evaluation modules, Horizon resources, and loaded checkpoints."""

    def __init__(self):
        self.policy_module = None
        self.resources_path = None
        self.resources = None
        self.models = {}

    def load_policy_module(self):
        if self.policy_module is None:
            research_scripts = str(ROOT / "research/scripts")
            if research_scripts not in sys.path:
                sys.path.insert(0, research_scripts)
            import multicourse_policy as mp

            self.policy_module = mp
        return self.policy_module

    def get_resources(self, resources_env):
        resolved = str(Path(resources_env).resolve())
        if self.resources is None or self.resources_path != resolved:
            from horizon_parkour import Resources

            self.resources = Resources(resources_env)
            self.resources_path = resolved
        return self.resources

    def get_model(self, checkpoint):
        mp = self.load_policy_module()
        stat = checkpoint.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self.models.get(checkpoint)
        if cached is not None and cached[0] == signature:
            return cached[1]
        model = mp.JointPolicy.load(checkpoint)
        self.models[checkpoint] = (signature, model)
        return model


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
            raise ChatError("No Horizon training run recorded. Start one in Parkour Studio.")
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
            label = "CLI run has no save association"
        return f"{label} | {experiment_id(run)} | {state['status']}"

    def course_path(self, name, expected_hash):
        if not COURSE_NAME.fullmatch(name) or not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
            raise ChatError("Invalid export name. Use lowercase letters, digits, hyphens or underscores.")
        export_root = os.environ.get("PARKOUR_EXPORT_DIR")
        if not export_root:
            raise ChatError("Course export directory is unavailable. Relaunch Parkour AI.")
        directory = Path(export_root)
        if self.world_id is not None:
            directory = directory / self.world_id
        course = directory / f"{name}.json"
        if self.world_id is not None and not course.is_file():
            raise ChatError(f"Export {name} in this save with /parkour export {name} first.")
        return course

    def start_studio(self, name, expected_hash, profile_id, seconds, reward_overrides=None):
        if self.world_id is None:
            raise ChatError("Studio training requires an active save.")
        profile = studio_config.profiles().get(studio_config.canonical_profile_id(profile_id))
        if profile is None:
            raise ChatError("Unknown Studio training combination. Choose a listed training mode.")
        if seconds not in (0, 30, 60, 180, 600):
            raise ChatError("Choose a Studio duration of 30, 60, 180, 600 seconds or 0 for unlimited.")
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
        with TemporaryDirectory(prefix="parkour-studio-") as scratch:
            output = Path(scratch) / "resolved-config.json"
            identity = studio_config.resolve(
                profile, output,
                seconds=None if seconds == 0 else seconds,
                steps=None if seconds == 0 else 1048576,
                fall_below_y=fall_below_y,
                reward_overrides=reward_overrides,
            )
            args = parser_for_commands().parse_args([
                "start-config", str(output), identity, "--root", str(self.root),
                "--course-file", str(course),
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
                raise ChatError("A worker is already active. Check /parkour train status."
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
            "custom_course": False,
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

    def eval_frozen(self, selection, name, expected_hash, mode, samples, *, cache=None):
        """Evaluate a frozen multi-course checkpoint on one exported course and publish a ghost."""
        if self.world_id is None:
            raise ChatError("Course evaluation requires an active save.")
        if mode not in {"greedy", "sample"}:
            raise ChatError("Choose greedy or sample evaluation mode.")
        if mode == "greedy":
            samples = 0
        elif not 1 <= samples <= 4096:
            raise ChatError("Choose between 1 and 4096 sampled attempts.")
        course = self.course_path(name, expected_hash)
        data = read_course_file(course)
        if sha256(data).hexdigest() != expected_hash:
            raise ChatError("The export changed. Verify the course and try again.")
        definition = archive_json(data)
        if definition.get("id") != name:
            raise ChatError("The export ID must match the selected course.")
        if not definition.get("route"):
            raise ChatError("Add intermediate targets with /parkour route add X Y Z and export again.")
        validate_custom_geometry(definition)
        checkpoint, layout = evaluation_model(selection)
        replays_dir = Path(os.environ.get("PARKOUR_REPLAY_DIR", str(ROOT / "artifacts/replays"))).resolve()
        replays_dir.mkdir(parents=True, exist_ok=True)
        resources_env = os.environ.get("HORIZON_RESOURCES")
        if not resources_env:
            raise ChatError("Install the prepared Minecraft 26.3 bundle, then relaunch.")
        eval_cache = cache if cache is not None else EvalCache()
        mp = eval_cache.load_policy_module()
        if layout not in mp.LAYOUTS:
            raise ChatError(f"Unknown policy layout {layout!r}. Choose from: {', '.join(mp.LAYOUTS)}")
        start = perf_counter()
        resources = eval_cache.get_resources(resources_env)
        model = eval_cache.get_model(checkpoint)
        # A course name can be reused after editing an export or in another save.
        label = f"eval-{mode}-{uuid4().hex[:12]}"
        slots = min(16, max(1, samples))
        with closing(mp.batch_for(data, slots, resources, layout, record=True)) as batch:
            greedy = None
            first_finish = None

            def observe(row, frames):
                nonlocal greedy, first_finish
                if row["mode"] == "greedy":
                    greedy = row
                if row["status"] == "success" and first_finish is None:
                    first_finish = (row, list(frames))

            rows, best, best_frames = mp.evaluate(model, batch, samples, 42, on_episode=observe)
            if greedy is None or best is None:
                raise RuntimeError("Evaluation produced no episodes.")
            if first_finish is not None:
                selected_role, (selected_row, selected_frames) = "first-finish", first_finish
            else:
                selected_role, selected_row, selected_frames = "best", best, list(best_frames)
            replay = mp.replay_name(label, name, selected_role)
            mp.publish_ghost(
                replays_dir,
                replay,
                data,
                definition,
                selected_row,
                selected_frames,
                str(checkpoint),
                batch,
                trained_ticks=0,
            )
            stages = batch.stage_count
        elapsed = perf_counter() - start
        sampled = [row for row in rows if row["mode"] == "sampled"]
        sampled_finishes = sum(row["status"] == "success" for row in sampled)
        greedy_ok = "1/1" if greedy["status"] == "success" else f"0/1 ({greedy['landings']}/{stages})"
        if mode == "greedy":
            summary = f"Evaluation on {name} [greedy]: {greedy_ok} in {elapsed:.1f}s -> {replay}"
        else:
            summary = (
                f"Evaluation on {name} [sample {samples}]: greedy {greedy_ok}, "
                f"sampled {sampled_finishes}/{samples} (deepest {best['landings']}/{stages}) "
                f"in {elapsed:.1f}s -> {replay}"
            )
        return {"replay": replay, "message": summary}


def handle_eval_request(raw_line, *, cache, root, control):
    """Parse and execute one JSON-line evaluation request for the warm eval server."""
    try:
        request = json.loads(raw_line)
        if not isinstance(request, dict):
            raise ChatError("Invalid evaluation request.")
        if request.get("action") == "list-models":
            response = {"ok": True, "models": discover_evaluation_models()}
            payload = json.dumps(response, allow_nan=False)
            return payload
        world = request.get("world")
        selection = request.get("selection")
        name = request.get("name")
        expected_hash = request.get("sha256")
        mode = request.get("mode")
        samples = request.get("samples")
        if (
            not isinstance(world, str)
            or not isinstance(selection, str)
            or not isinstance(name, str)
            or not isinstance(expected_hash, str)
            or not isinstance(mode, str)
            or isinstance(samples, bool)
            or not isinstance(samples, int)
        ):
            raise ChatError("Invalid evaluation request.")
        controller = Controller(root, control, world)
        result = controller.eval_frozen(selection, name, expected_hash, mode, samples, cache=cache)
        response = {"ok": True, "replay": result["replay"], "message": result["message"]}
    except (KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        print(f"Training: {error}", file=sys.stderr, flush=True)
        message = str(error) if isinstance(error, ChatError) else (
            "Evaluation failed. See the Horizon log for details."
        )
        response = {"ok": False, "error": message}
    payload = json.dumps(response, allow_nan=False)
    if len(payload.encode()) > MAX_JSON_BYTES:
        print("Training: Evaluation response exceeds 4 MiB.", file=sys.stderr, flush=True)
        payload = json.dumps({"ok": False, "error": "Evaluation response exceeds 4 MiB."}, allow_nan=False)
    return payload


def run_eval_server(input_stream, output_stream, *, cache=None):
    """Serve sequential JSON-line evaluation requests until stdin reaches EOF."""
    eval_cache = cache if cache is not None else EvalCache()
    root = Path(os.environ.get("PARKOUR_TRAIN_DIR", RUNS)).resolve()
    control = Path(
        os.environ.get("PARKOUR_TRAIN_CONTROL", LEGACY_CONTROL if LEGACY_CONTROL.is_dir() else CONTROL)
    ).resolve()
    for line in input_stream:
        if not line.strip():
            continue
        payload = handle_eval_request(line, cache=eval_cache, root=root, control=control)
        output_stream.write(payload + "\n")
        output_stream.flush()


def serve_eval():
    """Isolate protocol stdout from diagnostic output and serve warm evaluation requests."""
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError):
        protocol_out = sys.stdout
        with redirect_stdout(sys.stderr):
            run_eval_server(sys.stdin, protocol_out)
        return 0
    sys.stdout.flush()
    sys.stderr.flush()
    protocol_fd = os.dup(stdout_fd)
    try:
        os.dup2(stderr_fd, stdout_fd)
    except OSError:
        os.close(protocol_fd)
        raise
    with os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1) as protocol_out:
        with redirect_stdout(sys.stderr):
            run_eval_server(sys.stdin, protocol_out)
    return 0


def main(words):
    if words == ["eval-server"]:
        return serve_eval()
    if words == ["list-models"]:
        print(json.dumps({"models": discover_evaluation_models()}, allow_nan=False))
        return 0
    scoped = words[:1] == ["--world"]
    try:
        world = None
        if scoped:
            if len(words) < 3:
                raise ChatError("Missing save identity. Reopen the save and try again.")
            world, *words = words[1:]
        controller = Controller(
            Path(os.environ.get("PARKOUR_TRAIN_DIR", RUNS)).resolve(),
            Path(os.environ.get("PARKOUR_TRAIN_CONTROL", LEGACY_CONTROL if LEGACY_CONTROL.is_dir() else CONTROL)).resolve(),
            *([world] if scoped else []),
        )
        match words:
            case ["start-studio", name, sha256_digest, profile_id, seconds, *rewards] if (
                seconds in {"0", "30", "60", "180", "600"} and len(rewards) <= 1
            ):
                overrides = archive_json(rewards[0]) if rewards else None
                result = controller.start_studio(name, sha256_digest, profile_id, int(seconds), overrides)
            case ["evaluate-policy", selection, name, sha256_digest, mode, samples] if samples.isdigit():
                result = controller.eval_frozen(selection, name, sha256_digest, mode, int(samples))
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
            elif words[:1] == ["start-studio"]:
                if "prepared Minecraft 26.3 bundle" in str(error):
                    message = "Install the prepared Minecraft 26.3 bundle, then relaunch."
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
