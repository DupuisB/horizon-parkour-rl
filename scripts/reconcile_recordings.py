"""Reconcile an inactive managed run, read-only by default."""

from hashlib import file_digest, sha256
import json
import re
import stat

from best_recording import geometry_hash, training_manifest, validate_recording
from overnight_report import read_json, read_rows
import process_lock
from replay_retention import POLICY
from safe_files import open_shared_read

TRAINING = re.compile(r"train-(\d{8,})")
CHECKPOINT = re.compile(r"ticks-(\d{12,})\.zip")
HEADS = ("latest-best.json", "latest-attempt.json")


def safe_file(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & 0x400):
        raise ValueError(f"unsafe artifact {path}")


def verified_bytes(path, expected, limit):
    safe_file(path)
    with open_shared_read(path, binary=True) as file:
        data = file.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError(f"artifact exceeds limit or has a SHA-256 mismatch: {path}")
    return data


def read_manifest(path):
    safe_file(path)
    with open_shared_read(path, binary=True) as file:
        data = file.read(POLICY["manifest_bytes"] + 1)
    if len(data) > POLICY["manifest_bytes"]:
        raise ValueError(f"oversized attempt manifest {path}")
    return json.loads(data)


def verify_training(run, course, config, manifest):
    identity = manifest["id"]
    episode = manifest["episode"]
    if (type(episode) is not int or episode < 1 or identity != f"train-{episode:08}"
            or manifest["trace"] != f"replays/{identity}.json"):
        raise ValueError("invalid training artifact identity")
    row = {**manifest, "status": manifest["outcome"], "route_progress": manifest["progress"]}
    expected = training_manifest(course, config["course_sha256"], config["geometry_sha256"],
                                 episode, row, manifest["trace_sha256"])
    if any(manifest[key] != value for key, value in expected.items()):
        raise ValueError("training manifest disagrees with the course or outcome")
    if (manifest["retired_through"] != max(0, episode - POLICY["recent_attempts"])
            or type(manifest["available_attempts"]) is not int
            or not 0 < manifest["available_attempts"] < 1 << min(episode, POLICY["recent_attempts"])
            or not manifest["available_attempts"] & 1):
        raise ValueError("invalid managed attempt window")
    data = verified_bytes(run / manifest["trace"], manifest["trace_sha256"], POLICY["trace_bytes"])
    validate_recording(course, row, json.loads(data))


def inspect_run(run, emit, *, restore_missing_heads=False):
    """Inspect under the worker lock, with opt-in restoration from a verified backup."""
    config = read_json(run / "config.json")
    if config.get("replay_retention") != POLICY:
        raise ValueError("reconciliation requires a managed retention run")
    with (run / "worker.lock").open("r+b") as lock:
        try:
            process_lock.flock(lock, process_lock.LOCK_EX | process_lock.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("wait for the worker to exit before reconciling") from error
        _inspect(run, config, emit, restore_missing_heads)


def _inspect(run, config, emit, restore_missing_heads):
    course = json.loads(verified_bytes(run / "course.json", config["course_sha256"], 4 * 1024**2))
    if geometry_hash(course) != config["geometry_sha256"]:
        raise ValueError("frozen course geometry SHA-256 mismatch")
    # A managed run can be interrupted before it creates one of these directories.
    for name in ("attempts", "replays", "replay-pending", "checkpoints"):
        directory = run / name
        if directory.exists():
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError(f"unsafe artifact directory {directory}")
    state = read_json(run / "state.json")
    staging = run / "replay-pending"
    if restore_missing_heads:
        if state["status"] not in {"starting", "running", "finalizing", "failed"}:
            raise ValueError("head restoration requires an interrupted or failed managed run")
        for name in HEADS:
            destination = run / name
            try:
                destination.lstat()
            except FileNotFoundError:
                _restore_head(run, course, config, staging, destination, emit)
    referenced = set()
    head_manifests = {}
    latest = None
    for name in HEADS:
        if not (run / name).exists():
            continue
        try:
            manifest = read_manifest(run / name)
            verify_training(run, course, config, manifest)
            if read_manifest(run / "attempts" / f"{manifest['id']}.json") != manifest:
                raise ValueError("head differs from immutable attempt manifest")
            referenced.add(manifest["id"])
            head_manifests[name] = manifest
            if name == "latest-attempt.json":
                latest = manifest
            emit(name, "complete_head", manifest["id"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            emit(name, "corrupt", str(error))

    if latest:
        for offset in range(1, POLICY["recent_attempts"]):
            if latest["available_attempts"] & (1 << offset):
                identity = f"train-{latest['episode'] - offset:08}"
                referenced.add(identity)
                if not (run / "attempts" / f"{identity}.json").is_file():
                    emit(f"attempts/{identity}.json", "corrupt", "missing advertised attempt manifest")

    journaled = set()
    for row in read_rows(run / "replays.jsonl"):
        identity, path = row["id"], row["trace"]
        try:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", identity) or path != f"replays/{identity}.json":
                raise ValueError("invalid replay journal path")
            verified_bytes(run / path, row["trace_sha256"], POLICY["trace_bytes"])
            journaled.add(identity)
            if len(journaled) > POLICY["max_traces"]:
                raise RuntimeError("replay journal exceeds managed policy")
        except (OSError, ValueError, KeyError, TypeError) as error:
            emit(path, "corrupt", str(error))
    referenced.update(journaled)

    manifested = set()
    for path in (run / "attempts").glob("*.json"):
        name = path.relative_to(run).as_posix()
        try:
            manifest = read_manifest(path)
            if manifest["id"] != path.stem:
                raise ValueError("attempt identity does not match its filename")
            manifested.add(path.stem)
            if len(manifested) > POLICY["max_traces"]:
                raise RuntimeError("attempt manifests exceed managed policy")
            retired = latest and manifest["episode"] <= latest["retired_through"] and path.stem not in referenced
            if not retired:
                verify_training(run, course, config, manifest)
            status = "retired" if retired else "complete" if path.stem in referenced else "orphan_manifest"
            emit(name, status, manifest["trace"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            emit(name, "corrupt", str(error))

    for path in (run / "replays").glob("*.json"):
        if path.stem in manifested:
            continue
        match = TRAINING.fullmatch(path.stem)
        if path.stem in journaled:
            status = "complete"
        elif path.stem in referenced:
            status = "corrupt"
        elif latest and match and int(match[1]) <= latest["retired_through"]:
            status = "retired"
        else:
            status = "orphan_trace"
        emit(path.relative_to(run).as_posix(), status, "")
    for path in staging.iterdir() if staging.exists() else ():
        status, detail = "temporary", ""
        if path.name.endswith(".previous"):
            try:
                manifest = read_manifest(path)
                verify_training(run, course, config, manifest)
                head = next(name for name in HEADS if path.name.startswith(name + "."))
                status = "previous_head_backup"
                detail = f"{head} ({'present' if head in head_manifests else 'unavailable'})"
            except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
                status, detail = "corrupt", str(error)
        emit(path.relative_to(run).as_posix(), status, detail)

    state_checkpoint = (state.get("latest_checkpoint") or {}).get("trained_ticks", -1)
    last = -1
    for row in read_rows(run / "checkpoints.jsonl"):
        ticks, name = row["trained_ticks"], row["checkpoint"]
        if type(ticks) is not int or ticks <= last or name != f"checkpoints/ticks-{ticks:012}.zip":
            raise ValueError("unexpected checkpoint journal order or path")
        last = ticks
        try:
            path = run / name
            safe_file(path)
            with open_shared_read(path, binary=True) as file:
                if file_digest(file, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("checkpoint SHA-256 mismatch")
            emit(name, "checkpoint_journaled" if ticks <= state_checkpoint else "checkpoint_ahead_of_state", "")
        except (OSError, ValueError, KeyError) as error:
            emit(name, "corrupt", str(error))
    if state_checkpoint > last:
        emit("state.json", "corrupt", "latest checkpoint is absent from the journal")
    for path in (run / "checkpoints").glob("*.zip"):
        match = CHECKPOINT.fullmatch(path.name)
        if path.name.endswith(".tmp.zip"):
            emit(path.relative_to(run).as_posix(), "temporary", "")
        elif not match or int(match[1]) > last:
            emit(path.relative_to(run).as_posix(), "orphan_checkpoint", "")


def _restore_head(run, course, config, staging, destination, emit):
    backups = iter(staging.glob(destination.name + ".*.previous"))
    backup = next(backups, None)
    if backup is None:
        return
    if next(backups, None) is not None:
        raise ValueError(f"multiple previous head backups for {destination.name}")
    manifest = read_manifest(backup)
    verify_training(run, course, config, manifest)
    if read_manifest(run / "attempts" / f"{manifest['id']}.json") != manifest:
        raise ValueError("previous head differs from immutable attempt manifest")
    # The lock excludes the worker. Preserve the exact former head bytes and
    # leave all traces, manifests, journals and state untouched.
    backup.rename(destination)
    emit(destination.name, "restored_previous_head", manifest["id"])
