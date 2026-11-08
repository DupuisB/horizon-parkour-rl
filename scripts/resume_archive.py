from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from safe_files import open_local_file


ROW_KEYS = {"checkpoint", "sha256", "trained_ticks", "model_ticks", "env_ticks", "seconds"}
MAX_JOURNAL_BYTES = 16 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024
MAX_SIDECAR_BYTES = 4 * 1024 * 1024


def checkpoint_name(ticks):
    if type(ticks) is not int or not 0 <= ticks < 10**12:
        raise ValueError("invalid checkpoint tick")
    return f"checkpoints/ticks-{ticks:012}.zip"


def archive_bytes(run, name, limit=MAX_SIDECAR_BYTES):
    if not run.is_absolute():
        raise ValueError("resume requires an absolute local archive path")
    with open_local_file(run / name) as file:
        if file.seek(0, 2) > limit:
            raise ValueError(f"resume file exceeds size limit: {name}")
        file.seek(0)
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"resume file exceeds size limit: {name}")
    return data


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def archive_json(data):
    result = json.loads(data, object_pairs_hook=unique_keys)
    if not isinstance(result, dict):
        raise ValueError("resume requires a JSON object")
    return result


def checkpoint_row(run, ticks=None):
    if ticks is not None:
        checkpoint_name(ticks)
    raw = archive_bytes(run, "checkpoints.jsonl", MAX_JOURNAL_BYTES)
    rows = {}
    # The writer publishes LF-terminated records. An interrupted tail is unpublished.
    for line in raw.split(b"\n")[:-1]:
        row = archive_json(line)
        if row.keys() != ROW_KEYS:
            raise ValueError("unexpected checkpoint journal fields")
        step, model, env, seconds = (row[key] for key in
                                     ("trained_ticks", "model_ticks", "env_ticks", "seconds"))
        if row["checkpoint"] != checkpoint_name(step):
            raise ValueError("invalid checkpoint journal path")
        if (not isinstance(row["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or type(model) is not int or model < step or type(env) is not int or env < step
                or type(seconds) not in (int, float) or not 0 <= seconds < float("inf")):
            raise ValueError("invalid checkpoint journal metadata")
        if rows:
            previous = next(reversed(rows.values()))
            if (step <= previous["trained_ticks"] or model - step != previous["model_ticks"] - previous["trained_ticks"]
                    or env < previous["env_ticks"] or seconds < previous["seconds"]):
                raise ValueError("inconsistent checkpoint journal accounting")
        elif step != 0:
            raise ValueError("checkpoint journal is missing its initial row")
        rows[step] = row
    if not rows:
        raise ValueError("the source run has no saved checkpoint")
    if ticks is None:
        ticks = next(reversed(rows))
    if ticks not in rows:
        raise ValueError(f"no saved checkpoint at {ticks} trained ticks")
    return rows[ticks]


def resume_source(run, ticks, *, trusted, allow_legacy):
    if trusted is not True:
        raise ValueError("resume requires --trust-local-archive for a trusted local run")
    run = run.absolute()
    row = checkpoint_row(run, ticks)
    provenance = archive_bytes(run, "provenance.json")
    return {
        "run": str(run), "trusted_local_archive": True, "allow_legacy": allow_legacy,
        "row": row, "provenance_sha256": sha256(provenance).hexdigest(),
    }


def resume_record(source):
    if not isinstance(source, dict) or source.get("trusted_local_archive") is not True:
        raise ValueError("resume requires a trusted local archive selected by the controller")
    run = Path(source["run"])
    row = checkpoint_row(run, source["row"]["trained_ticks"])
    if row != source["row"]:
        raise ValueError("checkpoint journal changed after selection")
    provenance = archive_bytes(run, "provenance.json")
    if sha256(provenance).hexdigest() != source["provenance_sha256"]:
        raise ValueError("resume provenance changed after selection")
    return run, row, archive_json(provenance)


def verified_checkpoint(run, row):
    path = checkpoint_name(row["trained_ticks"])
    data = archive_bytes(run, path, MAX_CHECKPOINT_BYTES)
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"checkpoint checksum mismatch: {run / path}")
    # SB3 only sees this private byte snapshot. It never reopens the archive path.
    return BytesIO(data)
