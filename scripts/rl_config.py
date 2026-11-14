"""Runtime bridge to the native resolved-config validator. Uses the standard library."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from resume_archive import archive_bytes, archive_json

ROOT = Path(__file__).resolve().parents[1]
RESOLVED = "resolved-config.json"
IDENTITY = "resolved_config_sha256"
LAUNCH_IDENTITY = "PARKOUR_RESOLVED_CONFIG_SHA256"
LAUNCH_SETTINGS = "PARKOUR_RUN_SETTINGS_SHA256"
MAX_BYTES = 64 * 1024
NAMED_TASK = "named_route_v1"
FULL_MAP_POLICY = "sb3_ppo_full_map_v2"


def validator():
    override = os.environ.get("PARKOUR_CONFIG_BIN")
    if override:
        return Path(override).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    for profile in ("debug", "release"):
        path = ROOT / "rl-config" / "target" / profile / f"parkour-config{suffix}"
        if path.is_file():
            return path
    raise ValueError("build the config validator with cargo build --locked --manifest-path rl-config/Cargo.toml")


def validate(command, data, *args):
    binary = validator()
    response = subprocess.run([binary, command, *args], input=data, capture_output=True, check=False)
    if response.returncode:
        raise ValueError(response.stderr.decode("utf-8", errors="replace").strip()
                         or f"{binary.name} exited {response.returncode}")
    return response.stdout


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def settings_identity(config):
    return sha256(encode(config)).hexdigest()


def resolve(value):
    return validate("resolve", encode(value))


def load(data, identity):
    if type(identity) is not str or len(identity) != 64 or sha256(data).hexdigest() != identity:
        raise ValueError("resolved config SHA-256 mismatch")
    validate("check", data, identity)
    return json.loads(data)


def projection(payload):
    """Translate validated settings to the existing worker's runtime keys."""
    policy = payload["policy"].copy()
    policy_version = policy.pop("version")
    policy["policy_kwargs"] = {"net_arch": policy.pop("net_arch")}
    task = payload["task"]
    return {
        **({"termination_version": payload["termination"]["version"]} if "termination" in payload else {}),
        **({"policy_version": policy_version, "task_version": task["version"]}
           if policy_version == FULL_MAP_POLICY else {}),
        **payload["training"],
        "action_version": payload["action"]["version"],
        "observation_version": payload["observation"]["version"],
        "reward_version": payload["reward"]["version"],
        "reward": payload["reward"]["coefficients"],
        "episode": {"max_ticks": task["max_ticks"], "fall_below_y": task["fall_below_y"]},
        "ppo": policy,
    }


def read_run(run, config, *, launched=None):
    identity = config.get(IDENTITY)
    if IDENTITY not in config:
        try:
            (run / RESOLVED).lstat()
        except FileNotFoundError:
            if launched is None:
                return None
        raise ValueError("run is missing its resolved config identity")
    if launched is not None and identity != launched:
        raise ValueError("run resolved config identity differs from launch")
    payload = load(archive_bytes(run, RESOLVED, MAX_BYTES), identity)
    projected = projection(payload)
    version_keys = {"policy_version", "task_version", "termination_version"}
    if (not projected.keys() <= config.keys()
            or version_keys & (config.keys() - projected.keys())
            or encode(projected) != encode({key: config[key] for key in projected})):
        raise ValueError("worker settings differ from resolved config")
    return payload


def parent_payload(parent, before, selected_identity):
    identity = before.get(IDENTITY)
    if identity != selected_identity:
        raise ValueError("resume provenance resolved config identity mismatch")
    if identity is None and IDENTITY not in before:
        return None
    config = archive_json(archive_bytes(parent, "config.json"))
    if config.get(IDENTITY) != identity:
        raise ValueError("parent run resolved config identity differs from provenance")
    if settings_identity(config) != before.get("run_settings_sha256"):
        raise ValueError("parent worker settings differ from provenance")
    return read_run(parent, config)


def resume_contract(payload):
    """Seed and fresh segment budgets may change on the existing resume path."""
    return {
        **payload,
        "training": {key: value for key, value in payload["training"].items()
                     if key not in ("seed", "seconds", "steps")},
    }
