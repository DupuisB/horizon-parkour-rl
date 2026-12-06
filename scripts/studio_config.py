"""Resolve Studio profiles and reward overrides in the root Python environment."""

from hashlib import sha256
import json
from math import isfinite
import subprocess
import sys

import rl_config

ROOT = rl_config.ROOT
PROFILES = ROOT / "native/parkour-ai/studio-profiles.json"


def profiles():
    entries = json.loads(PROFILES.read_text(encoding="utf-8"))
    return {entry["id"]: {"force_forward": False, **entry} for entry in entries}


def components(config):
    return {
        "action": config["action"]["version"], "observation": config["observation"]["version"],
        "force_forward": config["action"].get("force_forward", False),
        "reward": config["reward"]["version"], "task": config["task"]["version"],
        "policy": config["policy"]["version"],
        "termination": config["termination"]["version"],
        "episode_ticks": config["task"]["max_ticks"],
    }


def resolve(profile, output, *, seconds, steps, eval_every, eval_samples, fall_below_y,
            reward_overrides=None):
    budget_seconds = "null" if seconds is None else seconds
    budget_steps = "null" if steps is None else steps
    overrides = [
        f"training.seconds={budget_seconds}", f"training.steps={budget_steps}",
        "training.record_attempts=true",
        f"training.evaluation.every_ticks={eval_every}", f"training.evaluation.sampled_episodes={eval_samples}",
    ]
    if fall_below_y is not None:
        overrides.append(f"task.fall_below_y={fall_below_y}")
    if reward_overrides is not None:
        if not isinstance(reward_overrides, dict):
            raise ValueError("reward overrides must be a JSON object")
        for key, value in reward_overrides.items():
            if (not isinstance(key, str) or not key.isascii() or not key.isidentifier()
                    or type(value) not in (int, float) or not isfinite(value) or value < 0):
                raise ValueError("reward overrides must name finite nonnegative coefficients")
            overrides.append(f"+reward.coefficients.{key}={value}")
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/resolve-config.py", profile["id"], "--output", output, *overrides],
        capture_output=True, check=False, text=True, encoding="utf-8",
    )
    if result.returncode:
        raise ValueError(f"Studio config resolution failed: {result.stderr.strip()}")
    data = output.read_bytes()
    identity = sha256(data).hexdigest()
    config = rl_config.load(data, identity)
    if result.stdout.strip() != identity:
        raise ValueError("Studio resolver returned an unexpected config identity")
    if any(profile[key] != value for key, value in components(config).items()):
        raise ValueError("Resolved config does not match the selected Studio versions")
    return identity


def archive_lines(run, config):
    payload = rl_config.read_run(run, config)
    if payload is None:
        return None
    selected = components(payload)
    label = next(
        (entry["label"] for entry in profiles().values()
         if all(entry[key] == value for key, value in selected.items())),
        "Versioned PPO",
    )
    cap_label = "Stage hop cap" if selected["task"] == "staged_parkour_v1" else "Episode cap"
    budget_seconds = payload["training"]["seconds"]
    budget = "Unlimited" if budget_seconds is None else f"{budget_seconds} seconds"
    reward_lines = "".join(
        f"{key.replace('_', ' ').capitalize()} {value:g}\n"
        for key, value in payload["reward"]["coefficients"].items()
    )
    return (
        f"{label} | Action v{selected['action']} | Observation v{selected['observation']}\n"
        f"Reward {selected['reward']}\nTask {selected['task']}\nPPO {selected['policy']}\n"
        f"Termination {selected['termination']}\n"
        f"Budget {budget} | {cap_label} {selected['episode_ticks']} ticks\n"
        f"Fall below Y {payload['task']['fall_below_y']:g}\n"
        f"{reward_lines}"
        f"Source SHA-256 {config['course_sha256']}\n"
        f"Config SHA-256 {config[rl_config.IDENTITY]}"
    )
