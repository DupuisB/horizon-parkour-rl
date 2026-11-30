"""Resolve fixed Studio profiles in the root Python environment."""

from hashlib import sha256
import json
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


def resolve(profile, output, *, seconds, steps, eval_every, eval_samples, fall_below_y):
    budget_seconds = "null" if seconds is None else seconds
    budget_steps = "null" if steps is None else steps
    overrides = [
        f"training.seconds={budget_seconds}", f"training.steps={budget_steps}",
        "training.record_attempts=true",
        f"training.evaluation.every_ticks={eval_every}", f"training.evaluation.sampled_episodes={eval_samples}",
    ]
    if fall_below_y is not None:
        overrides.append(f"task.fall_below_y={fall_below_y}")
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
    return (
        f"{label} | Action v{selected['action']} | Observation v{selected['observation']}\n"
        f"Reward {selected['reward']}\nTask {selected['task']}\nPPO {selected['policy']}\n"
        f"Termination {selected['termination']}\n"
        f"Budget {budget} | {cap_label} {selected['episode_ticks']} ticks\n"
        f"Fall below Y {payload['task']['fall_below_y']:g}\n"
        f"Source SHA-256 {config['course_sha256']}\n"
        f"Config SHA-256 {config[rl_config.IDENTITY]}"
    )
