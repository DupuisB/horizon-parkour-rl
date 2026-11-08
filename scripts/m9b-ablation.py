"""Run one fresh, bounded PPO arm outside the managed training workflow."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from math import floor
import os
from pathlib import Path
import platform
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from stable_baselines3 import PPO
import torch

from horizon_parkour import Resources, _native
from horizon_parkour.custom_course import ControlRewards, GoalBatch, GoalRewards
from horizon_parkour.m9b import (
    ACTION_VERSION, OBSERVATION_VERSION, REWARD_VERSION, ExperimentalGoalBatch, ExperimentalRewards, Factors,
)
from horizon_parkour.ppo import ParkourVecEnv, configure_runtime


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "docs/evidence/m8c3/custom-course.json"
FACTORS = Factors()
REWARDS = ExperimentalRewards()
ARMS = {
    "m9b": (FACTORS, REWARDS),
    "level": (replace(FACTORS, jump_gate="level"), REWARDS),
    "edge": (replace(FACTORS, jump_gate="edge"), REWARDS),
    "reset-sprint-off": (replace(FACTORS, sprint_at_reset=False), REWARDS),
    "sprint-release": (replace(FACTORS, force_sprint_off=False), REWARDS),
    "double-tap": (replace(FACTORS, force_sprint_off=False, double_tap=True), REWARDS),
    "no-crouch": (replace(FACTORS, crouch_available=False), REWARDS),
    "sprint-cost": (FACTORS, replace(REWARDS, sprint_transition=-0.002)),
    "crouch-cost": (FACTORS, replace(REWARDS, crouch_transition=-0.002)),
    "no-history": (replace(FACTORS, observation_history=False), REWARDS),
    "grounded-shaping": (FACTORS, replace(REWARDS, progress=0.1)),
    "tick-cost": (FACTORS, replace(REWARDS, tick=-0.0001)),
    "bootstrap": (replace(FACTORS, finite_horizon=False), REWARDS),
}
REFERENCES = {
    "legacy": (4, 3, "m1_goal_distance_v3", GoalRewards(tick=-0.0001, away=-0.01)),
    "reward-only": (4, 3, "m1_goal_distance_v3", GoalRewards(tick=-0.0001)),
    "m9a": (5, 4, "m1_goal_distance_v4", ControlRewards()),
}
RESOURCE_FILES = ("horizon-resources.json", "attributes.json", "movement-properties.nbt",
                  "gameplay-facts.json", "cached-collision.nbt", "block-tags.json", "registries.json",
                  "landing-definitions.json", "damage-catalog.json")
SLOTS = 8
PPO_SETTINGS = dict(n_steps=256, batch_size=256, n_epochs=4, learning_rate=0.0003, gamma=0.995,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.015, policy_kwargs={"net_arch": [128, 128]})
WORLD_SEED = 92611
POLICY_SEED = 61337


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def evaluate(model, batch):
    episodes = []
    greedy_frames = None
    with torch.random.fork_rng(devices=[]):
        for mode in ("greedy", "sampled"):
            batch.record = mode == "greedy"
            torch.manual_seed(POLICY_SEED)
            count = 1 if mode == "greedy" else batch.num_envs
            world_seed = WORLD_SEED + (mode == "sampled")
            active = np.arange(batch.num_envs) < count
            obs, _ = batch.reset(seed=world_seed, mask=active)
            actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
            while active.any():
                actions[:count] = model.predict(obs[:count], deterministic=mode == "greedy")[0]
                obs, _, terminated, truncated, info = batch.step(actions, active=active)
                for slot, (episode, frames) in info["finished"].items():
                    if mode == "greedy":
                        greedy_frames = frames
                    if "native_complete" not in episode:
                        episode = episode.copy()
                        episode["historical_goal_progress"] = episode.pop("route_progress")
                        episode["native_complete"] = episode["status"] == "success"
                    episodes.append({
                        **episode, "mode": mode, "world_seed": world_seed + int(slot),
                        "policy_seed": None if mode == "greedy" else POLICY_SEED,
                    })
                active &= ~(terminated | truncated)
    return episodes, greedy_frames


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=(*ARMS, *REFERENCES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--course-file", type=Path, default=FROZEN)
    parser.add_argument("--resources", type=Path, default=os.getenv("HORIZON_RESOURCES"))
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    rollout = SLOTS * PPO_SETTINGS["n_steps"]
    if not 0 < args.ticks <= 65_536 or args.ticks % rollout:
        parser.error("--ticks must be a positive multiple of 2048 up to 65536")
    if not 1 <= args.samples <= 64 or not 0 <= args.seed < 2**32:
        parser.error("require 1 to 64 samples and a seed in [0, 2**32)")
    if args.resources is None:
        parser.error("pass --resources or set HORIZON_RESOURCES")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if args.ticks > rollout:
        if source_dirty:
            parser.error("comparison runs require a clean worktree")
        # Fail before creating output or starting a comparison if the same
        # interpreter, extension and resources cannot replay the witnesses.
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests/ppo"), "-p", "test_m9b.py"],
            env={**os.environ, "HORIZON_RESOURCES": str(args.resources.resolve())}, check=True, cwd=ROOT,
        )

    definition = args.course_file.read_bytes()
    course = json.loads(definition)
    lowest = min(floor(course["spawn"]["position"][1]), min(b["position"]["y"] for b in course["blocks"]))
    episode = dict(max_ticks=600, fall_below_y=float(lowest - 4))
    resources = Resources(str(args.resources))
    if args.profile in ARMS:
        factors, rewards = ARMS[args.profile]
        schemas = ACTION_VERSION, OBSERVATION_VERSION, REWARD_VERSION
        kind, kwargs = ExperimentalGoalBatch, {"factors": factors}
    else:
        action, observation, reward, rewards = REFERENCES[args.profile]
        schemas = action, observation, reward
        kind, kwargs = GoalBatch, {"action_version": action}
        factors = None

    def make_batch(slots):
        return kind(definition.decode("utf-8"), slots, resources=resources, rewards=rewards, **episode, **kwargs)

    configure_runtime()
    env = ParkourVecEnv(make_batch(SLOTS))
    evaluation = make_batch(args.samples)
    try:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", **PPO_SETTINGS)
        initial = sha256()
        for name, tensor in model.policy.state_dict().items():
            initial.update(name.encode())
            initial.update(tensor.detach().cpu().numpy().tobytes())
        action, observation, reward = schemas
        config = {
            "schema": 1, "profile": args.profile, "seed": args.seed, "ticks": args.ticks,
            "course_sha256": sha256(definition).hexdigest(), "episode": episode, "envs": SLOTS,
            "action_version": action, "observation_version": observation, "reward_version": reward,
            "factors": asdict(factors) if factors is not None else None, "reward": asdict(rewards),
            "ppo": PPO_SETTINGS, "policy_initialization_sha256": initial.hexdigest(),
            "native_sha256": digest(_native.__file__), "python": platform.python_version(),
            "resource_sha256": {name: digest(args.resources / name) for name in RESOURCE_FILES},
            "packages": {name: version(name) for name in ("gymnasium", "numpy", "stable-baselines3", "torch")},
            "revision": revision, "source_dirty": source_dirty,
            "evaluation": {"sampled_episodes": args.samples, "world_seed": WORLD_SEED, "policy_seed": POLICY_SEED},
        }
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "course.json").write_bytes(definition)
        write_json(args.output / "config.json", config)
        model.learn(total_timesteps=args.ticks)
        if model.num_timesteps != args.ticks:
            raise RuntimeError("PPO did not apply the exact requested tick budget")
        optimizer_steps = max(int(state["step"].item()) for state in model.policy.optimizer.state.values())
        expected = args.ticks * PPO_SETTINGS["n_epochs"] // PPO_SETTINGS["batch_size"]
        if optimizer_steps != expected:
            raise RuntimeError("PPO did not optimize the exact requested tick budget")
        model.save(args.output / "final.zip")
        rows, greedy_frames = evaluate(model, evaluation)
        write_json(args.output / "episodes.json", rows)
        write_json(args.output / "greedy-replay.json", {
            "course": evaluation.course_id, "action_version": action, "frames": greedy_frames,
        })
        outcomes = Counter(row["status"] for row in rows if row["mode"] == "sampled")
        summary = {
            "applied_and_optimized_ticks": model.num_timesteps, "optimizer_steps": optimizer_steps,
            "sampled_outcomes": dict(outcomes), "sampled_completion_rate": outcomes["success"] / args.samples,
            "greedy_status": rows[0]["status"], "checkpoint_sha256": digest(args.output / "final.zip"),
        }
        write_json(args.output / "result.json", summary)
        print(json.dumps(summary))
    finally:
        evaluation.close()
        env.close()


if __name__ == "__main__":
    main()
