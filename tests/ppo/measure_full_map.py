"""Windows-only, bounded observation and PPO throughput probe. Run from the repo root."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from horizon_parkour.full_map import AUTONOMOUS_TASK, GUIDED_TASK, POLICY_VERSION, FullMapBatch
from horizon_parkour.experimental_rewards import (
    GAMMA, GOAL_POTENTIAL, GUIDED_POTENTIAL, ORDERED_LANDING, SCORED_DEADLINE, SPARSE,
)
from horizon_parkour.ppo import ParkourVecEnv, configure_runtime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests/python"))
from resume_ppo import make_model
from test_full_map import FLAT, limit_course


def memory():
    result = subprocess.check_output([
        "powershell.exe", "-NoProfile", "-Command",
        f"Get-Process -Id {os.getpid()} | "
        "Select-Object WorkingSet64,PeakWorkingSet64 | ConvertTo-Json -Compress",
    ], text=True)
    return {k: round(v / 2**20, 2) for k, v in json.loads(result).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("fixture", "limit"))
    parser.add_argument("--profile", choices=("G0", "G1", "G2", "A0", "A1"))
    args = parser.parse_args()
    configure_runtime()
    baseline = memory()
    definition = FLAT if args.size == "fixture" else json.dumps(limit_course())
    kwargs = {"task": AUTONOMOUS_TASK}
    if args.profile:
        task, reward = {
            "G0": (GUIDED_TASK, SPARSE), "G1": (GUIDED_TASK, GUIDED_POTENTIAL),
            "G2": (GUIDED_TASK, ORDERED_LANDING), "A0": (AUTONOMOUS_TASK, SPARSE),
            "A1": (AUTONOMOUS_TASK, GOAL_POTENTIAL),
        }[args.profile]
        course = json.loads(definition)
        if task == GUIDED_TASK:
            course["route"] = {"version": 1, "targets": [course["blocks"][1]["position"]]}
        definition = json.dumps(course)
        kwargs = {"task": task, "reward_version": reward, "termination_version": SCORED_DEADLINE}
    slots, steps, repetitions = 2, 4, 128
    batch = FullMapBatch(definition, slots, max_ticks=steps, **kwargs)
    env = ParkourVecEnv(batch)
    try:
        obs = env.reset()
        actions = np.tile(batch.neutral_action, (slots, 1))
        start = perf_counter()
        for _ in range(repetitions):
            env.step(actions)
        env_seconds = perf_counter() - start
        model = make_model({
            "seed": 42, "policy_version": POLICY_VERSION,
            "ppo": {"n_steps": steps, "batch_size": slots * steps, "n_epochs": 1,
                    **({"gamma": GAMMA} if args.profile else {}),
                    "policy_kwargs": {"net_arch": [128, 128]}},
        }, env)
        tensors = model.policy.obs_to_tensor(obs)[0]
        with torch.no_grad():
            model.policy(tensors, deterministic=True)
            start = perf_counter()
            for _ in range(repetitions):
                model.policy(tensors, deterministic=True)
            policy_seconds = perf_counter() - start
        metrics = model.learn_window(slots * steps, env)
        print(json.dumps({
            **({"profile": args.profile, "contracts": kwargs, "gamma": GAMMA} if args.profile else {}),
            "valid_tokens": int(obs["valid_blocks"][0].sum()),
            "envs": slots, "timed_vector_steps": repetitions, "optimized_ticks": metrics["timesteps"],
            "env_ticks_s": round(slots * repetitions / env_seconds, 2),
            "policy_predictions_s": round(slots * repetitions / policy_seconds, 2),
            "ppo_ticks_s": round(metrics["training_ticks_per_second"], 2),
            "optimizer_seconds": round(model.optimization_seconds, 4),
            "observation_bytes_per_slot": sum(rows[0].nbytes for rows in obs.values()),
            "rollout_observation_bytes": sum(rows.nbytes for rows in model.rollout_buffer.observations.values()),
            "baseline_mib": baseline, "final_mib": memory(),
        }, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
