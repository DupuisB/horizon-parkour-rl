"""Run the fixed-course multi-seed benchmark on the released Horizon contract."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
from math import floor, lcm
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
from stable_baselines3 import A2C
import torch

from horizon_parkour import ACTION_SIZES, Resources
from horizon_parkour.experimental_rewards import GAMMA, SCORED_DEADLINE, SPARSE, reward_coefficients
from horizon_parkour.full_map import FullMapBatch, POLICY_VERSION
from horizon_parkour.ppo import ParkourVecEnv, configure_runtime, observation_rows

from paper_multiseed_methods import (
    A2C_RECIPES, A2C_STEPS, ACTION_PRIOR, BATCH_SIZE, ENTROPY, LEARNING_RATE, PPO_KWARGS, ROLLOUT_TICKS, SLOTS,
    Reinforce, evaluation_actions, evaluation_rng, make_sb3,
)
from rl_config import ROOT, compose_config, projection, resolve


@dataclass(frozen=True)
class Course:
    rung: str
    name: str
    sparse: str
    shaped: str

    @property
    def path(self):
        return ROOT / "fixtures/courses" / f"{self.name}.json"


COURSES = (
    Course("easy", "two-platform-gap", "A0", "A1"),
    Course("medium", "diagonal-jump", "A0", "A1"),
    Course("hard", "six-jump-guided", "G0", "G2"),
)
METHODS = ("random", "scripted", "reinforce", "a2c", "ppo", "ppo-sparse")
BASELINES = METHODS[:2]
PILOT_METHODS = (*(f"a2c-{recipe}" for recipe in A2C_RECIPES), "reinforce", "ppo", "ppo-sparse")
PILOT_COURSES = COURSES[:2]
SEEDS = tuple(range(101, 111))
PILOT_SEED = 100
SAMPLED = 32
WORLD_SEED = 92611
POLICY_SEED = 61337
HORIZON_PIN = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
DEFAULT_ROOT = ROOT / "artifacts/paper-multiseed-v2"
CHECKPOINT_UNIT = lcm(ROLLOUT_TICKS, SLOTS * A2C_STEPS)


def write_json(path, payload):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def git_at(path, *words):
    return subprocess.check_output(["git", "-C", str(path), *words], text=True).strip()


def profiles(course):
    definition = json.loads(course.path.read_text(encoding="utf-8"))
    bottom = min(floor(definition["spawn"]["position"][1]),
                 min(block["position"]["y"] for block in definition["blocks"]))
    payloads = {profile: json.loads(resolve(compose_config(profile, [f"task.fall_below_y={bottom - 4}.0"])))
                for profile in (course.sparse, course.shaped)}
    sparse, shaped = (projection(payloads[name]) for name in (course.sparse, course.shaped))
    common = ("action_version", "observation_version", "task_version", "termination_version", "episode",
              "policy_version", "ppo")
    if any(sparse[key] != shaped[key] for key in common):
        raise ValueError(f"{course.name}: sparse and shaped profiles must differ only in reward")
    if (shaped["action_version"], shaped["observation_version"], shaped["termination_version"],
            shaped["policy_version"], shaped.get("force_forward", False)) != (
            7, 6, SCORED_DEADLINE, POLICY_VERSION, False):
        raise ValueError(f"{course.name}: expected full-map Action v7 / Observation v6 and scored deadline")
    return payloads


def make_batch(definition, slots, settings, resources):
    config = projection(settings)
    return FullMapBatch(
        definition, slots, resources=resources, task=config["task_version"],
        reward_version=config["reward_version"], termination_version=config["termination_version"],
        reward_overrides=config["reward"], **config["episode"],
    )


def evaluate(batch, method, model, seed, tick, samples=SAMPLED):
    """Fixed-width sampling, fixed world seeds, and isolated policy RNG at each checkpoint."""
    rows = []
    sparse = reward_coefficients(SPARSE)
    for mode, count, world in (("greedy", 1, WORLD_SEED), ("sampled", samples, WORLD_SEED + 1)):
        policy_seed = POLICY_SEED + seed
        greedy = mode == "greedy"
        policy = evaluation_actions(method, model, np.random.default_rng(policy_seed), greedy)
        with evaluation_rng(method):
            if method not in BASELINES:
                torch.manual_seed(policy_seed)
            active = np.arange(batch.num_envs) < count
            obs, _ = batch.reset(seed=world, mask=active)
            actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
            while active.any():
                actions[:count] = policy(observation_rows(obs, slice(count)))
                obs, _, term, trunc, info = batch.step(actions, active=active)
                for slot, (episode, _) in info["finished"].items():
                    status = episode["status"]
                    sparse_return = {"success": sparse["finish_reward"], "fell": -sparse["fall_penalty"],
                                     "truncated": -sparse["timeout_penalty"]}[status]
                    rows.append({**episode, "mode": mode, "slot": int(slot), "world_seed": world + int(slot),
                                 "policy_seed": None if greedy or method == "scripted" else policy_seed,
                                 "checkpoint_tick": tick, "shaped_return": episode["reward"],
                                 "sparse_return": sparse_return})
                active &= ~(term | trunc)
    return sorted(rows, key=lambda row: (row["mode"], row["slot"]))


def schedule(budget, interval):
    if budget <= 0 or interval <= 0 or budget % CHECKPOINT_UNIT or interval % CHECKPOINT_UNIT:
        raise ValueError(f"budget and interval must be positive multiples of {CHECKPOINT_UNIT} ticks")
    return [*range(0, budget, interval), budget]


def expected_runs(manifest):
    for course in manifest["courses"]:
        for method in manifest["methods"]:
            for seed in manifest["seeds"]:
                yield course, method, seed


def run_path(root, course, method, seed):
    return root / "runs" / course["name"] / method / str(seed)


_resources = None


def worker_init(resources):
    global _resources
    configure_runtime()
    _resources = Resources(str(resources))


def run_job(root, course, method, seed, ticks, a2c_recipe):
    start = perf_counter()
    recipe = a2c_recipe if method == "a2c" else method.removeprefix("a2c-") if method.startswith("a2c-") else None
    run_dir = run_path(root, course, method, seed)
    if run_dir.exists():
        return
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix=f".{seed}-", dir=run_dir.parent))
    course_path = ROOT / "fixtures/courses" / f"{course['name']}.json"
    if file_hash(course_path) != course["sha256"]:
        raise ValueError(f"course hash changed during the benchmark: {course_path}")
    definition = course_path.read_text(encoding="utf-8")
    eval_profile = course["shaped"]
    train_profile = course["sparse"] if method == "ppo-sparse" else eval_profile
    print(f"start {course['name']}/{method}/{seed}", flush=True)
    with ExitStack() as stack:
        eval_batch = stack.enter_context(closing(make_batch(definition, SAMPLED, course["profiles"][eval_profile],
                                                            _resources)))
        model = None
        train_env = None
        if method not in BASELINES:
            train_batch = stack.enter_context(closing(make_batch(definition, SLOTS, course["profiles"][train_profile],
                                                                 _resources)))
            if method == "reinforce":
                model = Reinforce(train_batch, seed)
            else:
                train_env = ParkourVecEnv(train_batch)
                model = make_sb3("a2c" if recipe else "ppo", train_env, seed, a2c_recipe=recipe)
        episode_log = stack.enter_context((attempt / "episodes.jsonl").open("w", encoding="utf-8"))
        window_log = stack.enter_context((attempt / "checkpoints.jsonl").open("w", encoding="utf-8"))
        previous = 0
        for tick in ticks:
            train_start = perf_counter()
            if model is not None:
                if tick:
                    if isinstance(model, Reinforce):
                        model.learn_to(tick, seed)
                    else:
                        assert train_env is not None
                        train_env.start_window()
                        model.learn(tick - previous, reset_num_timesteps=False)
                if model.num_timesteps != tick:
                    raise RuntimeError(f"expected {tick} native training ticks, got {model.num_timesteps}")
            training_seconds = perf_counter() - train_start
            checkpoint = None
            if model is not None:
                checkpoint = f"{tick:08d}.{'pt' if isinstance(model, Reinforce) else 'zip'}"
                model.save(attempt / checkpoint)
            eval_start = perf_counter()
            rows = evaluate(eval_batch, method, model, seed, tick)
            for row in rows:
                episode_log.write(json.dumps(row, allow_nan=False) + "\n")
            episode_log.flush()
            metrics = {}
            if isinstance(model, Reinforce):
                metrics = {"monte_carlo_episodes": model.episode_count, "discarded_ticks": model.discarded_ticks}
            elif train_env is not None and tick:
                metrics = train_env.metrics.report()
            if isinstance(model, A2C):
                metrics["optimizer_updates"] = model._n_updates
            sampled_count = sum(row["mode"] == "sampled" and row["status"] == "success" for row in rows)
            record = {"tick": tick, "training_ticks": tick if model is not None else 0,
                      "training_seconds": training_seconds, "eval_seconds": perf_counter() - eval_start,
                      "sampled_finishes": sampled_count, "checkpoint": checkpoint,
                      "checkpoint_sha256": file_hash(attempt / checkpoint) if checkpoint else None,
                      "training_metrics": metrics}
            window_log.write(json.dumps(record, allow_nan=False) + "\n")
            window_log.flush()
            print(f"{course['name']}/{method}/{seed} {tick:>7} ticks: {sampled_count}/{SAMPLED} sampled finishes, "
                  f"train {training_seconds:.1f}s", flush=True)
            previous = tick
    write_json(attempt / "run.json", {
        "course": course["name"], "method": method, "seed": seed, "ticks": ticks,
        "training_profile": train_profile, "evaluation_profile": eval_profile, "seconds": perf_counter() - start,
        "episode_sha256": file_hash(attempt / "episodes.jsonl"),
        "checkpoints_sha256": file_hash(attempt / "checkpoints.jsonl"),
    })
    attempt.rename(run_dir)


def build_manifest(args, resources):
    horizon = Path(os.environ.get("HORIZON_DIR") or ROOT / "minecraft/horizon")
    pin = git_at(horizon, "rev-parse", "HEAD")
    if pin != HORIZON_PIN or git_at(horizon, "status", "--porcelain"):
        raise ValueError("benchmark requires a clean Horizon checkout at the released pin")
    code_paths = [Path(__file__), Path(__file__).with_name("paper_multiseed_methods.py")]
    pilot = args.cohort == "pilot"
    return {
        "schema": 2, "git_commit": git_at(ROOT, "rev-parse", "HEAD"), "horizon": pin,
        "source_sha256": {path.name: file_hash(path) for path in code_paths},
        "resources_manifest_sha256": file_hash(resources / "horizon-resources.json"),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "gymnasium", "stable-baselines3", "torch", "matplotlib")},
        "cohort": args.cohort, "seeds": [PILOT_SEED] if pilot else list(SEEDS),
        "methods": list(PILOT_METHODS if pilot else METHODS),
        "courses": [{**asdict(course), "sha256": file_hash(course.path), "profiles": profiles(course)}
                    for course in (PILOT_COURSES if pilot else COURSES)],
        "checkpoints": schedule(args.ticks, args.eval_every), "sampled_episodes": SAMPLED,
        "world_seed": WORLD_SEED, "policy_seed_offset": POLICY_SEED, "action_sizes": list(ACTION_SIZES),
        "hyperparameters": {"slots": SLOTS, "gamma": GAMMA,
                            "policy_layers": [128, 128], "action_prior": [list(head) for head in ACTION_PRIOR],
                            "value_coef": 0.5, "max_grad_norm": 0.5, "ppo": PPO_KWARGS,
                            "a2c_recipe": args.a2c_recipe,
                            "a2c": A2C_RECIPES if pilot else A2C_RECIPES[args.a2c_recipe],
                            "reinforce": {"min_update_ticks": ROLLOUT_TICKS, "grad_batch_size": BATCH_SIZE,
                                          "learning_rate": LEARNING_RATE, "ent_coef": ENTROPY,
                                          "return_moment_decay": 0.9, "return_std_floor": 0.1}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "sweep"))
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--eval-every", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--a2c-recipe", choices=A2C_RECIPES, help="required for sweep; pilot tests all recipes")
    args = parser.parse_args()
    if (args.cohort == "sweep") != (args.a2c_recipe is not None):
        parser.error("--a2c-recipe is required for sweep and omitted for pilot")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    resources = Path(os.environ.get("HORIZON_RESOURCES") or ROOT / "minecraft/resources/26.3").resolve()
    root = args.root.resolve() / args.cohort
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = build_manifest(args, resources)
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Later documentation/receipt commits can resume the same benchmark source and inputs.
        if {**manifest, "git_commit": previous["git_commit"]} != previous:
            raise ValueError(f"benchmark settings differ from {manifest_path}")
    else:
        write_json(manifest_path, manifest)
    jobs = list(expected_runs(manifest))
    jobs.sort(key=lambda job: (job[0]["rung"] != "hard", job[2], job[1]))
    incomplete = [job for job in jobs if not run_path(root, *job).exists()]
    print(f"{args.cohort}: {len(incomplete)} pending / {len(jobs)} runs, {args.workers} workers", flush=True)
    started = perf_counter()
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(resources,)) as pool:
        futures = {pool.submit(run_job, root, *job, manifest["checkpoints"], args.a2c_recipe): job for job in incomplete}
        for future in as_completed(futures):
            course, method, seed = futures[future]
            try:
                future.result()
            except Exception as error:
                print(f"failed {course['name']}/{method}/{seed}: {error!r}", file=sys.stderr, flush=True)
                errors.append(error)
    print(f"{len(incomplete) - len(errors)} runs finished in {perf_counter() - started:.1f}s", flush=True)
    if errors:
        raise ExceptionGroup("benchmark jobs failed", errors)


if __name__ == "__main__":
    # Keep worker callables in an importable module when research/run.py uses runpy.
    import_module("paper_multiseed").main()
