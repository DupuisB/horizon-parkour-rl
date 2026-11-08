#!/usr/bin/env python3
"""Train or evaluate a bounded, single-threaded Horizon PPO run."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

# Set before importing NumPy and Torch. Their math libraries can read these on import.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from torch import isfinite, nn

from horizon_parkour import OBSERVATION_VERSION, ParkourBatch, Resources
from horizon_parkour.approach import TASK
from horizon_parkour.ppo import LANDING_TASK, ParkourVecEnv, TimedPPO, configure_runtime, evaluate_policy, make_batch
from horizon_parkour.takeoff import TASK as TAKEOFF_TASK

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "benchmark/m5b2-v1"
MANIFEST_SHA256 = "98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c"
HORIZON = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
RESOURCES = (
    "horizon-resources.json", "attributes.json", "movement-properties.nbt",
    "gameplay-facts.json", "cached-collision.nbt", "block-tags.json",
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def resource_hashes(resource_dir):
    return {name: digest(resource_dir / name) for name in RESOURCES}


def source_metadata(resource_dir):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    cpu = platform.processor()
    proc_cpu = Path("/proc/cpuinfo")
    if proc_cpu.exists():
        cpu = next((line.partition(":")[2].strip() for line in proc_cpu.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return {
        "schema": 1,
        "benchmark": FROZEN.name,
        "manifest_sha256": MANIFEST_SHA256,
        "project_commit": git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(git("status", "--porcelain")),
        "horizon_revision": HORIZON,
        "minecraft_version": "26.3",
        "course_version": 1,
        "observation_version": OBSERVATION_VERSION,
        "reward": "native_sparse_v1",
        "resource_sha256": resource_hashes(resource_dir),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": cpu,
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "torch_threads": 1,
            "torch_interop_threads": 1,
            "rust": subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True).strip(),
            "packages": {name: version(name) for name in (
                "horizon-parkour", "torch", "stable-baselines3", "gymnasium", "numpy", "maturin",
            )},
            "uv_lock_sha256": digest(ROOT / "uv.lock"),
            "cargo_lock_sha256": digest(ROOT / "Cargo.lock"),
        },
    }


def load_courses(config, exporter):
    manifest = (FROZEN / "manifest.jsonl").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("the M5b2-v1 manifest differs from the frozen benchmark")
    splits = {entry["case"]["id"]: entry["split"] for entry in map(json.loads, manifest.splitlines())}
    train, validation = config["training_ids"], config["validation_ids"]
    for ids, split in ((train, "training"), (validation, "validation")):
        if split == "validation" and not ids and config.get("task") in (TASK, TAKEOFF_TASK, LANDING_TASK):
            continue
        if not ids or len(set(ids)) != len(ids) or any(splits.get(course_id) != split for course_id in ids):
            raise ValueError(f"expected distinct, nonempty course IDs from the frozen {split} split")
    courses = {}
    with tempfile.TemporaryDirectory() as work:
        for course_id in (*train, *validation):
            path = Path(work) / "course.json"
            subprocess.run([exporter, "course", FROZEN, course_id, path], check=True)
            courses[course_id] = path.read_text()
            path.unlink()
    return courses


def evaluation_suites(stack, courses, config, resources):
    suites = {}
    for name, key in (("training", "training_ids"), ("validation", "validation_ids")):
        if not config[key]:
            continue
        ids = config[key] * config["eval_episodes_per_course"][name]
        batch = make_batch(ids, courses, config, resources)
        stack.callback(batch.close)
        suites[name] = batch, ids
    return suites


def assess(model, suites, config):
    return {
        name: {
            mode: evaluate_policy(model, batch, ids, config["eval_seed"], mode == "greedy")
            for mode in ("greedy", "sampled")
        }
        for name, (batch, ids) in suites.items()
    }


def checkpoint(run, step):
    record = read_json(run / "metrics" / f"{step:09d}.json")
    path = run / "checkpoints" / f"{step:09d}.zip"
    if digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"checkpoint checksum does not match: {path}")
    return path


def object_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def executable_inputs():
    # Bind semantic implementations, not just tensor dimensions. New protocols
    # additionally bind the actual loaded native binary.
    paths = sorted([*ROOT.glob("src/**/*.rs"), *ROOT.glob("python/horizon_parkour/*.py")])
    paths += [ROOT / name for name in ("Cargo.lock", "uv.lock", "scripts/train-ppo.py")]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def evaluation_protocol(config, courses, metadata, *, legacy=False):
    protocol = {
        "schema": 1, "config": config,
        "courses": {key: object_digest(json.loads(value)) for key, value in courses.items()},
        "task": config.get("task", LANDING_TASK),
        "action_version": config["action_version"], "observation_version": OBSERVATION_VERSION,
        "horizon_revision": HORIZON, "manifest_sha256": MANIFEST_SHA256,
        "resources": metadata["resource_sha256"], "executable_inputs": executable_inputs(),
        "evaluation_algorithm": "active_rows_greedy_and_sampled_v1",
        "packages": {name: version(name) for name in ("torch", "stable-baselines3", "gymnasium", "numpy")},
    }
    if not legacy:
        from horizon_parkour import _native
        protocol["native_sha256"] = digest(Path(_native.__file__))
    return protocol


def validate_evaluation(run, step, config, courses, resource_dir):
    """Validate every binding before any SB3/cloudpickle checkpoint loading."""
    source = checkpoint(run, step)
    record = read_json(run / "metrics" / f"{step:09d}.json")
    prior = read_json(run / "provenance.json")
    if (prior["observation_version"] != OBSERVATION_VERSION
            or prior["action_version"] != config["action_version"]
            or prior["resource_sha256"] != resource_hashes(resource_dir)
            or prior["horizon_revision"] != HORIZON
            or prior["manifest_sha256"] != MANIFEST_SHA256):
        raise ValueError("evaluation environment differs from the recorded run")
    catalog = read_json(ROOT / "fixtures/historical-evaluation-protocols.json")
    binding = catalog["checkpoints"].get(record["checkpoint_sha256"])
    if binding is not None:
        # Known archives always use the reviewed catalog, even if a scratch
        # metrics sidecar has acquired a self-declared replacement protocol.
        binding = {**binding, "protocol": catalog["protocols"][binding["protocol_sha256"]]}
        if binding["provenance_sha256"] != object_digest(prior):
            raise ValueError("historical provenance differs from the trusted protocol")
    else:
        binding = record.get("evaluation_protocol")
        if binding is None or binding.get("legacy", False):
            raise ValueError("no trusted historical evaluation protocol for this checkpoint")
    expected = evaluation_protocol(config, courses, prior, legacy=binding.get("legacy", False))
    if (binding["step"] != step or binding["checkpoint_sha256"] != digest(source)
            or binding["protocol"] != expected):
        raise ValueError("evaluation protocol mismatch: configuration, geometry, semantics or executable inputs changed")
    return source, binding


def evaluate_run(args, config, courses, resource_dir, resources):
    if args.output.exists():
        raise FileExistsError(args.output)
    source, binding = validate_evaluation(args.run, args.step, config, courses, resource_dir)
    transfer = getattr(args, "transfer_config", None)
    label = getattr(args, "protocol_name", None)
    if bool(transfer) != bool(label):
        raise ValueError("transfer evaluation requires both --transfer-config and --protocol-name")
    protocol = binding["protocol"]
    if transfer:
        config = read_json(transfer)
        if config["action_version"] != protocol["action_version"]:
            raise ValueError("transfer cannot reinterpret the policy action semantics")
        courses = load_courses(config, args.exporter.resolve())
        protocol = evaluation_protocol(config, courses, read_json(args.run / "provenance.json"))
    source_identity = object_digest(binding)
    transfer_identity = object_digest({
        "kind": "transfer", "name": label, "source_protocol_sha256": source_identity,
        "step": args.step, "checkpoint_sha256": digest(source), "protocol": protocol,
    }) if transfer else source_identity
    identity = {"kind": "transfer" if transfer else "original", "name": label or "saved-evaluation",
                "source_protocol_sha256": source_identity,
                "protocol_sha256": transfer_identity, "protocol": protocol}
    with ExitStack() as stack:
        suites = evaluation_suites(stack, courses, config, resources)
        model = TimedPPO.load(source, device="cpu")
        write_json(args.output, {"step": args.step, "checkpoint_sha256": digest(source),
                                "evaluation_protocol": identity, "evaluation": assess(model, suites, config)})


def landing_finetune_source(run, config, metadata):
    prior = read_json(run / "config.json")
    if (prior.get("task") != TAKEOFF_TASK or config.get("task") != LANDING_TASK
            or config != {**prior, "task": LANDING_TASK}):
        raise ValueError("landing fine-tuning must change only the task from forward takeoff to native landing")
    original = read_json(run / "provenance.json")
    for key in ("horizon_revision", "manifest_sha256", "observation_version", "action_version", "resource_sha256"):
        if original[key] != metadata[key]:
            raise ValueError(f"fine-tuning provenance mismatch: {key}")
    if original["reward"] != TAKEOFF_TASK or original["working_tree_dirty"]:
        raise ValueError("fine-tuning requires a takeoff checkpoint trained from a clean source tree")
    step = prior["total_timesteps"]
    return checkpoint(run, step), step


def load_landing_checkpoint(source, env, step, seed, *, n_steps=None):
    if type(env.batch) is not ParkourBatch:
        raise ValueError("landing fine-tuning requires the unwrapped native batch")
    overrides = {} if n_steps is None else {"n_steps": n_steps}
    model = TimedPPO.load(source, env=env, device="cpu", seed=seed, force_reset=True, **overrides)
    if (model.num_timesteps != step or model.get_env() is not env
            or model.get_vec_normalize_env() is not None or not model.policy.optimizer.state):
        raise ValueError("landing checkpoint did not restore the expected PPO state and native environment")
    return model


def record(run, model, suites, config, training, courses):
    step = model.num_timesteps
    evaluation = assess(model, suites, config)
    path = run / "checkpoints" / f"{step:09d}.zip"
    temporary = path.with_suffix(".tmp.zip")
    model.save(temporary)
    temporary.replace(path)
    write_json(run / "metrics" / f"{step:09d}.json", {
        "step": step,
        "checkpoint_sha256": digest(path),
        "training": training,
        "evaluation_protocol": {
            "step": step, "checkpoint_sha256": digest(path),
            "protocol": evaluation_protocol(config, courses,
                                            read_json(run / "provenance.json")),
        },
        "evaluation": evaluation,
    })
    print(f"{step}: " + ", ".join(
        f"{name} {mode}={values['success_rate']:.1%}"
        for name, modes in evaluation.items() for mode, values in modes.items()
    ), flush=True)


def train(args, config, courses, resource_dir, resources):
    batch_steps = len(config["training_ids"]) * config["slots_per_course"] * config["ppo"]["n_steps"]
    target = config["total_timesteps"] if args.stop_at is None else args.stop_at
    start = args.resume_step if args.resume else 0
    limit = config["total_timesteps"]
    metadata = source_metadata(resource_dir)
    metadata["action_version"] = config["action_version"]
    if args.fine_tune_from:
        source, start = landing_finetune_source(args.fine_tune_from, config, metadata)
        target = limit = start + limit
        metadata["fine_tune"] = {
            "run": str(args.fine_tune_from), "source_step": start,
            "checkpoint_sha256": digest(source), "additional_timesteps": config["total_timesteps"],
        }
    sizes = (limit, config["eval_interval"], target, start)
    if (any(value % batch_steps for value in sizes) or config["eval_interval"] <= 0
            or not 0 <= start < target <= limit):
        raise ValueError("budget, evaluation interval, and stop/resume steps must align to full rollouts")
    if batch_steps % config["ppo"]["batch_size"]:
        raise ValueError("the PPO minibatch size must divide the rollout size")

    seed = (config["seed"] + start) % (2**32)
    metadata.update({
        "segment_seed": seed, "start_step": start, "stop_at": target,
    })
    if config.get("task") in (TASK, TAKEOFF_TASK):
        metadata["reward"] = config["task"]
    elif config.get("approach_reward_scale", 0.0) != 0:
        metadata["reward"] = "native_sparse_v1+discounted_approach_v1"
    if args.resume:
        prior = read_json(args.resume / "config.json")
        prior_settings = {"approach_reward_scale": 0.0, **prior}
        settings = {"approach_reward_scale": 0.0, **config}
        del prior_settings["total_timesteps"], settings["total_timesteps"]
        if prior_settings != settings:
            raise ValueError("resume must use the same configuration except for the total timestep budget")
        original = read_json(args.resume / "provenance.json")
        for key in ("project_commit", "working_tree_dirty", "observation_version", "resource_sha256"):
            if original[key] != metadata[key]:
                raise ValueError(f"resume provenance mismatch: {key}")
        if original["working_tree_dirty"]:
            raise ValueError("resume requires a checkpoint from a clean source tree")
        source = checkpoint(args.resume, start)
        metadata["resume"] = {"run": str(args.resume), "checkpoint_sha256": digest(source)}

    args.output.mkdir(parents=True)
    (args.output / "metrics").mkdir()
    (args.output / "checkpoints").mkdir()
    write_json(args.output / "config.json", config)
    write_json(args.output / "provenance.json", metadata)
    with ExitStack() as stack:
        ids = config["training_ids"] * config["slots_per_course"]
        env = ParkourVecEnv(make_batch(ids, courses, config, resources))
        stack.callback(env.close)
        suites = evaluation_suites(stack, courses, config, resources)
        if args.fine_tune_from:
            model = load_landing_checkpoint(source, env, start, seed)
        elif args.resume:
            model = TimedPPO.load(source, env=env, device="cpu", seed=seed)
            if model.num_timesteps != start:
                raise ValueError("checkpoint timestep does not match the requested resume step")
        else:
            layers = config["hidden_layers"]
            model = TimedPPO(
                "MlpPolicy", env, seed=seed, device="cpu", **config["ppo"],
                policy_kwargs={"net_arch": {"pi": layers, "vf": layers}, "activation_fn": nn.Tanh},
            )
        record(args.output, model, suites, config, None, courses)
        while model.num_timesteps < target:
            before = model.num_timesteps
            steps = min(config["eval_interval"], target - before)
            training = model.learn_window(steps, env)
            if args.fine_tune_from:
                if (model.num_timesteps - before != steps
                        or any(sum(counts) != steps for counts in training["action_counts"])):
                    raise RuntimeError("landing fine-tuning applied a different number of ticks than requested")
                if training["outcomes"].get("invalid_player_state", 0):
                    raise RuntimeError("landing fine-tuning encountered an invalid native player state")
                if any(not isfinite(param).all() for param in model.policy.parameters()):
                    raise RuntimeError("landing fine-tuning produced nonfinite policy parameters")
            record(args.output, model, suites, config, training, courses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", type=Path, default=ROOT / "target/release/parkour-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("config", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--stop-at", type=int)
    training.add_argument("--resume", type=Path)
    training.add_argument("--resume-step", type=int, default=0)
    training.add_argument("--fine-tune-from", type=Path, help="initialize native landing from a final takeoff checkpoint")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("run", type=Path)
    evaluation.add_argument("step", type=int)
    evaluation.add_argument("output", type=Path)
    evaluation.add_argument("--transfer-config", type=Path)
    evaluation.add_argument("--protocol-name")
    args = parser.parse_args()
    configure_runtime()

    if args.command == "train" and (args.resume is None) != (args.resume_step == 0):
        parser.error("--resume and a positive --resume-step must be supplied together")
    if args.command == "train" and args.fine_tune_from and (args.resume or args.stop_at is not None):
        parser.error("--fine-tune-from runs one new budget and cannot be combined with --resume or --stop-at")
    config_path = args.config if args.command == "train" else args.run / "config.json"
    config = read_json(config_path)
    for key in ("seed", "eval_seed"):
        if not 0 <= config[key] < 2**32:
            raise ValueError(f"{key} must fit in an unsigned 32-bit integer")
    if config["slots_per_course"] <= 0 or any(
        config["eval_episodes_per_course"][name] <= 0
        for name in ("training", "validation") if config[f"{name}_ids"]
    ):
        raise ValueError("training and evaluation slot counts must be positive")
    courses = load_courses(config, args.exporter.resolve())
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    resources = Resources(resource_dir)
    if args.command == "train":
        train(args, config, courses, resource_dir, resources)
    else:
        evaluate_run(args, config, courses, resource_dir, resources)


if __name__ == "__main__":
    main()
