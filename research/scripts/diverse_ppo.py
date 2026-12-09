"""Run a matched, fixed-tick PPO arm on the certified diverse training split."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import ctypes
from dataclasses import asdict
import json
from math import cos, isfinite, pi
from pathlib import Path
import random
from shutil import copytree, rmtree
import sys
from time import perf_counter

import numpy as np
import torch

from campaign_ppo import extend_vocabulary
from campaign_regressions import BENCHMARKS
from campaign_training import LAYOUTS, LAYOUT_WIDTHS, resources_for, runtime_provenance, save_actor
from diverse_ppo_aux import (ActorAuxiliary, PackedVoxelWitnesses, V3_TRAIN_SHA256, checked_witnesses,
                            v3_observations, v3_rehearsal_rows, witness_starts, witness_tensors)
from diverse_splits import ROOT, digest, read_frozen, read_manifest
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.research.plr import Level, LevelSampler
from horizon_parkour.research.route_policy import RUNWAY_LAYOUT
from horizon_parkour.staged_ppo import RecordDurations
from multicourse_policy import batch_for
from refine_multicourse import export_joint, joint_ppo
from stable_baselines3.common.utils import FloatSchedule
from staged_training import log, positive
from train_report import write_json


DEFAULT_FREEZE = ROOT / "research/data/diverse_v1_v2_split_v1.json"
DEFAULT_V3_SUITE = ROOT / BENCHMARKS["v3-sealed"][0]


def checked_freeze(dataset, expected):
    receipt, freeze_sha = read_frozen(dataset)
    if digest(expected.read_bytes()) != freeze_sha:
        raise ValueError("dataset differs from the expected split freeze")
    return receipt, freeze_sha


def load_train_witnesses(dataset, expected=DEFAULT_FREEZE):
    frozen, freeze_sha = checked_freeze(dataset, expected)
    if freeze_sha != digest(DEFAULT_FREEZE.read_bytes()):
        raise ValueError("training witnesses require the committed diverse split freeze")
    train = read_manifest(dataset, "train", frozen["splits"]["train"])
    if len({row["fingerprint"] for row, _ in train}) != frozen["splits"]["train"]["count"]:
        raise ValueError("training witness fingerprints differ from the freeze")
    return train, frozen, freeze_sha


def full_route_batch(raw, slots, resources, layout, **kwargs):
    batch = batch_for(raw, slots, resources, layout, allow_goal_only=True, **kwargs)
    batch.set_depth(batch.stage_count)
    return batch


def benchmark_identities(dataset, frozen, v3_suite):
    from evaluate_diverse_ppo import sealed_v3

    splits = {name: read_manifest(dataset, name, frozen["splits"][name]) for name in ("dev", "held-out")}
    splits["v3"], _ = sealed_v3(v3_suite)
    return splits


def exclusion_sets(splits):
    return tuple({row[field] for cases in splits.values() for row, _ in cases}
                 for field in ("fingerprint", "occupancy_sha256"))


class RolloutFeedback(RecordDurations):
    def _on_rollout_end(self):
        # Capture before SB3 flattens and shuffles the rollout buffer for optimization.
        self.abs_gae_by_slot = np.abs(self.model.rollout_buffer.advantages).mean(axis=0, dtype=np.float64)


class DiverseVecEnv(ParkourVecEnv):
    def __init__(self, batch, vocabulary):
        super().__init__(batch, action_vocabulary=vocabulary)
        self.outcomes = [Counter() for _ in self.batch.groups]

    def _step_batch(self, actions):
        obs, rewards, terminal, truncated, infos = super()._step_batch(actions)
        for group, section, counts in zip(self.batch.groups, self.batch.slices, self.outcomes, strict=True):
            done = terminal[section] | truncated[section]
            if done.any():
                passed = group.passed[done]
                counts["episodes"] += len(passed)
                counts["solves"] += int(np.count_nonzero(passed == group.stage_count))
                start_stage = group.start_stage[done]
                counts["progress_sum"] += float(((passed - start_stage) / (group.stage_count - start_stage)).sum())
        return obs, rewards, terminal, truncated, infos

    def observations_by_level(self, drawn, feedback):
        counts = {}
        for level, group, section, outcomes in zip(
            drawn, self.batch.groups, self.batch.slices, self.outcomes, strict=True
        ):
            visits = counts.setdefault(level, Counter())
            visits.update(outcomes)
            visits.update(draws=1, ticks=group.policy_ticks, gae_sum=(
                float(feedback.abs_gae_by_slot[section].mean()) * group.policy_ticks
            ))
        return counts


def episode_stats(row):
    n = row["episodes"]
    return {"episodes": n, "solves": row["solves"], "solve_rate": row["solves"] / n if n else None,
            "mean_progress": row["progress_sum"] / n if n else None}


def learning_potential(row, rule="solve_discounted_gae"):
    magnitude = row["gae_sum"] / row["ticks"]
    if rule == "absolute_gae":
        return magnitude
    if rule == "solve_discounted_gae":
        # Retain the original score for reconstruction of archived runs.
        return magnitude * (1 - 0.9 * (episode_stats(row)["solve_rate"] or 0))
    raise ValueError(f"unknown PLR score rule: {rule}")


def bucket_stats(courses, counts, probabilities):
    seen = {}
    mass = Counter()
    totals = Counter()
    for key, (row, _) in courses.items():
        values = counts.get(key)
        if values:
            totals.update(values)
        for bucket in ("all", *row["buckets"]):
            if bucket not in seen:
                seen[bucket] = Counter()
            if values:
                seen[bucket].update(values)
            mass[bucket] += probabilities[key]
    return {
        bucket: {**episode_stats(values), "draws": values["draws"], "ticks": values["ticks"],
                 "sampling_share": values["ticks"] / totals["ticks"],
                 "draw_share": values["draws"] / totals["draws"], "next_draw_probability": mass[bucket]}
        for bucket, values in sorted(seen.items())
    }


def policy_digest(policy):
    return digest(b"".join(name.encode() + value.detach().cpu().contiguous().numpy().tobytes()
                           for name, value in sorted(policy.state_dict().items())))


def jsonl_prefix(path, windows):
    if not windows:
        return b""
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) < windows or not lines[windows - 1].endswith(b"\n"):
        raise ValueError("resume checkpoint has incomplete rollout receipts")
    return b"".join(lines[:windows])


def window_lr(base, schedule, ticks, total):
    return base * (1 + cos(pi * ticks / total)) / 2 if schedule == "cosine" else base


def peak_working_set():
    if sys.platform != "win32":
        return None

    class ProcessMemoryCounters(ctypes.Structure):
        # PROCESS_MEMORY_COUNTERS consists of two DWORDs and eight SIZE_T values.
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong), ("bytes", ctypes.c_size_t * 8)]

    counters = ProcessMemoryCounters(size=ctypes.sizeof(ProcessMemoryCounters))
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    read_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    read_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong)
    if not read_memory(process(), ctypes.byref(counters), counters.size):
        return None
    return counters.bytes[0]


def dev_score(entry):
    return entry["dev"]["all"]["sampled"]["solve_rate"]


def publish_best_dev(folder, entry):
    dest = folder.parent / "best-dev"
    staging = dest.with_name(".best-dev.pending")
    backup = dest.with_name(".best-dev.previous")
    copytree(folder, staging)
    write_json(staging / "selection.json", {"window": entry["window"], "sampled_solve_rate": dev_score(entry),
                                             "actor_sha256": entry["actor_sha256"]})
    if dest.exists():
        dest.rename(backup)
    try:
        staging.rename(dest)
    except OSError:
        if backup.exists():
            backup.rename(dest)
        raise
    if backup.exists():
        rmtree(backup)


def checkpoint(folder, source, model, sampler_state, window, auxiliary=None, *, wall_seconds=0.0):
    staging = folder.with_name(f".{folder.name}.pending")
    staging.mkdir()
    actor = export_joint(source, model.policy)
    save_actor(staging / "actor.pt", actor)
    model.save(staging / "ppo.zip")
    write_json(staging / "sampler.json", sampler_state)
    name, keys, position, has_gauss, spare = np.random.get_state()
    torch.save({"torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                "numpy_rng": (name, keys.tolist(), position, has_gauss, spare),
                "auxiliary": auxiliary.state_dict() if auxiliary else None}, staging / "resume.pt")
    result = {"window": window, "trained_ticks": model.num_timesteps, "policy_sha256": policy_digest(model.policy),
              "sha256": {name: digest((staging / name).read_bytes()) for name in ("actor.pt", "ppo.zip", "sampler.json")},
              "resume_sha256": digest((staging / "resume.pt").read_bytes()),
              "rollouts_sha256": digest(jsonl_prefix(folder.parent / "rollouts.jsonl", window)),
              "wall_seconds": wall_seconds}
    write_json(staging / "checkpoint.json", result)
    staging.rename(folder)
    return result


def restore_training(folder, env, expanded, witness, v3, args):
    receipt = json.loads((folder / "checkpoint.json").read_bytes())
    if digest((folder / "resume.pt").read_bytes()) != receipt["resume_sha256"]:
        raise ValueError("resume state digest changed")
    model = TimedPPO.load(folder / "ppo.zip", env=env, device="cpu")
    if model.num_timesteps != receipt["trained_ticks"] or policy_digest(model.policy) != receipt["policy_sha256"]:
        raise ValueError("resumed PPO state differs from its receipt")
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    auxiliary = make_auxiliary(model, expanded, witness, v3, args)
    if auxiliary is not None:
        auxiliary.load_state_dict(state["auxiliary"])
    name, keys, position, has_gauss, spare = state["numpy_rng"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, spare))
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    return model, auxiliary


def make_auxiliary(model, expanded, witness, v3, args):
    if args.bc_weight or args.live_kl_weight or args.v3_kl_weight:
        return ActorAuxiliary(model.policy, expanded, witness, v3, args)
    return None


def carry_run(folder, out, config):
    from diverse_ppo_resume import check_resume_sources
    from evaluate_diverse_ppo import check_checkpoint

    parent = folder.parent
    previous = json.loads((parent / "config.json").read_bytes())
    def comparable(data):
        return {**data, "windows": None, "settings": {**data["settings"], "steps": None},
                "runtime": {**data["runtime"], "git_head": None}}
    if comparable(previous) != comparable(config):
        raise ValueError("resume requires the original training recipe, data, and runtime")
    if config["settings"].get("lr_schedule") == "cosine" and previous["windows"] != config["windows"]:
        raise ValueError("cosine resume requires the original tick budget")
    check_resume_sources(ROOT, previous["runtime"]["git_head"], expanded_pool="train_pool_receipt_sha256" in previous)
    index = json.loads((folder / "checkpoint.json").read_bytes())["window"]
    if not 0 <= index <= previous["windows"] or index >= config["windows"]:
        raise ValueError("resume requires a checkpoint earlier than the new target")
    receipt = check_checkpoint(folder, index, index * config["window_ticks"])
    initial = check_checkpoint(parent / "initial", 0, 0)
    prefix = jsonl_prefix(parent / "rollouts.jsonl", index)
    if digest(prefix) != receipt["rollouts_sha256"]:
        raise ValueError("resume rollout prefix digest changed")
    total = {}
    for line in prefix.splitlines():
        for key, row in json.loads(line)["levels"].items():
            total.setdefault(key, Counter()).update({k: v for k, v in row.items()
                                                      if k not in ("score", "draw_probability")})
    copytree(parent / "initial", out / "initial")
    for step in range(config["settings"]["checkpoint_every"], index + 1, config["settings"]["checkpoint_every"]):
        name = f"window-{step:05}"
        if (parent / name).is_dir():
            copytree(parent / name, out / name)
    if index and not (out / f"window-{index:05}").exists():
        copytree(folder, out / f"window-{index:05}")
    (out / "rollouts.jsonl").write_bytes(prefix)
    curve = parent / "learning-curve.jsonl"
    elapsed = receipt.get("wall_seconds", 0.0)
    dev_window = 0
    best = None
    if curve.exists():
        for line in curve.read_bytes().splitlines():
            entry = json.loads(line)
            if entry["window"] <= index:
                log(out / curve.name, entry)
                elapsed = max(elapsed, entry["wall_seconds"])
                dev_window = entry["window"]
                if best is None or dev_score(entry) > dev_score(best):
                    best = entry
    if best is not None:
        publish_best_dev(out / f"window-{best['window']:05}", best)
    return index, initial, total, elapsed, dev_window, best


def dev_curve(out, folder, receipt, dev, resources, layout, samples, buckets, seconds):
    from evaluate_diverse_ppo import aggregate, episode_key
    from evaluate_campaign import derived_seed
    from staged_training import evaluate

    start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        actor = JointPolicy.load(folder / "actor.pt")
    scores = {}
    dest = folder / "dev-episodes.jsonl"
    for row, raw in dev:
        with closing(full_route_batch(raw, samples, resources, layout)) as batch:
            attempts, _, _ = evaluate(actor, batch, samples, derived_seed(70123, row["fingerprint"], 0))
            for attempt in attempts:
                attempt["stages"] = batch.stage_count
        scores[row["id"]] = attempts
        log(dest, {**episode_key("dev", "plr", row), "attempts": attempts})
    result = aggregate(dev, scores)
    entry = {
        "window": receipt["window"], "trained_ticks": receipt["trained_ticks"], "seed": 70123, "samples": samples,
        "actor_sha256": receipt["sha256"]["actor.pt"], "episodes_sha256": digest(dest.read_bytes()),
        "dev": result, "sampling": buckets, "wall_seconds": seconds + perf_counter() - start,
    }
    log(out / "learning-curve.jsonl", entry)
    return entry


def train(args):
    start = perf_counter()
    train_set, frozen, freeze_sha = load_train_witnesses(args.dataset, args.freeze)
    benchmarks = (benchmark_identities(args.dataset, frozen, args.v3_suite)
                  if args.staged_start_prob or args.train_pool or args.v3_kl_weight else None)
    exclusions = exclusion_sets(benchmarks) if benchmarks else (set(), set())
    train_manifest_sha = frozen["splits"]["train"]["manifest_sha256"]
    pool_receipt_sha = None
    if args.train_pool is not None:
        from diverse_train_pool import DEFAULT_RECEIPT, load_pool

        train_set, pool, pool_receipt_sha = load_pool(args.train_pool, freeze_sha, digest(args.v3_suite.read_bytes()),
                                                     benchmarks, getattr(args, "train_pool_receipt", None) or DEFAULT_RECEIPT)
        train_manifest_sha = pool["manifest_sha256"]
    dev = None
    if args.dev_samples:
        dev = benchmarks["dev"] if benchmarks else read_manifest(args.dataset, "dev", frozen["splits"]["dev"])
    witness_set = checked_witnesses(train_set, *exclusions)
    levels = [Level(row["fingerprint"], row["split"], "frontier" in row["buckets"]) for row, _ in train_set]
    frontier_weight = args.frontier_weight if args.prior_mode == "frontier" else 1.0
    sampler = LevelSampler(levels, mode=args.sampler, seed=args.seed, rho=args.rho, beta=args.beta,
                           frontier_weight=frontier_weight)
    courses = {row["fingerprint"]: (row, raw) for row, raw in train_set}
    source = JointPolicy.load(args.checkpoint)
    if source.observation_width != LAYOUT_WIDTHS[args.layout]:
        raise ValueError("checkpoint and requested observation layout differ")
    # Retain the starting policy and add any missing packets only from certified training witnesses.
    packets = torch.tensor(sorted({(*action, 0) for row, _ in train_set for action in row["actions"]}))
    expanded = extend_vocabulary(source, packets)
    settings = {key: value for key, value in vars(args).items()
                if key not in ("out", "sampler", "dataset", "freeze", "checkpoint", "v3_train_manifest", "resume", "v3_suite",
                               "train_pool", "train_pool_receipt")}
    settings["frontier_weight"] = frontier_weight
    schedule = getattr(args, "lr_schedule", "constant")
    score_rule = "absolute_gae"
    args.out.mkdir(parents=True, exist_ok=False)
    total = {}
    elapsed = 0.0
    window_ticks = args.groups * args.slots * args.rollout_steps
    windows = args.steps // window_ticks
    model = None
    auxiliary = None
    with ExitStack() as context:
        resources, physics = resources_for(context)
        witness = v3 = None
        witness_ticks = v3_ticks = 0
        v3_rows = []
        archives = {}
        if args.bc_weight or args.staged_start_prob:
            witness, witness_ticks = witness_tensors(witness_set, expanded, resources, args.layout, full_route_batch,
                                                     args.bc_hard_weight, archives=archives if args.staged_start_prob else None,
                                                     collect=bool(args.bc_weight), compact_starts=True)
        if args.v3_kl_weight:
            v3_rows = v3_rehearsal_rows(args.v3_train_manifest, args.dataset, frozen, train_set,
                                        seed=args.seed, per_family=args.v3_courses_per_family)
            v3, v3_ticks = v3_observations(args.v3_train_manifest, v3_rows, resources, args.layout, exclusions=exclusions)
        archive_receipt = {key: [{"stage": stage, "tick": len(entry.actions), "seed": entry.seed,
                                  "sha256": digest(json.dumps(asdict(entry), sort_keys=True).encode())}
                                 for stage, entry in witness_starts(courses[key][0], starts)]
                           for key, starts in archives.items() if starts}
        preprocessing = {"witnesses": len(witness_set) if witness is not None else 0,
                         "witness_fingerprints": [row["fingerprint"] for row, _ in witness_set] if witness is not None else [],
                         "staged_starts": archive_receipt,
                         "witness_native_ticks": witness_ticks,
                         "v3_train_manifest_sha256": V3_TRAIN_SHA256 if v3 is not None else None,
                         "v3_courses": [row["id"] for row in v3_rows], "v3_native_ticks": v3_ticks,
                         "tensor_sha256": {
                             name: tensors.digests() if isinstance(tensors, PackedVoxelWitnesses) else
                             [digest(memoryview(tensor.contiguous().numpy())) for tensor in tensors]
                             for name, tensors in (("witness", witness), ("v3_kl", v3)) if tensors is not None
                         }}
        config = {
            "schema": 1, "sampler": args.sampler, "settings": settings, "physics": physics, "score_rule": score_rule,
            "runtime": runtime_provenance(), "freeze_sha256": freeze_sha,
            "train_manifest_sha256": train_manifest_sha,
            "source_checkpoint_sha256": digest(args.checkpoint.read_bytes()),
            "architecture": {"actor_hidden_width": expanded.hidden_width,
                             "actor_residual_blocks": expanded.residual_blocks,
                             "observation_width": expanded.observation_width,
                             "ppo_batch_size": args.batch_size, "ppo_max_epochs": 4, "gamma": 0.995,
                             "clip_range": 0.10, "target_kl": 0.012,
                             "vocabulary_added": len(expanded.actions) - len(source.actions)},
            "stage_settings": {"hop_ticks": 80, "progress_weight": 0.15, "landing_reward": 1.0,
                               "fall_penalty": 0.0, "crouch_penalty": 0.0, "practice": bool(args.staged_start_prob)},
            "window_ticks": window_ticks, "windows": windows,
            "auxiliary_preprocessing": preprocessing,
        }
        if pool_receipt_sha is not None:
            config["train_pool_receipt_sha256"] = pool_receipt_sha
        initial_sampler = sampler.state_dict()
        previous = 0
        best = None
        if args.resume is not None:
            previous, initial, total, elapsed, dev_window, best = carry_run(args.resume, args.out, config)
            sampler.load_state_dict(json.loads((args.resume / "sampler.json").read_bytes()))
            write_json(args.out / "resumed-from.json", {"checkpoint": str(args.resume.resolve()), "window": previous})
            if dev and dev_window < previous:
                folder = args.out / f"window-{previous:05}"
                (folder / "dev-episodes.jsonl").unlink(missing_ok=True)
                receipt = json.loads((folder / "checkpoint.json").read_bytes())
                entry = dev_curve(args.out, folder, receipt, dev, resources, args.layout, args.dev_samples,
                                  bucket_stats(courses, total, sampler.probabilities()), elapsed + perf_counter() - start)
                if best is None or dev_score(entry) > dev_score(best):
                    publish_best_dev(folder, entry)
                    best = entry
        write_json(args.out / "config.json", config)
        prepare_seconds = perf_counter() - start
        for index in range(previous + 1, windows + 1):
            lr = window_lr(args.lr, schedule, (index - 1) * window_ticks, args.steps)
            before = sampler.probabilities()
            drawn = sampler.sample(args.groups)
            with ExitStack() as segment:
                groups = [segment.enter_context(closing(full_route_batch(
                    courses[key][1], args.slots, resources, args.layout, progress_weight=0.15,
                    witness_starts=witness_starts(courses[key][0], archives[key]) if archives.get(key) else (),
                    practice_probability=args.staged_start_prob,
                ))) for key in drawn]
                env = DiverseVecEnv(MixedStagedBatch(groups), expanded.actions.numpy())
                if model is None:
                    if args.resume is not None:
                        model, auxiliary = restore_training(args.resume, env, expanded, witness, v3, args)
                    else:
                        model = joint_ppo(expanded, env, args)
                        auxiliary = make_auxiliary(model, expanded, witness, v3, args)
                        initial = checkpoint(args.out / "initial", expanded, model, initial_sampler, 0, auxiliary)
                else:
                    model.set_env(env, force_reset=True)
                world_seed = args.seed + index * env.num_envs
                env.seed(world_seed)
                feedback = RolloutFeedback()
                if schedule == "cosine":
                    model.lr_schedule = FloatSchedule(lr)
                metrics = model.learn_window(window_ticks, env, callback=feedback)
                counts = env.observations_by_level(drawn, feedback)
                if (sum(row["ticks"] for row in counts.values()) != window_ticks or metrics["timesteps"] != window_ticks
                        or env.batch.native_ticks != window_ticks + env.batch.prefix_ticks):
                    raise RuntimeError("rollout and native policy tick budgets differ")
                if auxiliary is not None:
                    live = (torch.from_numpy(model.rollout_buffer.observations).reshape(-1, expanded.observation_width)
                            if args.live_kl_weight else None)
                    metrics["auxiliary"] = auxiliary.update(live, lr=lr)
                metrics["staged_starts"] = [{"fingerprint": key, "starts": group.practice_starts,
                                             "prefix_ticks": group.prefix_ticks}
                                            for key, group in zip(drawn, groups, strict=True) if group.practice_starts]
            scores = {key: learning_potential(values, score_rule) for key, values in counts.items()}
            sampler.update(scores)
            for key, row in counts.items():
                total.setdefault(key, Counter()).update(row)
            probabilities = sampler.probabilities()
            log(args.out / "rollouts.jsonl", {
                "window": index, "trained_ticks": model.num_timesteps, "world_seed": world_seed,
                "groups": drawn, "levels": {key: {**row, "score": scores[key], "draw_probability": before[key]}
                                            for key, row in counts.items()},
                "buckets": bucket_stats(courses, counts, probabilities), **metrics,
            })
            if index == windows or index % args.checkpoint_every == 0:
                folder = args.out / ("final" if index == windows else f"window-{index:05}")
                final = checkpoint(folder, expanded, model, sampler.state_dict(), index, auxiliary,
                                   wall_seconds=elapsed + perf_counter() - start)
                sampled = None
                if dev:
                    entry = dev_curve(args.out, folder, final, dev, resources, args.layout, args.dev_samples,
                                      bucket_stats(courses, total, probabilities), elapsed + perf_counter() - start)
                    sampled = dev_score(entry)
                    if best is None or sampled > dev_score(best):
                        publish_best_dev(folder, entry)
                        best = entry
                label = f", dev sampled {sampled:.2%}" if sampled is not None else ""
                print(f"{args.sampler:7} window {index:4}/{windows}, {model.num_timesteps:7} ticks, "
                      f"{elapsed + perf_counter() - start:.1f} s{label}", flush=True)
    if model.num_timesteps != args.steps:
        raise RuntimeError("PPO did not consume the exact requested tick budget")
    write_json(args.out / "summary.json", {
        "sampler": args.sampler, "initial": initial, "final": final, "distinct_levels": len(total),
        "buckets": bucket_stats(courses, total, probabilities), "wall_seconds": elapsed + perf_counter() - start,
        "prepare_seconds": prepare_seconds, "peak_working_set_bytes": peak_working_set(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-pool", type=Path, help="certified expanded training pool; evaluation still uses --dataset")
    parser.add_argument("--train-pool-receipt", type=Path, help="expected receipt for a non-default training pool")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="resume from a checkpoint directory into a new output directory")
    parser.add_argument("--sampler", required=True, choices=("uniform", "plr"))
    parser.add_argument("--layout", default=RUNWAY_LAYOUT, choices=LAYOUTS)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--steps", type=positive, required=True)
    parser.add_argument("--groups", type=positive, default=12)
    parser.add_argument("--slots", type=positive, default=2)
    parser.add_argument("--rollout-steps", type=positive, default=128)
    parser.add_argument("--batch-size", type=positive, default=256)
    parser.add_argument("--checkpoint-every", type=positive, default=64)
    parser.add_argument("--dev-samples", type=int, default=0, help="sampled dev attempts per course at each checkpoint")
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--entropy", type=float, default=0.001)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--rho", type=float, default=0.30)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--prior-mode", choices=("none", "frontier"), default="none")
    parser.add_argument("--frontier-weight", type=float, default=3.0, help="rank multiplier with --prior-mode frontier")
    parser.add_argument("--bc-weight", type=float, default=0.0, help="cross-entropy weight on certified train witnesses")
    parser.add_argument("--bc-hard-weight", type=float, default=4.0, help="relative BC mass for certified hard courses")
    parser.add_argument("--live-kl-weight", type=float, default=0.0, help="initial actor KL weight on PPO observations")
    parser.add_argument("--staged-start-prob", type=float, default=0.0, help="chance of a certified train-witness start")
    parser.add_argument("--v3-kl-weight", type=float, default=0.0, help="initial actor KL weight on archived V3 train states")
    parser.add_argument("--v3-train-manifest", type=Path, help="original sealed-audit V3 train manifest for KL rehearsal")
    parser.add_argument("--v3-suite", type=Path, default=DEFAULT_V3_SUITE, help="pinned V3 exclusion suite")
    parser.add_argument("--v3-courses-per-family", type=positive, default=16)
    parser.add_argument("--aux-batches", type=positive, default=4, help="256-example actor-only updates per PPO window")
    args = parser.parse_args()
    if args.train_pool_receipt and not args.train_pool:
        parser.error("--train-pool-receipt requires --train-pool")
    window_ticks = args.groups * args.slots * args.rollout_steps
    if (args.seed >= 2**32 or args.batch_size < 2 or window_ticks < args.batch_size
            or window_ticks % args.batch_size or args.steps % window_ticks
            or not isfinite(args.lr) or args.lr <= 0 or not isfinite(args.entropy) or args.entropy < 0
            or not 0 <= args.gae_lambda <= 1 or not 0 <= args.staged_start_prob <= 1 or not 0 <= args.dev_samples <= 16):
        parser.error("use a 32-bit seed, valid probabilities, 0–16 dev samples, and full rollouts split into equal minibatches")
    if (any(not isfinite(weight) or weight < 0 for weight in (args.bc_weight, args.live_kl_weight, args.v3_kl_weight))
            or not isfinite(args.bc_hard_weight) or args.bc_hard_weight <= 0
            or bool(args.v3_kl_weight) != bool(args.v3_train_manifest)):
        parser.error("use finite nonnegative auxiliary weights, a positive hard-course weight, and pair V3 KL with its manifest")
    configure_runtime()
    train(args)


if __name__ == "__main__":
    main()
