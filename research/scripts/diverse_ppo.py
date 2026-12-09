"""Run a matched, fixed-tick PPO arm on the certified diverse training split."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from campaign_ppo import extend_vocabulary
from campaign_training import LAYOUTS, LAYOUT_WIDTHS, resources_for, runtime_provenance, save_actor
from diverse_ppo_aux import ActorAuxiliary, V3_TRAIN_SHA256, v3_observations, v3_rehearsal_rows, witness_tensors
from diverse_splits import ROOT, digest, read_frozen, read_manifest
from horizon_parkour.ppo import ParkourVecEnv, configure_runtime
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.research.plr import Level, LevelSampler
from horizon_parkour.research.route_policy import RUNWAY_LAYOUT
from horizon_parkour.staged_ppo import RecordDurations
from multicourse_policy import batch_for
from refine_multicourse import export_joint, joint_ppo
from staged_training import log, positive
from train_report import write_json


DEFAULT_FREEZE = ROOT / "research/data/diverse_v1_v2_split_v1.json"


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
                counts["progress_sum"] += float(passed.sum()) / group.stage_count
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
            if group.native_ticks != group.policy_ticks:
                raise RuntimeError("prefix restoration is outside the matched PPO budget")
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
        values = counts.get(key, Counter())
        totals.update(values)
        for bucket in ("all", *row["buckets"]):
            seen.setdefault(bucket, Counter()).update(values)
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


def checkpoint(folder, source, model, sampler_state, window):
    folder.mkdir()
    save_actor(folder / "actor.pt", export_joint(source, model.policy))
    model.save(folder / "ppo.zip")
    write_json(folder / "sampler.json", sampler_state)
    result = {"window": window, "trained_ticks": model.num_timesteps, "policy_sha256": policy_digest(model.policy),
              "sha256": {name: digest((folder / name).read_bytes()) for name in ("actor.pt", "ppo.zip", "sampler.json")}}
    write_json(folder / "checkpoint.json", result)
    return result


def train(args):
    start = perf_counter()
    train_set, frozen, freeze_sha = load_train_witnesses(args.dataset, args.freeze)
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
                if key not in ("out", "sampler", "dataset", "freeze", "checkpoint", "v3_train_manifest")}
    settings["frontier_weight"] = frontier_weight
    score_rule = "absolute_gae"
    args.out.mkdir(parents=True, exist_ok=False)
    total = {}
    window_ticks = args.groups * args.slots * args.rollout_steps
    windows = args.steps // window_ticks
    model = None
    auxiliary = None
    with ExitStack() as context:
        resources, physics = resources_for(context)
        witness = v3 = None
        witness_ticks = v3_ticks = 0
        v3_rows = []
        if args.bc_weight:
            witness, witness_ticks = witness_tensors(train_set, expanded, resources, args.layout,
                                                     full_route_batch, args.bc_hard_weight)
        if args.v3_kl_weight:
            v3_rows = v3_rehearsal_rows(args.v3_train_manifest, args.dataset, frozen, train_set,
                                        seed=args.seed, per_family=args.v3_courses_per_family)
            v3, v3_ticks = v3_observations(args.v3_train_manifest, v3_rows, resources, args.layout)
        preprocessing = {"witnesses": len(train_set) if witness is not None else 0,
                         "witness_native_ticks": witness_ticks,
                         "v3_train_manifest_sha256": V3_TRAIN_SHA256 if v3 is not None else None,
                         "v3_courses": [row["id"] for row in v3_rows], "v3_native_ticks": v3_ticks,
                         "tensor_sha256": {
                             name: [digest(tensor.contiguous().numpy().tobytes()) for tensor in tensors]
                             for name, tensors in (("witness", witness), ("v3_kl", v3)) if tensors is not None
                         }}
        config = {
            "schema": 1, "sampler": args.sampler, "settings": settings, "physics": physics, "score_rule": score_rule,
            "runtime": runtime_provenance(), "freeze_sha256": freeze_sha,
            "train_manifest_sha256": frozen["splits"]["train"]["manifest_sha256"],
            "source_checkpoint_sha256": digest(args.checkpoint.read_bytes()),
            "architecture": {"actor_hidden_width": expanded.hidden_width,
                             "actor_residual_blocks": expanded.residual_blocks,
                             "observation_width": expanded.observation_width,
                             "ppo_batch_size": 256, "ppo_max_epochs": 4, "gamma": 0.995,
                             "clip_range": 0.10, "target_kl": 0.012,
                             "vocabulary_added": len(expanded.actions) - len(source.actions)},
            "stage_settings": {"hop_ticks": 80, "progress_weight": 0.15, "landing_reward": 1.0,
                               "fall_penalty": 0.0, "crouch_penalty": 0.0, "practice": False},
            "window_ticks": window_ticks, "windows": windows,
            "auxiliary_preprocessing": preprocessing,
        }
        write_json(args.out / "config.json", config)
        initial_sampler = sampler.state_dict()
        for index in range(1, windows + 1):
            before = sampler.probabilities()
            drawn = sampler.sample(args.groups)
            with ExitStack() as segment:
                groups = [segment.enter_context(closing(full_route_batch(
                    courses[key][1], args.slots, resources, args.layout, progress_weight=0.15,
                ))) for key in drawn]
                env = DiverseVecEnv(MixedStagedBatch(groups), expanded.actions.numpy())
                if model is None:
                    model = joint_ppo(expanded, env, args)
                    initial = checkpoint(args.out / "initial", expanded, model, initial_sampler, 0)
                    if args.bc_weight or args.live_kl_weight or args.v3_kl_weight:
                        auxiliary = ActorAuxiliary(model.policy, expanded, witness, v3, args)
                else:
                    model.set_env(env, force_reset=True)
                world_seed = args.seed + index * env.num_envs
                env.seed(world_seed)
                feedback = RolloutFeedback()
                metrics = model.learn_window(window_ticks, env, callback=feedback)
                counts = env.observations_by_level(drawn, feedback)
                if sum(row["ticks"] for row in counts.values()) != window_ticks or metrics["timesteps"] != window_ticks:
                    raise RuntimeError("rollout and native tick budgets differ")
                if auxiliary is not None:
                    live = torch.from_numpy(model.rollout_buffer.observations).reshape(-1, expanded.observation_width)
                    metrics["auxiliary"] = auxiliary.update(live)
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
                final = checkpoint(folder, expanded, model, sampler.state_dict(), index)
                print(f"{args.sampler:7} window {index:4}/{windows}, {model.num_timesteps:7} ticks, "
                      f"{perf_counter() - start:.1f} s", flush=True)
    if model.num_timesteps != args.steps:
        raise RuntimeError("PPO did not consume the exact requested tick budget")
    write_json(args.out / "summary.json", {
        "sampler": args.sampler, "initial": initial, "final": final, "distinct_levels": len(total),
        "buckets": bucket_stats(courses, total, probabilities), "wall_seconds": perf_counter() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampler", required=True, choices=("uniform", "plr"))
    parser.add_argument("--layout", default=RUNWAY_LAYOUT, choices=LAYOUTS)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--steps", type=positive, required=True)
    parser.add_argument("--groups", type=positive, default=12)
    parser.add_argument("--slots", type=positive, default=2)
    parser.add_argument("--rollout-steps", type=positive, default=128)
    parser.add_argument("--checkpoint-every", type=positive, default=64)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--entropy", type=float, default=0.001)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--rho", type=float, default=0.30)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--prior-mode", choices=("none", "frontier"), default="none")
    parser.add_argument("--frontier-weight", type=float, default=3.0, help="rank multiplier with --prior-mode frontier")
    parser.add_argument("--bc-weight", type=float, default=0.0, help="cross-entropy weight on certified train witnesses")
    parser.add_argument("--bc-hard-weight", type=float, default=4.0, help="relative BC mass for certified hard courses")
    parser.add_argument("--live-kl-weight", type=float, default=0.0, help="initial actor KL weight on PPO observations")
    parser.add_argument("--v3-kl-weight", type=float, default=0.0, help="initial actor KL weight on archived V3 train states")
    parser.add_argument("--v3-train-manifest", type=Path, help="original sealed-audit V3 train manifest for KL rehearsal")
    parser.add_argument("--v3-courses-per-family", type=positive, default=16)
    parser.add_argument("--aux-batches", type=positive, default=4, help="256-example actor-only updates per PPO window")
    args = parser.parse_args()
    window_ticks = args.groups * args.slots * args.rollout_steps
    if (args.seed >= 2**32 or window_ticks < 256 or window_ticks % 256 or args.steps % window_ticks
            or not isfinite(args.lr) or args.lr <= 0 or not isfinite(args.entropy) or args.entropy < 0
            or not 0 <= args.gae_lambda <= 1):
        parser.error("use a 32-bit seed, valid PPO parameters, and full rollouts in multiples of 256 ticks")
    if (any(not isfinite(weight) or weight < 0 for weight in (args.bc_weight, args.live_kl_weight, args.v3_kl_weight))
            or not isfinite(args.bc_hard_weight) or args.bc_hard_weight <= 0
            or bool(args.v3_kl_weight) != bool(args.v3_train_manifest)):
        parser.error("use finite nonnegative auxiliary weights, a positive hard-course weight, and pair V3 KL with its manifest")
    configure_runtime()
    train(args)


if __name__ == "__main__":
    main()
