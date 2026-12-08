"""Apply low-rate staged PPO to a shared policy with optional imitation updates."""

import argparse
from contextlib import ExitStack, closing
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from course_experiment import clone_update
from horizon_parkour import Resources
from horizon_parkour.research.joint_policy import JointPolicy, ObstacleInput, PolicyResidual, VoxelInput
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.staged import ArrivalArchive
from horizon_parkour.staged_ppo import NativeTickBuffer, RecordDurations
from multicourse_policy import Evaluator, batch_for, dataset, digest, geometry, suite, suite_key
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive


def args_for_run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="shared cloning run directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--eval-seed", type=positive, required=True)
    parser.add_argument("--windows", type=positive, default=128)
    parser.add_argument("--every", type=positive, default=16)
    parser.add_argument("--samples", type=positive, default=32)
    parser.add_argument("--slots-per-course", type=positive, default=4)
    parser.add_argument("--min-jumps", type=positive, default=6)
    parser.add_argument("--max-groups", type=positive, default=12)
    parser.add_argument("--arrival-samples", type=positive, default=24)
    parser.add_argument("--practice", type=float, default=.35)
    parser.add_argument("--lr", type=float, default=.00005)
    parser.add_argument("--entropy", type=float, default=.001)
    parser.add_argument("--progress", type=float, default=.15)
    parser.add_argument("--aux-batches", type=int, default=2)
    parser.add_argument("--aux-lr", type=float, default=.0003)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.aux_batches < 0 or args.lr <= 0 or args.aux_lr <= 0 or not 0 <= args.practice <= 1:
        parser.error("invalid optimization or practice settings")
    if args.deadline and args.deadline.utcoffset() is None:
        parser.error("--deadline needs a timezone offset")
    return args


def source_witnesses(config):
    pairs = []
    for row in config["training"]:
        raw = Path(row["course"]).read_bytes()
        trace = Path(row["trace"]).read_bytes()
        if digest(raw) != row["course_sha256"] or digest(trace) != row["trace_sha256"]:
            raise ValueError("cloning data differs from the source archive")
        pairs.append((raw, json.loads(trace), row))
    return pairs


def curriculum(model, groups, collectors, samples, seed):
    metrics = []
    for index, (group, collector) in enumerate(zip(groups, collectors)):
        before = collector.native_ticks
        rows, _, _ = evaluate(model, collector, samples, seed + index * (samples + 1))
        greedy = next(row for row in rows if row["mode"] == "greedy")
        counts = [sum(row["mode"] == "sampled" and row["landings"] >= stage for row in rows)
                  for stage in range(1, group.stage_count + 1)]
        depth = group.depth
        while depth < group.stage_count and greedy["landings"] >= depth and counts[depth - 1] >= .7 * samples:
            depth += 1
        group.set_depth(depth)
        metrics.append({"course": group.course_id, "depth": depth, "greedy": greedy["landings"],
                        "sampled_reaches": counts, "samples": samples,
                        "prefix_collection_ticks": collector.native_ticks - before})
    return metrics


class ConfigurableJointPPOPolicy(ActorCriticPolicy):
    def __init__(self, *args, residual_blocks, obstacle_branches, voxel_encoder=None, voxel_branches=1, **kwargs):
        self.residual_blocks = residual_blocks
        self.obstacle_branches = obstacle_branches
        self.voxel_encoder = voxel_encoder
        self.voxel_branches = voxel_branches
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        actor = self.mlp_extractor.policy_net
        if self.obstacle_branches:
            first = actor[0]
            actor[0] = ObstacleInput(first.in_features, first.out_features, self.obstacle_branches)
        if self.voxel_encoder:
            critic = self.mlp_extractor.value_net
            actor[0] = VoxelInput(self.voxel_encoder, actor[0].out_features, self.voxel_branches)
            critic[0] = VoxelInput("compact", critic[0].out_features)
        actor.extend(PolicyResidual(self.mlp_extractor.latent_dim_pi) for _ in range(self.residual_blocks))


def joint_ppo(source, env, args):
    """Initialize PPO with the exact joint actor and a fresh value network."""
    expanded = source.residual_blocks or source.obstacle_branches or source.voxel_encoder
    policy_type = ConfigurableJointPPOPolicy if expanded else "MlpPolicy"
    policy_kwargs = {"net_arch": [source.hidden_width, source.hidden_width]}
    if expanded:
        policy_kwargs["residual_blocks"] = source.residual_blocks
        policy_kwargs["obstacle_branches"] = source.obstacle_branches
        policy_kwargs["voxel_encoder"] = source.voxel_encoder
        policy_kwargs["voxel_branches"] = source.voxel_branches
    model = TimedPPO(policy_type, env, device="cpu", seed=args.seed, n_steps=getattr(args, "rollout_steps", 64),
                     batch_size=getattr(args, "batch_size", 256), n_epochs=4, gamma=.995,
                     gae_lambda=getattr(args, "gae_lambda", .95),
                     learning_rate=args.lr, ent_coef=args.entropy, clip_range=.10, target_kl=.012,
                     policy_kwargs=policy_kwargs,
                     rollout_buffer_class=NativeTickBuffer)
    policy = model.policy
    policy.mlp_extractor.policy_net.load_state_dict(source.network[:-1].state_dict())
    with torch.no_grad():
        policy.action_net.weight.copy_(source.network[-1].weight / source.temperature)
        policy.action_net.bias.copy_(source.network[-1].bias / source.temperature)
    return model


def export_joint(source, policy):
    actor = deepcopy(source)
    actor.temperature = 1.
    actor.network[:-1].load_state_dict(policy.mlp_extractor.policy_net.state_dict())
    actor.network[-1].load_state_dict(policy.action_net.state_dict())
    return actor


def joint_labels(actions, vocabulary):
    labels = {tuple(packet): i for i, packet in enumerate(vocabulary.tolist())}
    return torch.tensor([labels[tuple(packet)] for packet in actions.tolist()])


def joint_clone_update(policy, optimizer, obs, labels):
    policy.train()
    hidden = policy.mlp_extractor.forward_actor(policy.extract_features(obs))
    loss = torch.nn.functional.cross_entropy(policy.action_net(hidden), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def run(args):
    configure_runtime()
    config = json.loads((args.source / "config.json").read_bytes())
    layout = config["layout"]
    pairs = source_witnesses(config)
    raw_groups = {}
    for raw, _, _ in pairs:
        course = json.loads(raw)
        if len(course["route"]["targets"]) + 1 >= args.min_jumps:
            raw_groups.setdefault(course["id"], raw)
    if not raw_groups:
        raise ValueError("source training set has no multi-jump practice courses")
    if len(raw_groups) > args.max_groups:
        chosen = Random(args.seed).sample(sorted(raw_groups), args.max_groups)
        raw_groups = {name: raw_groups[name] for name in chosen}
    dev_courses = suite(args.dev_dir)
    if {geometry(raw) for _, raw in dev_courses} & {geometry(raw) for raw, _, _ in pairs}:
        raise ValueError("training layouts overlap with development")
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with ExitStack() as stack:
        snapshot, physics = stack.enter_context(physics_snapshot(source))
        resources = load_snapshot(Resources, snapshot)
        joint = JointPolicy.load(args.checkpoint) if args.checkpoint.suffix == ".pt" else None
        imitation = joint_clone_update if joint is not None else clone_update
        if args.aux_batches:
            obs, actions, demo_ticks = dataset(pairs, resources, layout, config["mirror"], args.out)
            if joint is not None:
                actions = joint_labels(actions, joint.actions)
        else:
            demo_ticks = 0
        groups, collectors = [], []
        for i, raw in enumerate(raw_groups.values()):
            archive = ArrivalArchive()
            groups.append(stack.enter_context(closing(batch_for(
                raw, args.slots_per_course, resources, layout, archive=archive,
                progress_weight=args.progress, crouch_penalty=.02, practice_probability=args.practice,
                reset_seed=args.seed + i * args.slots_per_course,
            ))))
            collectors.append(stack.enter_context(closing(batch_for(
                raw, 8, resources, layout, archive=archive, record=True,
            ))))
        vocabulary = joint.actions.cpu().numpy() if joint is not None else None
        env = stack.enter_context(closing(ParkourVecEnv(MixedStagedBatch(groups), action_vocabulary=vocabulary)))
        model = (joint_ppo(joint, env, args) if joint is not None
                 else TimedPPO.load(args.checkpoint, env=env, device="cpu"))
        model.learning_rate = args.lr
        model._setup_lr_schedule()
        model.ent_coef = args.entropy
        model.set_random_seed(args.seed)
        optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.aux_lr)
        rng = torch.Generator().manual_seed(args.seed)
        assessor = Evaluator(args.out, args.replays, args.label, dev_courses, resources, layout, 16)
        write_json(args.out / "config.json", {
            **{key: str(value) if isinstance(value, (Path, datetime)) else value for key, value in vars(args).items()},
            "physics": physics, "layout": layout, "training": config["training"],
            "development": [{"file": str(path), "sha256": digest(raw), "geometry_sha256": geometry(raw)}
                            for path, raw in dev_courses],
            "source_sha256": digest(args.checkpoint.read_bytes()), "mirror": config["mirror"],
            "demo_ticks": demo_ticks, "ppo_courses": list(raw_groups),
            "ppo_action_model": "joint" if joint is not None else "factorized",
        })
        best = last = None

        def checkpoint(window):
            nonlocal best, last
            path = args.out / f"window-{window:05}{args.checkpoint.suffix}"
            staging = path.with_name("." + path.name)
            actor = export_joint(joint, model.policy) if joint is not None else model
            actor.save(staging)
            staging.replace(path)
            seed = args.eval_seed + window * (args.samples + 1) * len(dev_courses)
            rows = assessor.run(actor, path, args.samples, seed, trained_ticks=env.batch.policy_ticks)
            practice = curriculum(actor, groups, collectors, args.arrival_samples, seed + 1000000)
            model.set_env(env, force_reset=True)
            score = suite_key(rows)
            last = {
                "checkpoint": str(path), "window": window, "seed": args.seed, "eval_seed": seed, "score": score,
                "policy_ticks": env.batch.policy_ticks, "prefix_ticks": env.batch.prefix_ticks,
                "native_ticks": env.batch.native_ticks, "demo_ticks": demo_ticks,
                "wall_seconds": perf_counter() - start, "curriculum": practice, "courses": rows,
            }
            log(args.out / "evaluations.jsonl", last)
            if best is None or score > tuple(best["score"]):
                best = last
                write_json(args.out / "best.json", best)
            print(json.dumps({"window": window, "score": score, "native_ticks": env.batch.native_ticks,
                              "depths": [group.depth for group in groups]}), flush=True)

        checkpoint(0)
        status = "budget complete"
        for window in range(1, args.windows + 1):
            metrics = model.learn_window(model.n_steps * env.num_envs, env, callback=RecordDurations())
            for _ in range(args.aux_batches):
                ids = torch.randint(len(obs), (256,), generator=rng)
                imitation(model.policy, optimizer, obs[ids], actions[ids])
            log(args.out / "updates.jsonl", {"window": window, "policy_ticks": env.batch.policy_ticks, **metrics})
            if (args.out / "stop.requested").exists():
                status = "stop requested"
            if args.deadline and datetime.now(timezone.utc) >= args.deadline:
                status = "wall deadline"
            if window % args.every == 0 or window == args.windows or status != "budget complete":
                checkpoint(window)
            if status != "budget complete":
                break
        write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


if __name__ == "__main__":
    run(args_for_run())
