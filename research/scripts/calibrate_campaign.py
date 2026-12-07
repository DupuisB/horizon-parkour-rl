"""Recheck trained actors and sampling temperatures on an immutable development bank."""

import argparse
from contextlib import ExitStack, closing
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

from campaign_training import (LAYOUTS, LAYOUT_WIDTHS, assess, read_development, resources_for, runtime_provenance,
                               save_actor, status_at, parse_aware)
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.research.reflection import fold_reflection
from multicourse_policy import batch_for, digest
from train_report import write_json
from staged_training import log, positive


@torch.no_grad()
def mean_actor(models, weights=None):
    first = models[0]
    shape = (first.observation_width, first.hidden_width, first.residual_blocks, first.obstacle_branches, first.temperature)
    if any((actor.observation_width, actor.hidden_width, actor.residual_blocks, actor.obstacle_branches, actor.temperature) != shape
           or not torch.equal(actor.actions, first.actions) for actor in models[1:]):
        raise ValueError("averaged actors require the same widths, temperature and action vocabulary")
    if weights is not None:
        if len(weights) != len(models) or any(not isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
            raise ValueError("weighted checkpoint averaging requires one nonnegative weight per actor and positive total mass")
        scale = max(weights)
        weights = [weight / scale for weight in weights]
    for parameters in zip(*(actor.parameters() for actor in models), strict=True):
        values = torch.stack(parameters)
        if weights is None:
            parameters[0].copy_(values.mean(dim=0))
        else:
            blend = values.new_tensor(weights)
            parameters[0].copy_(torch.tensordot(blend / blend.sum(), values, dims=1))
    return first


@torch.no_grad()
def fused_actor(models, weights=None, *, common_actions=False):
    """Export an exact weighted average of effective logits in one JointPolicy."""
    first = models[0]
    packets = [tuple(action) for action in first.actions.tolist()]
    mappings = []
    for source in models:
        positions = {tuple(action): i for i, action in enumerate(source.actions.tolist())}
        if source.observation_width != first.observation_width or len(positions) != len(source.actions):
            raise ValueError("logit fusion requires the same observation layout and unique action packets")
        mappings.append(positions)
    if common_actions:
        packets = [packet for packet in packets if all(packet in positions for positions in mappings)]
    elif any(set(positions) != set(packets) for positions in mappings):
        raise ValueError("logit fusion requires matching action vocabularies or explicit common actions")
    if len(packets) < 2:
        raise ValueError("logit fusion requires at least two shared action packets")
    orders = [[positions[packet] for packet in packets] for positions in mappings]
    if weights is None:
        weights = [1.] * len(models)
    if len(weights) != len(models) or any(not isfinite(value) or value < 0 for value in weights) or not any(weights):
        raise ValueError("logit fusion requires one nonnegative weight per actor and positive total mass")
    scale = max(weights)
    weights = [value / scale for value in weights]
    mass = sum(weights)
    fused = JointPolicy(first.observation_width, first.actions.new_tensor(packets), sum(model.hidden_width for model in models),
                        residual_blocks=max(model.residual_blocks for model in models),
                        obstacle_branches=sum(model.obstacle_branches for model in models))
    for parameter in fused.parameters():
        parameter.zero_()
    input_layer, hidden_layer, output_layer = fused.network[0], fused.network[2], fused.network[-1]
    row = branch_start = 0
    for source, order, weight in zip(models, orders, weights, strict=True):
        segment = slice(row, row + source.hidden_width)
        source_input, source_hidden, source_output = source.network[0], source.network[2], source.network[-1]
        input_layer.weight[segment].copy_(source_input.weight)
        input_layer.bias[segment].copy_(source_input.bias)
        hidden_layer.weight[segment, segment].copy_(source_hidden.weight)
        hidden_layer.bias[segment].copy_(source_hidden.bias)
        for index in range(source.obstacle_branches):
            original = source_input.branches[index]
            branch = input_layer.branches[branch_start + index]
            branch.depth.load_state_dict(original.depth.state_dict())
            branch.project.weight[segment].copy_(original.project.weight)
        for index in range(source.residual_blocks):
            original, block = source.network[4 + index], fused.network[4 + index]
            for old_layer, new_layer in ((original.expand, block.expand), (original.project, block.project)):
                new_layer.weight[segment, segment].copy_(old_layer.weight)
                new_layer.bias[segment].copy_(old_layer.bias)
        mixture = (weight / mass) / source.temperature
        output_layer.weight[:, segment].copy_(mixture * source_output.weight[order])
        output_layer.bias.add_(source_output.bias[order], alpha=mixture)
        row = segment.stop
        branch_start += source.obstacle_branches
    return fused.eval()


def run(args):
    manifest = args.dev.read_bytes()
    dev = read_development(args.dev, manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    configure_runtime()
    best = None
    count = 0
    start = perf_counter()
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        batches = [stack.enter_context(closing(batch_for(raw, args.slots, resources, args.layout))) for _, raw in dev]
        checksums = {str(path): digest(path.read_bytes()) for path in args.checkpoint}
        write_json(args.out / "config.json", {"checkpoints": checksums, "layout": args.layout, "reflect": args.reflect,
                   "mirror_weight": args.mirror_weight if args.reflect else None,
                   "average": args.average,
                   "fuse_logits": args.fuse_logits,
                   "common_actions": args.common_actions,
                   "average_weights": args.average_weight,
                   "temperatures": args.temperatures, "dev_manifest_sha256": digest(manifest), "samples": args.samples,
                   "eval_seed": args.eval_seed, "slots": args.slots, "physics": physics, "runtime": runtime_provenance()})
        banks = [args.checkpoint] if args.average or args.fuse_logits else [[path] for path in args.checkpoint]
        for index, paths in enumerate(banks):
            models = [JointPolicy.load(path) for path in paths]
            source = (fused_actor(models, args.average_weight, common_actions=args.common_actions)
                      if args.fuse_logits else mean_actor(models, args.average_weight))
            if source.observation_width != LAYOUT_WIDTHS[args.layout]:
                raise ValueError(f"checkpoint does not use the requested observation layout: {paths[0]}")
            actor = fold_reflection(source, args.mirror_weight) if args.reflect else source
            for temperature in args.temperatures:
                if status_at(args) != "budget complete":
                    break
                actor.temperature = temperature
                checkpoint = args.out / f"actor-{index:02}-t{temperature:.3f}.pt"
                save_actor(checkpoint, actor)
                result = {**assess(actor, checkpoint, count, None, dev, batches, args, start),
                          "sources": {str(path.resolve()): checksums[str(path)] for path in paths},
                          "reflect": args.reflect}
                count += 1
                log(args.out / "evaluations.jsonl", result)
                if best is None or result["score"] > best["score"]:
                    best = result
                    write_json(args.out / "best.json", best)
                keys = ("checkpoint", "temperature", "score", "family_scores", "wall_seconds")
                print(json.dumps({key: result[key] for key in keys}), flush=True)
            if status_at(args) != "budget complete":
                break
    write_json(args.out / "summary.json", {"trials": count, "best": best, "status": status_at(args)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reflect", action="store_true")
    parser.add_argument("--mirror-weight", type=float, default=.5, help="weight of reflected logits when folding")
    blend = parser.add_mutually_exclusive_group()
    blend.add_argument("--average", action="store_true", help="average weights from checkpoints in one training lineage")
    blend.add_argument("--fuse-logits", action="store_true", help="export the weighted mean of separately trained actor logits")
    parser.add_argument("--common-actions", action="store_true", help="fuse logits only over packets shared by all actors")
    parser.add_argument("--average-weight", "--weight", type=float, action="append",
                        help="relative contribution per checkpoint, in input order")
    parser.add_argument("--temperatures", type=float, nargs="+", default=(.75, .9, 1., 1.15))
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--slots", type=positive, default=12)
    parser.add_argument("--eval-seed", type=positive, default=5738000)
    parser.add_argument("--deadline", type=parse_aware)
    args = parser.parse_args()
    if (args.average or args.fuse_logits) and len(set(args.checkpoint)) < 2:
        parser.error("averaging or fusion requires at least two distinct input checkpoints")
    if args.common_actions and not args.fuse_logits:
        parser.error("--common-actions requires --fuse-logits")
    if args.average_weight is not None and (
            not (args.average or args.fuse_logits) or len(args.average_weight) != len(args.checkpoint)
            or any(not isfinite(weight) or weight < 0 for weight in args.average_weight)
            or not any(args.average_weight)):
        parser.error("provide one finite nonnegative averaging weight per checkpoint and positive total mass")
    if not isfinite(args.mirror_weight) or not 0 <= args.mirror_weight <= 1 or (
            not args.reflect and args.mirror_weight != .5):
        parser.error("mirror weights in [0, 1] require --reflect")
    if (any(not isfinite(value) or value <= 0 for value in args.temperatures)
            or len({f"{value:.3f}" for value in args.temperatures}) != len(args.temperatures)):
        parser.error("sampling temperatures must be positive, finite and distinct to three decimal places")
    run(args)


if __name__ == "__main__":
    main()
