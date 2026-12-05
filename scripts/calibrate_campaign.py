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
from horizon_parkour.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.reflection import fold_reflection
from multicourse_policy import batch_for, digest
from overnight_report import write_json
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
                   "average_weights": args.average_weight,
                   "temperatures": args.temperatures, "dev_manifest_sha256": digest(manifest), "samples": args.samples,
                   "eval_seed": args.eval_seed, "slots": args.slots, "physics": physics, "runtime": runtime_provenance()})
        banks = [args.checkpoint] if args.average else [[path] for path in args.checkpoint]
        for index, paths in enumerate(banks):
            source = mean_actor([JointPolicy.load(path) for path in paths], args.average_weight)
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
    parser.add_argument("--average", action="store_true", help="average weights from checkpoints in one training lineage")
    parser.add_argument("--average-weight", type=float, action="append",
                        help="relative contribution per checkpoint, in input order")
    parser.add_argument("--temperatures", type=float, nargs="+", default=(.75, .9, 1., 1.15))
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--slots", type=positive, default=12)
    parser.add_argument("--eval-seed", type=positive, default=5738000)
    parser.add_argument("--deadline", type=parse_aware)
    args = parser.parse_args()
    if (args.average and len(set(args.checkpoint)) < 2):
        parser.error("weight averaging requires at least two distinct input checkpoints")
    if args.average_weight is not None and (
            not args.average or len(args.average_weight) != len(args.checkpoint)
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
