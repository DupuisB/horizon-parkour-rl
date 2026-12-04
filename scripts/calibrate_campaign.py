"""Recheck trained actors and sampling temperatures on an immutable development bank."""

import argparse
from contextlib import ExitStack, closing
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from campaign_training import (LAYOUTS, LAYOUT_WIDTHS, assess, read_development, resources_for, runtime_provenance,
                               save_actor, status_at, parse_aware)
from horizon_parkour.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.reflection import fold_reflection
from multicourse_policy import batch_for, digest
from overnight_report import write_json
from staged_training import log, positive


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
                   "temperatures": args.temperatures, "dev_manifest_sha256": digest(manifest), "samples": args.samples,
                   "eval_seed": args.eval_seed, "slots": args.slots, "physics": physics, "runtime": runtime_provenance()})
        for index, path in enumerate(args.checkpoint):
            source = JointPolicy.load(path)
            if source.observation_width != LAYOUT_WIDTHS[args.layout]:
                raise ValueError(f"checkpoint does not use the requested observation layout: {path}")
            actor = fold_reflection(source) if args.reflect else source
            for temperature in args.temperatures:
                if status_at(args) != "budget complete":
                    break
                actor.temperature = temperature
                checkpoint = args.out / f"actor-{index:02}-t{temperature:.3f}.pt"
                save_actor(checkpoint, actor)
                result = {**assess(actor, checkpoint, count, None, dev, batches, args, start),
                          "source": str(path.resolve()), "source_sha256": checksums[str(path)],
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
    parser.add_argument("--temperatures", type=float, nargs="+", default=(.75, .9, 1., 1.15))
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--slots", type=positive, default=12)
    parser.add_argument("--eval-seed", type=positive, default=5738000)
    parser.add_argument("--deadline", type=parse_aware)
    args = parser.parse_args()
    if (any(not isfinite(value) or value <= 0 for value in args.temperatures)
            or len({f"{value:.3f}" for value in args.temperatures}) != len(args.temperatures)):
        parser.error("sampling temperatures must be positive, finite and distinct to three decimal places")
    run(args)


if __name__ == "__main__":
    main()
