"""Evaluate a frozen staged policy over a deterministic bank of spawn poses."""

import argparse
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

from horizon_parkour import Resources
from horizon_parkour.ppo import TimedPPO, configure_runtime
from horizon_parkour.staged import StagedBatch
from overnight_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive, publish_ghost


POSES = [(0., 0., 0.)] + [
    (dx, dz, yaw) for dx, dz, yaw in product((-.22, 0., .22), (-.16, 0., .16), (-15., 0., 15.))
    if (dx, dz, yaw) != (0., 0., 0.)
] + [(0., 0., yaw) for yaw in (-30., -7., 7., 30.)]


def run(args):
    configure_runtime()
    base = json.loads((args.run / "course.json").read_bytes())
    settings = json.loads((args.run / "config.json").read_bytes())
    checkpoint = args.run / args.checkpoint
    model = TimedPPO.load(checkpoint, device="cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    label = args.label or base["id"]
    root = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(root) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)
    shared = {key: settings[key] for key in ("hop_ticks", "fall_below_y", "variable_holds",
                                            "progress_weight", "crouch_penalty", "reset_seed")}
    write_json(args.out / "config.json", {
        "course": base["id"], "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "source": settings, "physics": physics, "poses": POSES, "sampled_per_pose": args.samples,
        "seed": args.seed,
    })
    results = []
    start = perf_counter()
    for index, (dx, dz, turn) in enumerate(POSES):
        if (args.out / "stop.requested").exists():
            break
        course = json.loads(json.dumps(base))
        course["spawn"]["position"][0] += dx
        course["spawn"]["position"][2] += dz
        course["spawn"]["yaw"] = (course["spawn"]["yaw"] + turn + 180) % 360 - 180
        definition = json.dumps(course, indent=2) + "\n"
        seed = args.seed + index * (args.samples + 1)
        with closing(StagedBatch(definition, min(args.samples, 16), record=True,
                                 resources=resources, **shared)) as batch:
            greedy = None

            def observe(row, frames):
                nonlocal greedy
                if row["mode"] == "greedy":
                    greedy = row, frames

            rows, best, frames = evaluate(model, batch, args.samples, seed, on_episode=observe)
            assert greedy is not None
            samples = [row for row in rows if row["mode"] == "sampled"]
            reaches = [sum(row["landings"] >= depth for row in samples)
                       for depth in range(1, batch.stage_count + 1)]
            result = {
                "pose": index, "offset": [dx, dz, turn], "seed": seed, "greedy": greedy[0],
                "sampled_finishes": sum(row["status"] == "success" for row in samples),
                "sampled_attempts": args.samples, "sampled_reaches": reaches,
                "eval_ticks": batch.native_ticks, "wall_seconds": perf_counter() - start,
            }
            for row in rows:
                log(args.out / "episodes.jsonl", {"pose": index, **row})
            log(args.out / "poses.jsonl", result)
            results.append(result)
            for role, row, recording in (("greedy", *greedy), ("best", best, frames)):
                if role == "best" and row == greedy[0]:
                    continue
                publish_ghost(args.replays, f"{label}-p{index:02}-{role}", definition.encode(),
                              course, row, recording, str(checkpoint), batch, trained_ticks=0)
            print(json.dumps({"pose": index, "offset": [dx, dz, turn], "greedy": greedy[0]["landings"],
                              "sampled": result["sampled_finishes"], "reaches": reaches}), flush=True)
    write_json(args.out / "summary.json", {
        "course": base["id"], "poses": len(results), "greedy_finishes": sum(
            row["greedy"]["status"] == "success" for row in results),
        "sampled_finishes": sum(row["sampled_finishes"] for row in results),
        "sampled_attempts": sum(row["sampled_attempts"] for row in results),
        "eval_ticks": sum(row["eval_ticks"] for row in results), "seconds": perf_counter() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="eval-007.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--label")
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--samples", type=positive, default=12)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
