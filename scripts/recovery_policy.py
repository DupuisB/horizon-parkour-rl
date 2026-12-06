"""Warm-start a fixed-course policy on verified perturbed-spawn demonstrations."""

import argparse
from datetime import datetime, timezone
import json
from math import ceil
import os
from pathlib import Path
from time import perf_counter

import torch

from course_experiment import clone_update
from horizon_parkour import Resources
from horizon_parkour.ppo import TimedPPO, configure_runtime
from multicourse_policy import dataset, digest
from overnight_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from spawn_stress import POSES, evaluate_poses
from staged_training import PROJECT, log, positive


def pair(path):
    sidecar = path.with_name(path.stem + ".course.json")
    raw = sidecar.read_bytes()
    replay = path.read_bytes()
    return raw, json.loads(replay), {"trace": str(path), "trace_sha256": digest(replay),
                                     "course": str(sidecar), "course_sha256": digest(raw)}


def run(args):
    configure_runtime()
    config = json.loads((args.source / "config.json").read_bytes())
    raw = (args.source / "course.json").read_bytes()
    course = json.loads(raw)
    anchor = pair(args.anchor)
    if anchor[0] != raw:
        raise ValueError("the anchor demonstration must use the frozen baseline course")
    baseline_geometry = {key: value for key, value in course.items() if key != "spawn"}
    training = []
    tested = set(POSES)
    for sidecar in sorted(args.recovery_dir.glob("*.course.json")):
        variant = json.loads(sidecar.read_bytes())
        if variant["id"] != course["id"]:
            continue
        replay = sidecar.with_name(sidecar.name.removesuffix(".course.json") + ".json")
        if not replay.is_file():
            continue
        training_pair = pair(replay)
        base_pose, pose = course["spawn"], variant["spawn"]
        dx, _, dz = [b - a for a, b in zip(base_pose["position"], pose["position"])]
        turn = (pose["yaw"] - base_pose["yaw"] + 180.) % 360. - 180.
        offset = tuple(round(value, 7) for value in (dx, dz, turn))
        if offset in tested:
            raise ValueError(f"training pose duplicates a stress-test pose: {replay}")
        if {key: value for key, value in variant.items() if key != "spawn"} != baseline_geometry:
            raise ValueError(f"training variant changed the frozen geometry: {replay}")
        training.append(training_pair)
    if not training:
        raise ValueError("no completed recovery demonstration pairs")
    interior = []
    if args.interior_dir:
        for sidecar in sorted(args.interior_dir.glob("*.course.json")):
            variant = sidecar.read_bytes()
            if json.loads(variant)["id"] != course["id"]:
                continue
            if variant != raw:
                raise ValueError(f"interior witness changed the frozen course: {sidecar}")
            replay = sidecar.with_name(sidecar.name.removesuffix(".course.json") + ".json")
            interior.append(pair(replay))
        if not interior:
            raise ValueError("no interior witnesses for this course")

    shared = {key: config[key] for key in ("hop_ticks", "fall_below_y", "variable_holds",
                                          "progress_weight", "crouch_penalty", "reset_seed")}
    resources_root = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(resources_root) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    checkpoint = args.source / args.checkpoint
    write_json(args.out / "config.json", {
        **{key: str(value) if isinstance(value, (Path, datetime)) else value for key, value in vars(args).items()},
        "source_sha256": digest(checkpoint.read_bytes()), "physics": physics,
        "course": course["id"], "course_sha256": digest(raw),
        "anchor_witness": anchor[2], "training": [row[2] for row in training], "settings": shared,
        "interior_training": [row[2] for row in interior],
    })
    fixed_states, fixed_actions, fixed_ticks = dataset([anchor], resources, "staged", False, args.out)
    states, actions, recovery_ticks = dataset(training, resources, "staged", False, args.out)
    interior_ticks = 0
    if interior:
        inner_states, inner_actions, interior_ticks = dataset(interior, resources, "staged", False, args.out)
    model = TimedPPO.load(checkpoint, device="cpu")
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed)
    best = last = None

    def assess(epoch, loss):
        nonlocal best, last
        saved = args.out / f"epoch-{epoch:04}.zip"
        temp = saved.with_name("." + saved.name)
        model.save(temp)
        temp.replace(saved)
        out = args.out / f"stress-{epoch:04}"
        out.mkdir()
        result = evaluate_poses(model, course, shared, resources, POSES, args.samples, args.eval_seed,
                                out, args.replays, f"{args.label}-e{epoch:04}", str(saved),
                                ghosts="representative")
        anchor_result = result["canonical"]
        score = (anchor_result["greedy"]["status"] == "success"
                 and anchor_result["sampled_finishes"] >= .9 * args.samples,
                 result["disturbed_finishes"], result["greedy_finishes"],
                 anchor_result["sampled_finishes"])
        last = {**result, "epoch": epoch, "checkpoint": str(saved), "seed": args.seed,
                "eval_seed": args.eval_seed, "loss": loss,
                "demonstration_ticks": fixed_ticks + recovery_ticks + interior_ticks,
                "seconds": perf_counter() - start, "score": score}
        log(args.out / "evaluations.jsonl", last)
        if best is None or score > tuple(best["score"]):
            best = last
            write_json(args.out / "best.json", best)
        print(json.dumps({"epoch": epoch, "score": score, "loss": loss,
                          "disturbed_attempts": result["disturbed_attempts"]}), flush=True)

    assess(0, None)
    status = "budget complete"
    fixed_count = round(256 * args.anchor_fraction)
    interior_count = round((256 - fixed_count) * args.interior_fraction) if interior else 0
    pose_count = 256 - fixed_count - interior_count
    if not pose_count:
        raise ValueError("at least one minibatch slot must be allocated to disturbed spawns")
    for epoch in range(1, args.epochs + 1):
        total = 0.
        updates = ceil(len(states) / pose_count)
        for _ in range(updates):
            train_ids = torch.randint(len(states), (pose_count,), generator=rng)
            anchor_ids = torch.randint(len(fixed_states), (fixed_count,), generator=rng)
            x = [states[train_ids], fixed_states[anchor_ids]]
            y = [actions[train_ids], fixed_actions[anchor_ids]]
            if interior_count:
                inner_ids = torch.randint(len(inner_states), (interior_count,), generator=rng)
                x.append(inner_states[inner_ids])
                y.append(inner_actions[inner_ids])
            total += clone_update(model.policy, optimizer, torch.cat(x), torch.cat(y))
        if (args.out / "stop.requested").exists():
            status = "stop requested"
        if args.deadline and datetime.now(timezone.utc) >= args.deadline:
            status = "wall deadline"
        if epoch % args.every == 0 or epoch == args.epochs or status != "budget complete":
            assess(epoch, total / updates)
        if status != "budget complete":
            break
    write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", default="eval-007.zip")
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--recovery-dir", type=Path, required=True)
    parser.add_argument("--interior-dir", type=Path)
    parser.add_argument("--interior-fraction", type=float, default=.30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--eval-seed", type=positive, required=True)
    parser.add_argument("--epochs", type=positive, default=300)
    parser.add_argument("--every", type=positive, default=50)
    parser.add_argument("--samples", type=positive, default=12)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--anchor-fraction", type=float, default=.25)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    if not 0 <= args.anchor_fraction < .99 or args.lr <= 0:
        parser.error("invalid learning rate or anchor fraction")
    if not 0 <= args.interior_fraction < .85:
        parser.error("the interior fraction must be in [0, .85)")
    if args.deadline and args.deadline.utcoffset() is None:
        parser.error("--deadline needs an offset")
    run(args)


if __name__ == "__main__":
    main()
