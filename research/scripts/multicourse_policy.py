"""Train and evaluate one ordered-landing network across verified Horizon courses."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import floor
import os
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import numpy as np
import torch

from course_experiment import clone_update
from horizon_parkour import Resources, _native
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime
from horizon_parkour.research.route_policy import LAYOUTS, RoutePolicyBatch
from horizon_parkour.staged_ppo import make_model
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive, publish_ghost, rank


def digest(data):
    return sha256(data).hexdigest()


def replay_name(label, course, role):
    stem = f"{label}-{course}"
    name = f"{stem}-{role}"
    if len(name) <= 64:
        return name
    suffix = f"-{digest(name.encode())[:8]}-{role}"
    return stem[:64 - len(suffix)] + suffix


def geometry(raw):
    course = json.loads(raw)
    blocks = [tuple(block["position"][axis] for axis in "xyz") for block in course["blocks"]]
    shapes = []
    # Translations, quarter-turns, reflections and palette changes stay in the same split.
    for swap in (False, True):
        for sx in (-1, 1):
            for sz in (-1, 1):
                coordinates = [(sx * (z if swap else x), y, sz * (x if swap else z))
                               for x, y, z in blocks]
                origin = tuple(map(min, zip(*coordinates)))
                shapes.append(sorted(tuple(value - offset for value, offset in zip(pos, origin))
                                     for pos in coordinates))
    return digest(json.dumps(min(shapes)).encode())


def spawn_intersects_geometry(error):
    return isinstance(error, ValueError) and str(error) == "the standing player hitbox intersects course geometry"


def batch_for(raw, slots, resources, layout, *, record=False, **kwargs):
    course = json.loads(raw)
    cutoff = min(floor(course["spawn"]["position"][1]),
                 min(block["position"]["y"] for block in course["blocks"])) - 4
    return RoutePolicyBatch(raw.decode("utf-8"), slots, resources=resources, layout=layout,
                            variable_holds=False, fall_below_y=cutoff, hop_ticks=80, record=record,
                            **kwargs)


def mirror_course(raw):
    course = json.loads(raw)
    spawn = course["spawn"]
    spawn["position"][0] *= -1
    spawn["yaw"] = (-spawn["yaw"] + 180) % 360 - 180
    for block in course["blocks"]:
        block["position"]["x"] = -block["position"]["x"] - 1
    for target in course["route"]["targets"]:
        target["x"] = -target["x"] - 1
    goal = course["goal"]
    goal["min"]["x"], goal["max"]["x"] = -goal["max"]["x"] - 1, -goal["min"]["x"] - 1
    return json.dumps(course).encode()


def trace_data(raw, trace, resources, layout, *, mirror=False):
    """Read labels by rerunning action-v7 inputs through the real environment."""
    if trace["action_version"] != 7:
        raise ValueError("an Action v7 verification trace is required")
    frames = trace["frames"]
    excluded = trace.get("excluded_imitation_ticks", [])
    if (not isinstance(excluded, list)
            or any(type(tick) is not int or not 0 < tick < len(frames) for tick in excluded)
            or len(set(excluded)) != len(excluded)):
        raise ValueError("imitation exclusions must identify distinct recorded action ticks")
    excluded = set(excluded)
    observations, actions = [], []
    with closing(batch_for(raw, 1, resources, layout)) as batch:
        if trace["course"] != batch.course_id:
            raise ValueError("trace course and sidecar differ")
        batch.set_depth(batch.stage_count)
        obs, info = batch.reset(seed=trace.get("world_seed", 42))
        for i, frame in enumerate(frames):
            if i:
                action = [*frame["action"], int(frame["crouch"]), frame["heading"], 0]
                if mirror:
                    action[1] = (0, 2, 1)[action[1]]
                    action[5] = 6 - action[5]
                if i not in excluded:
                    observations.append(obs[0].copy())
                    actions.append(action)
                obs, _, _, _, info = batch.step(np.asarray([action]))
            if not mirror and (int(info["tick"][0]) != frame["tick"]
                               or not np.allclose(info["position"][0], frame["position"], atol=1e-9, rtol=0)
                               or float(info["yaw"][0]) != frame["yaw"]):
                raise ValueError(f"witness changed at tick {i}: {batch.course_id}")
            if info["status"][0] != "running":
                break
        if info["status"][0] != "success" or batch.passed[0] != batch.stage_count:
            if mirror:
                return None, batch.native_ticks
            raise ValueError(f"witness failed ordered completion: {batch.course_id}")
        if not actions:
            raise ValueError("witness retained no imitation labels")
        return (np.asarray(observations), np.asarray(actions)), batch.native_ticks


def witnesses(args):
    paths = list(args.trace)
    for directory in args.train_dir:
        for sidecar in sorted(directory.glob("*.course.json")):
            path = sidecar.with_name(sidecar.name.removesuffix(".course.json") + ".json")
            if path.is_file():
                paths.append(path)
    pairs = []
    for path in dict.fromkeys(path.resolve() for path in paths):
        sidecar = path.with_name(path.stem + ".course.json")
        trace = path.read_bytes()
        course = sidecar.read_bytes()
        pairs.append((course, json.loads(trace), {
            "trace": str(path), "trace_sha256": digest(trace),
            "course": str(sidecar), "course_sha256": digest(course),
            "geometry_sha256": geometry(course),
        }))
    if not pairs:
        raise ValueError("at least one verified training trajectory is required")
    return pairs


def suite(directory):
    courses = [(path, path.read_bytes()) for path in sorted(directory.glob("*.course.json"))]
    if not courses:
        raise ValueError(f"no course sidecars under {directory}")
    names = [json.loads(raw)["id"] for _, raw in courses]
    if len(names) != len(set(names)):
        raise ValueError("evaluation course IDs must be distinct")
    return courses


def dataset(pairs, resources, layout, mirror, out):
    observations, actions = [], []
    ticks = 0
    for raw, trace, metadata in pairs:
        for flip in range(1 + int(mirror)):
            data, applied = trace_data(mirror_course(raw) if flip else raw, trace,
                                       resources, layout, mirror=bool(flip))
            ticks += applied
            log(out / "demonstrations.jsonl", {**metadata, "mirrored": bool(flip),
                                               "verified": data is not None, "native_ticks": applied,
                                               "label_ticks": len(data[1]) if data is not None else 0,
                                               "excluded_imitation_ticks": trace.get("excluded_imitation_ticks", [])})
            if data is not None:
                observations.append(data[0])
                actions.append(data[1])
    return torch.from_numpy(np.concatenate(observations)), torch.from_numpy(np.concatenate(actions)), ticks


def training_data(args, pairs, resources):
    if args.short_fraction is None:
        obs, actions, ticks = dataset(pairs, resources, args.layout, args.mirror, args.out)
        return obs, actions, ticks, None
    short, long = [], []
    for pair in pairs:
        targets = json.loads(pair[0])["route"]["targets"]
        (short if len(targets) < 5 else long).append(pair)
    if not short or not long:
        raise ValueError("short-course weighting requires both short and long courses")
    first = dataset(short, resources, args.layout, args.mirror, args.out)
    second = dataset(long, resources, args.layout, args.mirror, args.out)
    return (torch.cat((first[0], second[0])), torch.cat((first[1], second[1])),
            first[2] + second[2], len(first[0]))


def epoch_batches(args, rng, total, short):
    if short is None:
        yield from torch.randperm(total, generator=rng).split(args.minibatch)
        return
    short_count = round(args.minibatch * args.short_fraction)
    long_count = args.minibatch - short_count
    for _ in range((total + args.minibatch - 1) // args.minibatch):
        first = torch.randint(short, (short_count,), generator=rng)
        second = torch.randint(short, total, (long_count,), generator=rng)
        yield torch.cat((first, second))


class Evaluator:
    def __init__(self, out, replays, label, courses, resources, layout, slots, *, stage_misses=False):
        self.out, self.replays, self.label = out, replays, label
        self.courses = courses
        self.resources, self.layout, self.slots = resources, layout, slots
        self.stage_misses = stage_misses
        self.records = {}

    def run(self, model, checkpoint, samples, seed, *, trained_ticks=0):
        results = []
        for i, (path, raw) in enumerate(self.courses):
            course = json.loads(raw)
            name = course["id"]
            local_seed = seed + i * (samples + 1)
            with closing(batch_for(raw, self.slots, self.resources, self.layout, record=True)) as batch:
                prior = self.records.setdefault(name, {"stage_misses": {}})
                greedy = None

                def publish(role, row, frames):
                    replay = replay_name(self.label, name, role)
                    publish_ghost(self.replays, replay, raw, course, row, frames, str(checkpoint), batch,
                                  trained_ticks=trained_ticks)
                    return replay

                def observe(row, frames):
                    nonlocal greedy
                    if row["mode"] == "greedy":
                        greedy = row
                        if "early" not in prior:
                            prior["early"] = publish("early", row, frames)
                    if row["status"] == "success" and "first_finish" not in prior:
                        prior["first_finish"] = publish("first-finish", row, frames)
                        log(self.out / "first-finishes.jsonl", {
                            "course": name, "ghost": prior["first_finish"], "checkpoint": str(checkpoint),
                            "eval_seed": local_seed, **row,
                        })
                    if rank(row) > prior.get("best_rank", (-1, 0, 0)):
                        prior["best_rank"] = rank(row)
                        prior["best"] = publish("best", row, frames)
                    if row["status"] != "success" and rank(row) > prior.get("miss_rank", (-1, 0, 0)):
                        prior["miss_rank"] = rank(row)
                        prior["miss"] = publish("miss", row, frames)
                    if self.stage_misses and row["status"] != "success":
                        stage = row["landings"] + 1
                        previous = prior["stage_misses"].get(stage)
                        if previous is None or rank(row) > previous["rank"]:
                            prior["stage_misses"][stage] = {"rank": rank(row),
                                                            "ghost": publish(f"miss-{stage:02}", row, frames)}

                rows, best, _ = evaluate(model, batch, samples, local_seed, on_episode=observe)
                sampled = [row for row in rows if row["mode"] == "sampled"]
                result = {
                    "course": name, "course_path": str(path), "course_sha256": digest(raw),
                    "checkpoint": str(checkpoint), "eval_seed": local_seed, "greedy_finish": greedy["status"] == "success",
                    "greedy_landings": greedy["landings"], "stages": batch.stage_count,
                    "sampled_finishes": sum(row["status"] == "success" for row in sampled),
                    "sampled_attempts": samples, "deepest": best["landings"], "eval_ticks": batch.native_ticks,
                    "reached": [sum(row["landings"] >= depth for row in sampled)
                                for depth in range(1, batch.stage_count + 1)],
                    "first_finish_ghost": prior.get("first_finish"), "best_ghost": prior["best"],
                    "miss_ghost": prior.get("miss"),
                    "stage_miss_ghosts": {stage: miss["ghost"] for stage, miss in prior["stage_misses"].items()},
                }
                for row in rows:
                    log(self.out / "episodes.jsonl", {"checkpoint": str(checkpoint), "course": name, **row})
                log(self.out / "course-evaluations.jsonl", result)
                results.append(result)
        return results


def suite_key(rows):
    return (sum(row["greedy_finish"] or row["sampled_finishes"] > 0 for row in rows),
            sum(row["greedy_finish"] for row in rows), sum(row["sampled_finishes"] for row in rows),
            sum(sum(row["reached"]) / (row["stages"] * row["sampled_attempts"]) for row in rows))


def create_model(args, env, obs, actions):
    if args.action_model == "factorized":
        model = (TimedPPO.load(args.checkpoint, env=env, device="cpu") if args.checkpoint
                 else make_model(env, args.seed))
        return model, model.policy, actions, clone_update, ".zip"
    torch.manual_seed(args.seed)
    vocabulary, labels = torch.unique(actions, dim=0, sorted=True, return_inverse=True)
    if args.checkpoint:
        model = JointPolicy.load(args.checkpoint)
        if not torch.equal(model.actions, vocabulary):
            raise ValueError("joint action vocabulary changed across continuation")
    else:
        model = JointPolicy(obs.shape[1], vocabulary)

    def update(policy, optimizer, states, targets):
        policy.train()
        loss = torch.nn.functional.cross_entropy(policy(states), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    return model, model, labels, update, ".pt"


def train(args, resources, provenance):
    courses = suite(args.dev_dir)
    pairs = witnesses(args)
    overlap = {geometry(raw) for _, raw in courses} & {geometry(raw) for raw, _, _ in pairs}
    if overlap:
        raise ValueError("an evaluation layout appears in the training set")
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    write_json(args.out / "config.json", {
        **provenance, **{key: str(value) if isinstance(value, (Path, datetime)) else value
                        for key, value in vars(args).items() if key not in ("trace", "train_dir")},
        "training": [meta for _, _, meta in pairs],
        "development": [{"file": str(path), "sha256": digest(raw), "geometry_sha256": geometry(raw)}
                        for path, raw in courses],
    })
    obs, actions, demo_ticks, short = training_data(args, pairs, resources)
    with closing(ParkourVecEnv(batch_for(pairs[0][0], 4, resources, args.layout))) as env:
        model, learner, targets, update, extension = create_model(args, env, obs, actions)
        optimizer = torch.optim.Adam(learner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        rng = torch.Generator().manual_seed(args.seed)
        assessor = Evaluator(args.out, args.replays, args.label, courses, resources, args.layout, args.slots)
        best = None
        last = None

        def checkpoint(epoch, loss):
            nonlocal best, last
            path = args.out / f"epoch-{epoch:05}{extension}"
            temporary = path.with_name("." + path.name)
            model.save(temporary)
            temporary.replace(path)
            seed = args.eval_seed + epoch * (args.samples + 1) * len(courses)
            evaluation = assessor.run(model, path, args.samples, seed)
            score = suite_key(evaluation)
            last = {"epoch": epoch, "checkpoint": str(path), "eval_seed": seed, "seed": args.seed,
                    "loss": loss, "demonstration_ticks": demo_ticks, "training_policy_ticks": 0,
                    "samples": len(obs), "wall_seconds": perf_counter() - start, "score": score,
                    "courses": evaluation}
            log(args.out / "evaluations.jsonl", last)
            if best is None or score > tuple(best["score"]):
                best = last
                write_json(args.out / "best.json", best)
            print(json.dumps({"epoch": epoch, "loss": loss, "score": score,
                              "landings": [row["deepest"] for row in evaluation]}), flush=True)

        checkpoint(0, None)
        status = "budget complete"
        for epoch in range(1, args.epochs + 1):
            losses = []
            for ids in epoch_batches(args, rng, len(obs), short):
                states = obs[ids]
                if args.velocity_noise:
                    jitter = torch.randn(states[:, :3].shape, generator=rng) * args.velocity_noise
                    states[:, :3] = (states[:, :3] + jitter).clamp(-1, 1)
                losses.append(update(learner, optimizer, states, targets[ids]))
            if (args.out / "stop.requested").exists():
                status = "stop requested"
            if args.deadline and datetime.now(timezone.utc) >= args.deadline:
                status = "wall deadline"
            if epoch % args.every == 0 or epoch == args.epochs or status != "budget complete":
                checkpoint(epoch, sum(losses) / len(losses))
            if status != "budget complete":
                break
        write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


def assess(args, resources, provenance):
    if args.expected_sha256 != digest(args.checkpoint.read_bytes()):
        raise ValueError("evaluated checkpoint differs from the frozen identity")
    courses = suite(args.suite)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        **provenance, "checkpoint": str(args.checkpoint), "checkpoint_sha256": args.expected_sha256,
        "layout": args.layout, "eval_seed": args.eval_seed, "samples": args.samples, "slots": args.slots,
        "courses": [{"file": str(path), "sha256": digest(raw)} for path, raw in courses],
        "practice_starts": 0, "training_updates": 0,
    })
    start = perf_counter()
    if args.checkpoint.suffix == ".pt":
        model = JointPolicy.load(args.checkpoint)
    else:
        model = TimedPPO.load(args.checkpoint, device="cpu")
    assessor = Evaluator(args.out, args.replays, args.label, courses, resources, args.layout, args.slots,
                          stage_misses=args.stage_misses)
    rows = assessor.run(model, args.checkpoint, args.samples, args.eval_seed)
    result = {"courses": rows, "score": suite_key(rows), "wall_seconds": perf_counter() - start}
    write_json(args.out / "summary.json", result)
    print(json.dumps(result), flush=True)


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--replays", type=Path, required=True)
    common.add_argument("--label", required=True)
    common.add_argument("--layout", choices=LAYOUTS, default="terrain")
    common.add_argument("--eval-seed", type=positive, required=True)
    common.add_argument("--samples", type=positive, default=24)
    common.add_argument("--slots", type=positive, default=16)
    training = sub.add_parser("train", parents=[common])
    training.add_argument("--train-dir", type=Path, action="append", default=[])
    training.add_argument("--trace", type=Path, action="append", default=[])
    training.add_argument("--dev-dir", type=Path, required=True)
    training.add_argument("--checkpoint", type=Path)
    training.add_argument("--seed", type=positive, required=True)
    training.add_argument("--epoch", dest="epochs", type=positive, default=800)
    training.add_argument("--every", type=positive, default=100)
    training.add_argument("--minibatch", type=positive, default=256)
    training.add_argument("--lr", type=float, default=0.002)
    training.add_argument("--weight-decay", type=float, default=0.)
    training.add_argument("--velocity-noise", type=float, default=0.,
                          help="standard deviation of training-only noise on observed egocentric velocity")
    training.add_argument("--action-model", choices=("factorized", "joint"), default="factorized")
    training.add_argument("--short-fraction", type=float, help="minibatch fraction from courses with at most five jumps")
    training.add_argument("--mirror", action="store_true")
    training.add_argument("--deadline", type=datetime.fromisoformat)
    final = sub.add_parser("evaluate", parents=[common])
    final.add_argument("--suite", type=Path, required=True)
    final.add_argument("--checkpoint", type=Path, required=True)
    final.add_argument("--expected-sha256", required=True)
    final.add_argument("--stage-misses", action="store_true")
    args = parser.parse_args()
    if not args.label or not args.label[0].isalnum() or not all(
            char.isascii() and (char.islower() or char.isdigit() or char in "-_") for char in args.label):
        parser.error("--label must start with a lowercase letter or digit and use Studio replay characters")
    if args.command == "train" and args.deadline and args.deadline.utcoffset() is None:
        parser.error("--deadline needs a timezone offset")
    if args.command == "train" and (args.lr <= 0 or args.weight_decay < 0):
        parser.error("learning rate must be positive and decay nonnegative")
    if args.command == "train" and not 0 <= args.velocity_noise <= .1:
        parser.error("velocity noise must be in [0, .1]")
    if args.command == "train" and args.short_fraction is not None and not 0 < args.short_fraction < 1:
        parser.error("short-course fraction must be strictly between zero and one")
    return args


def main():
    args = read_args()
    configure_runtime()
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(source) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)
    provenance = {
        "physics": physics, "native_sha256": digest(Path(_native.__file__).read_bytes()),
        "git_head": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
        "runner_sha256": digest(Path(__file__).read_bytes()),
    }
    (train if args.command == "train" else assess)(args, resources, provenance)


if __name__ == "__main__":
    main()
