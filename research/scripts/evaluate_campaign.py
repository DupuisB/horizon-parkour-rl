"""Evaluate frozen joint actors from original course spawns and a seeded pose bank."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import re
from subprocess import check_output
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from best_recording import geometry_hash
from campaign_diagnostics import failure_diagnostics
from campaign_exposure import check_exposure_row, exposure_path
from campaign_regressions import check_benchmark_view
from horizon_parkour import Resources, _native
from horizon_parkour import staged
from horizon_parkour.research import joint_policy, route_policy, voxel_observation
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.research.route_policy import LAYOUTS
from multicourse_policy import batch_for, digest, geometry, replay_name, spawn_intersects_geometry
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive, publish_ghost, rank


ROLES = {"candidate", "matched_baseline", "historical"}
TOKEN = re.compile(r"[a-z0-9][a-z0-9_-]*")
HASH = re.compile(r"[0-9a-f]{64}")
MODES = ("greedy", "sampled")


def file_digest(path):
    return digest(path.read_bytes())


def timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("timestamps must include a timezone offset")
    return stamp


def verify_freeze(path, expected_freeze_sha256, opened, checkpoint, layout, checkpoint_sha256):
    """Check all three frozen actors before opening frozen evaluation courses."""
    raw = path.read_bytes()
    freeze_sha256 = digest(raw)
    if freeze_sha256 != expected_freeze_sha256:
        raise ValueError("freeze differs from the freeze bound to the final suite")
    freeze = json.loads(raw)
    if opened <= timestamp(freeze["frozen_utc"]):
        raise ValueError("final suite must be created after the checkpoints are frozen")
    rows = freeze["checkpoints"]
    if (len(rows) != len(ROLES) or {row["role"] for row in rows} != ROLES
            or len({row["sha256"] for row in rows}) != len(ROLES)):
        raise ValueError("freeze must list distinct candidate, matched baseline and historical actors")
    selected = None
    for row in rows:
        frozen = (path.parent / row["path"]).resolve(strict=True)
        if row["layout"] not in LAYOUTS or file_digest(frozen) != row["sha256"]:
            raise ValueError(f"frozen checkpoint identity differs for {row['role']}")
        if frozen == checkpoint and row["layout"] == layout and row["sha256"] == checkpoint_sha256:
            selected = row["role"]
    if selected is None:
        raise ValueError("requested checkpoint path, hash or layout differs from the freeze")
    return {"path": str(path), "sha256": freeze_sha256, "frozen_utc": freeze["frozen_utc"], "role": selected}


def read_suite(path, checkpoint, layout, checkpoint_sha256, freeze_path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    split = manifest["split"]
    if manifest["schema"] != 1 or split not in ("training", "development", "final", "regression"):
        raise ValueError("expected a schema-1 training, development, final, or regression suite")
    freeze = None
    if split in ("final", "regression"):
        if freeze_path is None:
            raise ValueError(f"the {split} suite requires --freeze before courses can be opened")
        freeze_sha256 = manifest.get("freeze_sha256", "")
        if not HASH.fullmatch(freeze_sha256):
            raise ValueError(f"the {split} suite must record the exact checkpoint freeze SHA-256")
        freeze = verify_freeze(freeze_path, freeze_sha256, timestamp(manifest["created_utc"]), checkpoint,
                               layout, checkpoint_sha256)
    if split == "regression":
        check_benchmark_view(path, manifest)
    exposure = split in ("training", "development")
    if exposure:
        exposure_path(path)
    if not manifest["courses"]:
        raise ValueError("course suite is empty")

    courses = []
    for row in manifest["courses"]:
        if exposure:
            check_exposure_row(row)
        if not HASH.fullmatch(row["course_sha256"]):
            raise ValueError("expected a SHA-256 for each course")
        course_path = path.parent / row["path"]
        course_path = exposure_path(course_path) if exposure else course_path.resolve(strict=True)
        course_raw = course_path.read_bytes()
        if digest(course_raw) != row["course_sha256"]:
            raise ValueError(f"course hash differs from manifest: {course_path}")
        course = json.loads(course_raw)
        course_id = course["id"]
        stages = len(course["route"]["targets"]) + 1
        shape = geometry(course_raw)
        family, difficulty = row["family"], row["difficulty"]
        tags, template = row.get("tags", []), row.get("source_template")
        challenges = row.get("challenge_jumps", [])
        if "challenge_jumps" not in row and "challenge_jump" in row:
            challenges = [{"family": family, "jump": row["challenge_jump"]}]
        challenge_keys = {(step["family"], step["jump"]) for step in challenges}
        if (not TOKEN.fullmatch(course_id) or not family or not difficulty or not isinstance(tags, list)
                or not all(isinstance(label, str) and label for label in [family, difficulty, *tags])
                or (template is not None and (not isinstance(template, str) or not template))
                or len(challenge_keys) != len(challenges)
                or any(not TOKEN.fullmatch(kind) or type(jump) is not int or not 1 <= jump <= stages
                       for kind, jump in challenge_keys)
                or row.get("id", course_id) != course_id or row.get("jump_count", stages) != stages
                or row.get("canonical_geometry_sha256", shape) != shape
                or ("geometry_sha256" in row and row["geometry_sha256"] != geometry_hash(course))):
            raise ValueError(f"invalid course metadata: {course_path}")
        courses.append(({"course": course_id, "path": str(course_path), "family": family,
                         "difficulty": difficulty, "tags": sorted(set(tags)), "source_template": template,
                         "stages": stages, "challenge_jumps": challenges, "course_sha256": row["course_sha256"],
                         "canonical_geometry_sha256": shape}, course_raw))
    for key in ("course", "canonical_geometry_sha256"):
        if len({row[key] for row, _ in courses}) != len(courses):
            raise ValueError(f"duplicate {key} in {split} suite")
    metadata = {"path": str(path), "sha256": digest(raw), "split": split,
                "created_utc": manifest.get("created_utc"), "freeze": freeze}
    if split == "regression":
        metadata["benchmark"] = manifest["benchmark"]
    return metadata, sorted(courses, key=lambda pair: pair[0]["course"])


def derived_seed(seed, identity, pose):
    # Keep world seeds in the supported nonnegative range with room for slot offsets.
    return int(digest(f"{seed}/{identity}/{pose}".encode())[:15], 16)


def pose_bank(seed, course_hash, count, position_radius, yaw_radius):
    """Use area-uniform points in a ground-plane disk plus independent yaw offsets."""
    rng = np.random.Generator(np.random.PCG64(derived_seed(seed, course_hash, "pose-bank")))
    area, heading, rotation = rng.random((count, 3)).T
    radii = position_radius * np.sqrt(area)
    angles = 2 * np.pi * heading
    offsets = zip(radii * np.cos(angles), radii * np.sin(angles), yaw_radius * (2 * rotation - 1))
    return [(0., 0., 0.)] + [tuple(map(float, pose)) for pose in offsets]


def at_pose(raw, pose):
    if pose == (0., 0., 0.):
        return raw
    course = json.loads(raw)
    dx, dz, dyaw = pose
    course["spawn"]["position"][0] += dx
    course["spawn"]["position"][2] += dz
    course["spawn"]["yaw"] = (course["spawn"]["yaw"] + dyaw + 180) % 360 - 180
    return (json.dumps(course, indent=2, allow_nan=False) + "\n").encode()


def metrics(rows, stages):
    result = {}
    for mode in MODES:
        attempts = [row for row in rows if row["mode"] == mode]
        n = len(attempts)
        finishes = sum(row["status"] == "success" for row in attempts)
        reaches = [sum(row["landings"] >= jump for row in attempts) for jump in range(1, stages + 1)]
        result[mode] = {
            "attempts": n, "finishes": finishes, "finish_rate": finishes / n if n else None,
            "max_landings": max((row["landings"] for row in attempts), default=None),
            "mean_progress": sum(reaches) / (stages * n) if n else None,
            "survival": [{"jump": jump, "entered": entered, "landed": landed,
                          "conditional_rate": landed / entered if entered else None,
                          "survival_rate": landed / n if n else None}
                         for jump, (entered, landed) in enumerate(zip([n, *reaches], reaches), 1)],
            "failures": dict(Counter(row["failure"]["category"] for row in attempts if row["failure"])),
        }
    return result


def pool(courses):
    groups = {"all": {"all": courses}}
    for key in ("family", "difficulty", "stages", "tags", "source_template"):
        groups[key] = defaultdict(list)
        for course in courses:
            if course.get(key) is None:
                continue
            values = course[key] if key == "tags" else [str(course[key])]
            for value in values:
                groups[key][value].append(course)

    def aggregate(members, source, mode):
        scores = [member[source][mode] for member in members if member[source][mode]["attempts"]]
        n = sum(score["attempts"] for score in scores)
        finishes = sum(score["finishes"] for score in scores)
        failures = Counter()
        for score in scores:
            failures.update(score["failures"])
        return {
            "attempts": n, "finishes": finishes, "finish_rate": finishes / n if n else None,
            "courses_with_finish": sum(score["finishes"] > 0 for score in scores),
            "mean_course_progress": sum(score["mean_progress"] for score in scores) / len(scores) if scores else None,
            "failures": dict(failures),
        }

    return {key: {value: {"courses": len(members), **{
        source: {mode: aggregate(members, source, mode) for mode in MODES}
        for source in ("canonical", "offset")}}
        for value, members in sorted(group.items())} for key, group in groups.items()}


def challenge_survival(courses):
    """Aggregate native landing transitions at the declared obstacle sites."""
    sites = defaultdict(list)
    for course in courses:
        for challenge in course.get("challenge_jumps", ()):
            sites[challenge["family"]].append((course, challenge["jump"] - 1))

    def aggregate(members, source, mode):
        survival = [course[source][mode]["survival"][index] for course, index in members]
        entered = sum(row["entered"] for row in survival)
        landed = sum(row["landed"] for row in survival)
        return {"entered": entered, "landed": landed, "conditional_rate": landed / entered if entered else None}

    return {family: {"sites": len(members), **{
        source: {mode: aggregate(members, source, mode) for mode in MODES}
        for source in ("canonical", "offset")}}
        for family, members in sorted(sites.items())}


def verify_ghost(batch, trace):
    """Reapply exported Action v7 controls in a fresh native slot."""
    batch.set_depth(batch.stage_count)
    batch.reset(seed=trace["world_seed"])
    for index, frame in enumerate(trace["frames"]):
        if index:
            action = np.asarray([[*frame["action"], int(frame["crouch"]), frame["heading"], 0]])
            batch.step(action)
        actual = batch.frames[0][-1]
        for field in ("tick", "status", "yaw", "grounded", "jumped", "reward_components"):
            if actual[field] != frame[field]:
                raise ValueError(f"native ghost diverged at tick {index} ({field})")
        actual_landing = actual["landed_on"]
        if (list(actual_landing) if actual_landing is not None else None) != frame["landed_on"]:
            raise ValueError(f"native ghost diverged at tick {index} (landed_on)")
        for field in ("position", "velocity"):
            np.testing.assert_allclose(actual[field], frame[field], atol=1e-10, rtol=0,
                                       err_msg=f"native ghost diverged at tick {index} ({field})")
    if batch.practice_starts or batch.prefix_ticks:
        raise ValueError("ghost verification used a practice start")
    return len(trace["frames"]) - 1


def evaluate_course(model, checkpoint, entry, raw, resources, args):
    proposals = max(32, 8 * args.offsets) if args.offsets else 0
    poses = pose_bank(args.seed, entry["course_sha256"], proposals, args.position_radius, args.yaw_radius)
    stages, name = entry["stages"], entry["course"]
    ghosts, poses_result, offset_rows, rejected = [], [], [], []
    selected_offsets = {}
    canonical = None
    total_ticks = 0

    def install(variant, records, ticks):
        if not records:
            return
        course = json.loads(variant)
        root = args.out / "ghosts"
        recording = SimpleNamespace(native_ticks=ticks, stage_count=stages)
        with closing(batch_for(variant, 1, resources, "staged", record=True)) as validation:
            for role, (row, frames) in sorted(records.items()):
                stem = replay_name(args.label, name, role)
                publish_ghost(root, stem, variant, course, row, frames, str(checkpoint), recording, trained_ticks=0)
                trace = root / f"{stem}.json"
                sidecar = root / f"{stem}.course.json"
                if sidecar.read_bytes() != variant:
                    raise ValueError(f"native ghost course differs from its evaluated pose: {stem}")
                applied = verify_ghost(validation, json.loads(trace.read_bytes()))
                ghosts.append({"role": role, "pose": row["pose"], "mode": row["mode"], "index": row["index"],
                               "status": row["status"], "landings": row["landings"], "verified_ticks": applied,
                               "trace": trace.relative_to(args.out).as_posix(), "trace_sha256": file_digest(trace),
                               "course": sidecar.relative_to(args.out).as_posix(), "course_sha256": digest(variant)})

    for index, offset in enumerate(poses):
        if len(poses_result) == args.offsets + 1:
            break
        variant = at_pose(raw, offset)
        local_seed = derived_seed(args.seed, entry["course_sha256"], index)
        count = args.offset_samples if index else args.samples
        selected = {}

        def observe(row, frames):
            success = row["status"] == "success"
            if success != (row["landings"] == stages):
                raise ValueError("native status and ordered landing count disagree")
            row.update(pose=index, course=name, pose_seed=local_seed,
                       failure=None if success else failure_diagnostics(course, frames, row["landings"]))
            if args.ghosts == "none":
                return
            if index:
                keep = ("offset-finish",) if success else ("offset-miss",)
            elif success:
                keep = ("best", "first-finish")
            else:
                keep = ("best", f"miss-{row['landings'] + 1:02}")
            if row["mode"] == "greedy" and not index:
                keep += ("greedy",)
            for role in keep:
                choice = (row["mode"] == "greedy", -row["index"]) if role == "first-finish" else (
                    *rank(row), row["mode"] == "greedy", -row["index"])
                if role not in selected or choice > selected[role][0]:
                    selected[role] = choice, (row, frames)

        course = json.loads(variant)
        try:
            batch = batch_for(variant, min(args.slots, count), resources, args.layout, record=True)
        except ValueError as error:
            if not index or not spawn_intersects_geometry(error):
                raise
            rejected.append({"pose": index, "offset": offset, "spawn": course["spawn"],
                             "pose_seed": local_seed, "reason": str(error)})
            continue
        with closing(batch):
            rows, _, _ = evaluate(model, batch, count, local_seed, on_episode=observe)
            if batch.practice_starts or batch.prefix_ticks or batch.archive is not None:
                raise ValueError("evaluation used a practice start")
            if len(rows) != count + 1 or sum(row["ticks"] for row in rows) != batch.native_ticks:
                raise ValueError("evaluation attempt and tick counts disagree")
            for mode, expected in (("greedy", 1), ("sampled", count)):
                attempts = sorted((row["index"], row["world_seed"]) for row in rows if row["mode"] == mode)
                if attempts != [(i, local_seed + i) for i in range(expected)]:
                    raise ValueError(f"{mode} attempt seeds do not match the evaluation plan")
            total_ticks += batch.native_ticks
            for row in sorted(rows, key=lambda row: (row["mode"], row["index"])):
                log(args.out / "episodes.jsonl", row)
            scores = metrics(rows, stages)
            poses_result.append({"pose": index, "offset": offset, "spawn": course["spawn"],
                                 "course_sha256": digest(variant), "seed": local_seed, "native_ticks": batch.native_ticks,
                                 **scores})
            if index:
                offset_rows.extend(rows)
                for role, (choice, item) in selected.items():
                    if role not in selected_offsets or choice > selected_offsets[role][0]:
                        selected_offsets[role] = choice, variant, item, batch.native_ticks
            else:
                canonical = scores
                install(variant, {role: item for role, (_, item) in selected.items()}, batch.native_ticks)

    if len(poses_result) != args.offsets + 1:
        raise ValueError(f"{name}: only {len(poses_result) - 1} of {args.offsets} requested offset poses were valid")
    for role, (_, variant, item, ticks) in selected_offsets.items():
        install(variant, {role: item}, ticks)
    return {**entry, "canonical": canonical, "offset": metrics(offset_rows, stages), "poses": poses_result,
            "rejected_offsets": rejected, "ghosts": ghosts, "native_ticks": total_ticks}


def evaluate_suite(model, checkpoint, courses, resources, args):
    started = perf_counter()
    results = []
    for entry, raw in courses:
        result = evaluate_course(model, checkpoint, entry, raw, resources, args)
        results.append(result)
        log(args.out / "courses.jsonl", result)
        print(json.dumps({"course": result["course"], "native_ticks": result["native_ticks"],
                          "canonical_sampled_finishes": result["canonical"]["sampled"]["finishes"],
                          "offset_sampled_finishes": result["offset"]["sampled"]["finishes"]}), flush=True)
    return {"schema": 1, "courses": results, "groups": pool(results), "challenge_survival": challenge_survival(results),
            "native_ticks": sum(row["native_ticks"] for row in results),
            "rejected_offsets": sum(len(row["rejected_offsets"]) for row in results),
            "ghosts_verified": sum(len(row["ghosts"]) for row in results), "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="geometry-only suite.json from course generation")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--freeze", type=Path, help="actor identities and timestamp for final and regression suites")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="campaign")
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--samples", type=positive, default=64, help="sampled attempts at each original course spawn")
    parser.add_argument("--slots", type=positive, default=16, help="batch slots, held fixed when comparing actors")
    parser.add_argument("--offsets", type=int, default=8, help="distinct seeded spawn offsets per course")
    parser.add_argument("--offset-samples", type=positive, default=1, help="sampled attempts at each offset pose")
    parser.add_argument("--position-radius", type=float, default=.15)
    parser.add_argument("--yaw-radius", type=float, default=12.)
    parser.add_argument("--temperature", type=float, help="sampling override for development only")
    parser.add_argument("--ghosts", choices=("representative", "none"), default="representative")
    args = parser.parse_args()
    if (not TOKEN.fullmatch(args.label) or args.offsets < 0 or not 0 <= args.position_radius <= 1
            or not 0 <= args.yaw_radius <= 180 or (args.offsets and not (args.position_radius or args.yaw_radius))
            or (args.temperature is not None and (not isfinite(args.temperature) or args.temperature <= 0))):
        parser.error("invalid replay label, pose bank, or sampling temperature")

    checkpoint = args.checkpoint.resolve(strict=True)
    sha256 = file_digest(checkpoint)
    suite, courses = read_suite(args.manifest.resolve(strict=True), checkpoint, args.layout, sha256,
                               args.freeze.resolve(strict=True) if args.freeze else None)
    if suite["split"] == "final" and (args.temperature is not None or args.ghosts == "none" or args.offsets == 0):
        parser.error("the final suite requires frozen temperature, offset tests, and verified ghost export")
    if suite["split"] == "regression" and (args.temperature is not None or args.offsets == 0):
        parser.error("regression suites require frozen temperature and offset tests")
    configure_runtime()
    model = JointPolicy.load(checkpoint)
    if file_digest(checkpoint) != sha256:
        raise ValueError("checkpoint changed during load")
    if args.temperature is not None:
        model.temperature = args.temperature
    with physics_snapshot(Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))) as (snapshot, physics):
        resources = load_snapshot(Resources, snapshot)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        "schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "suite": suite,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256, "layout": args.layout,
        "temperature": model.temperature, "seed": args.seed, "samples": args.samples, "slots": args.slots,
        "offsets": args.offsets, "offset_samples": args.offset_samples, "position_radius": args.position_radius,
        "yaw_radius": args.yaw_radius, "ghosts": args.ghosts, "label": args.label, "physics": physics,
        "practice_starts": 0, "prefix_ticks": 0, "training_updates": 0,
        "native_sha256": file_digest(Path(_native.__file__)), "runner_sha256": file_digest(Path(__file__)),
        "action_version": 7, "hop_ticks": 80, "tick_control": "fixed_one_tick",
        "python_sources_sha256": {
            path.name: file_digest(path) for path in (
                Path(joint_policy.__file__), Path(route_policy.__file__), Path(staged.__file__),
                Path(voxel_observation.__file__),
                Path(__file__).with_name("staged_training.py"), Path(__file__).with_name("campaign_diagnostics.py"),
            )
        },
        "dependency_versions": {name: version(name) for name in ("torch", "numpy", "horizon-parkour")},
        "git_head": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
    })
    write_json(args.out / "summary.json", evaluate_suite(model, checkpoint, courses, resources, args))


if __name__ == "__main__":
    main()
