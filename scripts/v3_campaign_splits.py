"""Audit development exposure and release the reserved v3 suite after freeze."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from subprocess import CalledProcessError, check_output, run

import numpy as np

from best_recording import geometry_hash
from campaign_exposure import SEALED_SOURCE_PREFIX, check_exposure_row, exposure_path as permitted_exposure_path
from campaign_regressions import BENCHMARKS, benchmark_courses
from generate_training_routes import DEFAULT_RESOURCES, verify_and_build_trace
from horizon_parkour import Resources, _native
from multicourse_policy import geometry
from overnight_report import json_text, read_rows, write_json, write_text
from process_lock import LOCK_EX, LOCK_NB, flock
from staged_training import PROJECT
from v2_campaign_courses import challenge_sequence, jump_velocity, publish_file, stamp, suite_row, validate_freeze


OUT = PROJECT / "artifacts/v3-campaign"
V2 = PROJECT / "artifacts/v2-campaign"
OVERNIGHT_TRAINING = PROJECT / "artifacts/night/runs/joint-refine-rehearsal/config.json"
SEALED_NAMESPACE = 3184472971
MAX_CANDIDATES = 96
RECIPE_FILES = ("scripts/v3_campaign_splits.py", "scripts/campaign_exposure.py", "scripts/v3_sealed_recipes.py",
                "scripts/v3_campaign_courses.py",
                "scripts/v2_campaign_obstacles.py", "scripts/v2_campaign_courses.py", "scripts/generate_training_routes.py")


@dataclass(frozen=True)
class CourseIdentity:
    id: str
    canonical: str
    source: str | None = None


def checksum(raw):
    return sha256(raw).hexdigest()


def checked_identity(row, course_file):
    raw = course_file.read_bytes()
    identity = CourseIdentity(json.loads(raw)["id"], geometry(raw), row.get("source_template"))
    if (identity.id != row["id"] or checksum(raw) != row["course_sha256"]
            or identity.canonical != row["canonical_geometry_sha256"]):
        raise ValueError(f"course identity changed: {course_file}")
    return identity


def exposure_path(path):
    return permitted_exposure_path(path, OUT)


def manifest_identities(path, split):
    rows = list(read_rows(exposure_path(path)))
    if not rows:
        raise ValueError(f"course manifest is empty: {path}")
    identities = []
    for row in rows:
        if row["split"] not in split or not row.get("source_template"):
            raise ValueError(f"unexpected partition or missing source template: {path}:{row['id']}")
        check_exposure_row(row)
        if row.get("seed_namespace") == SEALED_NAMESPACE:
            raise ValueError(f"reserved sealed source entered training or development: {path}:{row['id']}")
        identities.append(checked_identity(row, exposure_path(PROJECT / row["course_file"])))
    return identities


def suite_identities(path, split):
    suite = json.loads(exposure_path(path).read_bytes())
    if suite["schema"] != 1 or suite["split"] != split or not suite["courses"]:
        raise ValueError(f"expected a nonempty {split} suite: {path}")
    rows = []
    for row in suite["courses"]:
        check_exposure_row(row)
        if not row.get("source_template"):
            raise ValueError(f"missing source template in development: {path}")
        rows.append(checked_identity(row, exposure_path(path.parent / row["path"])))
    unique_suite(path, rows)
    return rows


def unique_suite(label, identities):
    if len({row.id for row in identities}) != len(identities):
        raise ValueError(f"duplicate course ID in {label}")
    if len({row.canonical for row in identities}) != len(identities):
        raise ValueError(f"duplicate canonical geometry in {label}")


def fields(rows):
    return {"course_id": {row.id for row in rows if row.id},
            "canonical_geometry": {row.canonical for row in rows},
            "source_template": {row.source for row in rows if row.source}}


def disjoint(first_name, first_rows, second_name, second_rows):
    second = fields(second_rows)
    for key, values in fields(first_rows).items():
        overlap = sorted(values & second[key])
        if overlap:
            raise ValueError(f"{first_name} and {second_name} overlap in {key}: {', '.join(overlap[:5])}")


def benchmark_identities(name):
    _, rows = benchmark_courses(name, PROJECT)
    return [checked_identity(row, PROJECT / row["path"]) for row in rows]


def read_exposure(train_manifests, development_suites):
    # Include all inherited v2 examples and the entire historical rehearsal bank.
    train_paths = [V2 / "train/manifest.jsonl", *train_manifests]
    dev_manifest = V2 / "dev/manifest.jsonl"
    inputs = [*train_paths, OVERNIGHT_TRAINING, dev_manifest, *development_suites]
    source_digests = {str(path): checksum(exposure_path(path).read_bytes()) for path in inputs}
    train = [row for path in train_paths for row in manifest_identities(path, ("train", "training"))]
    historical = json.loads(OVERNIGHT_TRAINING.read_bytes())["training"]
    train.extend(CourseIdentity("", row["geometry_sha256"]) for row in historical)
    dev = manifest_identities(dev_manifest, ("dev", "development"))
    dev.extend(row for path in development_suites for row in suite_identities(path, "development"))
    v2, night = (benchmark_identities(name) for name in BENCHMARKS)
    partitions = {"training": train, "development": dev, "v2-final-regression": v2, "overnight-regression": night}
    if any(checksum(exposure_path(path).read_bytes()) != source_digests[str(path)] for path in inputs):
        raise RuntimeError("a training or development manifest changed during the split audit; retry on a snapshot")
    report = {"sources_sha256": source_digests, "sealed_seed_namespace": SEALED_NAMESPACE,
              "regression_sources_sha256": {name: digest for name, (_, digest) in BENCHMARKS.items()}}
    return partitions, report


def audit_partitions(partitions):
    checked = {}
    for name, identities in partitions.items():
        for other, previous in checked.items():
            disjoint(name, identities, other, previous)
        checked[name] = identities
    return {name: {f"unique_{key}_count": len(values) for key, values in fields(rows).items()}
            for name, rows in partitions.items()}


def release_binding(freeze, output):
    binding = validate_freeze(freeze)
    selection = json.loads(freeze.read_bytes())
    dev = selection["development_suite"]
    dev_path = exposure_path(Path(dev["path"])).resolve(strict=True)
    primary = output / "dev/suite.json"
    if (dev["split"] != "development" or not dev_path.is_relative_to(output)
            or checksum(dev_path.read_bytes()) != dev["sha256"]
            or checksum(exposure_path(primary).read_bytes()) != dev["sha256"]):
        raise ValueError("the freeze must bind the intact primary v3 development suite")
    revision = selection["git_head"]
    if len(revision) != 40 or set(revision) - set("0123456789abcdef"):
        raise ValueError("the freeze must record a full Git revision")
    try:
        objects = {path: check_output(["git", "rev-parse", f"{revision}:{path}"], cwd=PROJECT, text=True).strip()
                   for path in RECIPE_FILES}
    except CalledProcessError as error:
        raise ValueError("the reserved recipe sources must be committed before freezing the actors") from error
    if run(["git", "diff", "--quiet", revision, "--", *RECIPE_FILES], cwd=PROJECT, check=False).returncode:
        raise ValueError("reserved recipe sources changed since the freeze")
    if checksum(freeze.read_bytes()) != binding["freeze_sha256"]:
        raise ValueError("the freeze changed during sealed release authentication")
    return {**binding, "git_head": revision, "recipe_git_objects": objects,
            "seed_namespace": SEALED_NAMESPACE}, dev_path


def recipe_keys():
    from v3_sealed_recipes import RECIPES

    return [(family, index) for family, recipes in RECIPES.items() for index in range(len(recipes))]


def seed_course(family, index, attempt):
    from v3_sealed_recipes import RECIPES, construct

    seed = (SEALED_NAMESPACE, tuple(RECIPES).index(family), index, attempt)
    return construct(family, index, np.random.default_rng(np.random.SeedSequence(seed)), SEALED_SOURCE_PREFIX)


def init_release_worker(resource_path, forbidden):
    global worker_resources, worker_forbidden
    worker_resources = Resources(str(resource_path))
    worker_forbidden = forbidden


def search_one(family, index, start=0, extra=frozenset()):
    from v3_campaign_courses import certify

    for attempt in range(start, MAX_CANDIDATES):
        sampled = seed_course(family, index, attempt)
        if sampled is None:
            continue
        canonical = geometry(json_text(sampled[0]).encode())
        if canonical in worker_forbidden or canonical in extra:
            continue
        certified = certify(sampled, worker_resources)
        if certified is not None:
            return attempt, sampled, certified
    raise RuntimeError(f"reserved {family}/{index + 1} exhausted {MAX_CANDIDATES} native search candidates")


def verified_identity(folder, row):
    raw_path = PROJECT / row["course_file"]
    replay_path = PROJECT / row["replay_file"]
    if (raw_path.name != f"{row['id']}.course.json" or replay_path.name != f"{row['id']}.json"
            or raw_path.parent != folder.parent / "sealed" or replay_path.parent != raw_path.parent):
        raise ValueError(f"invalid sealed witness path: {row['id']}")
    identity = checked_identity(row, folder / raw_path.name)
    if checksum((folder / replay_path.name).read_bytes()) != row["replay_sha256"]:
        raise ValueError(f"sealed replay checksum changed: {row['id']}")
    return identity


def verify_replay(folder, row):
    from v3_campaign_courses import challenge_evidence

    raw = (folder / f"{row['id']}.course.json").read_bytes()
    replay = json.loads((folder / f"{row['id']}.json").read_bytes())
    course = json.loads(raw)
    sampled = seed_course(row["family"], row["sample_index"], row["candidate_index"])
    if sampled is None:
        raise ValueError(f"sealed recipe did not regenerate: {row['id']}")
    source_course, _, source, length, challenge = sampled
    verified = verify_and_build_trace(course, row["actions"], worker_resources,
                                      min_jump_velocity=jump_velocity(challenge))
    rebuilt, trace, run, staged, jumps, mirrored, _ = verified
    results = challenge_evidence(course, challenge, verified, row["actions"], worker_resources)
    entries = challenge_sequence(challenge)
    for entry, result in zip(entries, results, strict=True):
        entry["evidence"] = result
    if challenge is not None:
        challenge["evidence"] = next(entry["evidence"] for entry in entries if entry["jump"] == challenge["jump"])
    if (course != source_course or source != row["source_template"] or length != row["jump_count"]
            or challenge != row.get("challenge") or rebuilt != raw or trace != replay or jumps != row["verified_jumps"]
            or run["ticks"] != row["native_ticks"] or staged["ticks"] != row["staged_native_ticks"]
            or run["status"] != row["status"] or run["completed_targets"] != row["completed_targets"]
            or run["goal_landings"] != row["goal_landings"] or mirrored != row["mirrored_ok"]
            or geometry_hash(course) != row["geometry_sha256"] or len(jumps) != length):
        raise ValueError(f"sealed witness differs from source and native replay: {row['id']}")
    return row["id"]


def check_sealed_partition(folder, rows, partitions):
    from v3_sealed_recipes import RECIPES

    reserved = set(recipe_keys())
    keys = set()
    for row in rows:
        key = row["family"], row["sample_index"]
        if (key in keys or key not in reserved or row["split"] != "final"
                or row["seed_namespace"] != SEALED_NAMESPACE or not 0 <= row["candidate_index"] < MAX_CANDIDATES
                or row["source_template"] != SEALED_SOURCE_PREFIX + RECIPES[key[0]][key[1]].name):
            raise ValueError(f"invalid or repeated sealed source slot: {row['id']}")
        keys.add(key)
    identities = [verified_identity(folder, row) for row in rows]
    unique_suite("sealed suite", identities)
    report = audit_partitions({**partitions, "v3-sealed": identities})
    return keys, report


def save_sealed_row(folder, family, index, result):
    from v3_campaign_courses import row_for

    attempt, sampled, (verified, actions) = result
    row = row_for(folder, "final", family, index, attempt, sampled, verified, actions, namespace=SEALED_NAMESPACE)
    for key in ("course_file", "replay_file"):
        row[key] = ((folder.parent / "sealed" / Path(row[key]).name).relative_to(PROJECT)).as_posix()
    return row


def suite_content(binding, rows):
    return {"schema": 1, "split": "final", "freeze_sha256": binding["freeze_sha256"],
            "courses": [suite_row(row) for row in rows]}


def check_suite(path, binding, rows):
    suite = json.loads(path.read_bytes())
    created = datetime.fromisoformat(suite.pop("created_utc"))
    if suite != suite_content(binding, rows) or created <= datetime.fromisoformat(binding["frozen_utc"]):
        raise ValueError("sealed suite differs from its witness manifest or freeze chronology")


def generate_sealed(output, binding, partitions, audit, resources, jobs):
    folder = output / "sealed.pending"
    final = output / "sealed"
    with (output / "sealed-release.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if final.exists():
            raise ValueError("the sealed suite already exists; use the verify command")
        folder.mkdir(exist_ok=True)
        publish_file(folder / "course-freeze.json", json_text(binding).encode())
        manifest = folder / "manifest.jsonl"
        rows = list(read_rows(manifest))
        keys, _ = check_sealed_partition(folder, rows, partitions)
        forbidden = {row.canonical for values in partitions.values() for row in values}
        used = {row["canonical_geometry_sha256"] for row in rows}
        order = recipe_keys()
        if set(order[:len(rows)]) != keys:
            raise ValueError("sealed release journal is not a prefix of the reserved suite")
        with ProcessPoolExecutor(max_workers=jobs, initializer=init_release_worker,
                                 initargs=(resources, forbidden | used)) as pool:
            tasks = [(family, index, pool.submit(search_one, family, index))
                     for family, index in order if (family, index) not in keys]
            # Resolve collisions in committed recipe order regardless of worker completion order.
            for family, index, task in tasks:
                result = task.result()
                while geometry(json_text(result[1][0]).encode()) in used:
                    result = pool.submit(search_one, family, index, result[0] + 1, used).result()
                row = save_sealed_row(folder, family, index, result)
                used.add(row["canonical_geometry_sha256"])
                rows.append(row)
                write_text(manifest, "".join(json_text(entry, pretty=False) for entry in rows))
                print(f"sealed: verified {len(rows)}/{len(order)} through {row['id']} (candidate {row['candidate_index']})",
                      flush=True)
        _, partition_report = check_sealed_partition(folder, rows, partitions)
        publish_file(folder / "split-audit.json", json_text({**audit, "partitions": partition_report}).encode())
        suite = folder / "suite.json"
        if suite.exists():
            check_suite(suite, binding, rows)
        else:
            write_json(suite, {**suite_content(binding, rows), "created_utc": stamp()}, replace=False)
        folder.rename(final)


def verify_sealed(output, binding, partitions, audit, resources, jobs):
    folder = output / "sealed"
    if json.loads((folder / "course-freeze.json").read_bytes()) != binding:
        raise ValueError("the sealed course suite is bound to a different freeze")
    manifest = folder / "manifest.jsonl"
    rows = list(read_rows(manifest))
    keys, summary = check_sealed_partition(folder, rows, partitions)
    if keys != set(recipe_keys()):
        raise ValueError("sealed suite does not fill every reserved key")
    audited_sources = (folder / "split-audit.json").read_bytes()
    if json.loads(audited_sources) != {**audit, "partitions": summary}:
        raise ValueError("the sealed suite must be verified with its original audited exposure manifests")
    check_suite(folder / "suite.json", binding, rows)
    with ProcessPoolExecutor(max_workers=jobs, initializer=init_release_worker, initargs=(resources, set())) as pool:
        futures = [pool.submit(verify_replay, folder, row) for row in rows]
        for future in as_completed(futures):
            print(f"sealed replay: {future.result()}", flush=True)
    write_json(folder / "verification.json", {"suite_sha256": checksum((folder / "suite.json").read_bytes()),
                                              "manifest_sha256": checksum(manifest.read_bytes()), "partitions": summary,
                                              "freeze_sha256": binding["freeze_sha256"],
                                              "split_audit_sha256": checksum(audited_sources),
                                              "runtime_sha256": checksum(Path(_native.__file__).read_bytes()),
                                              "count": len(rows), "verified_utc": stamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "generate", "verify"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--train-manifest", type=Path, action="append", default=[])
    parser.add_argument("--dev-suite", type=Path, action="append", default=[])
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(OUT):
        parser.error(f"use an output directory under {OUT}")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    train_primary = output / "train/manifest.jsonl"
    dev_primary = output / "dev/suite.json"
    train = dict.fromkeys([*[path for path in [train_primary] if path.exists()],
                           *(path.resolve(strict=True) for path in args.train_manifest)])
    dev = dict.fromkeys([*[path for path in [dev_primary] if path.exists()],
                         *(path.resolve(strict=True) for path in args.dev_suite)])
    if args.command != "audit":
        if args.freeze is None:
            parser.error("sealed release and verification require --freeze before opening the reserved course suite")
        binding, frozen_dev_path = release_binding(args.freeze.resolve(strict=True), output)
        if train_primary not in train or dev_primary not in dev:
            parser.error("sealed release requires primary v3 train and dev manifests")
        dev[frozen_dev_path] = None
    partitions, report = read_exposure(train, dev)
    report["partitions"] = audit_partitions(partitions)
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        write_json(output / "split-audit.json", report)
        print(json.dumps(report["partitions"]), flush=True)
    elif args.command == "generate":
        generate_sealed(output, binding, partitions, report, args.resources.resolve(strict=True), args.jobs)
    else:
        verify_sealed(output, binding, partitions, report, args.resources.resolve(strict=True), args.jobs)


if __name__ == "__main__":
    main()
