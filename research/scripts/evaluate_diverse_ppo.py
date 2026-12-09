"""Audit a uniform/PLR pair and evaluate its frozen actors on sealed course bytes."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import json
from math import isclose
from pathlib import Path
from time import perf_counter

from campaign_regressions import BENCHMARKS
from campaign_training import resources_for
from diverse_ppo import DEFAULT_FREEZE, bucket_stats, checked_freeze, full_route_batch, learning_potential, policy_digest
from diverse_splits import digest, read_manifest
from evaluate_campaign import derived_seed, timestamp, verify_freeze
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.plr import Level, LevelSampler
from multicourse_policy import geometry
from parkour_campaign_audit import course_fingerprint
from staged_training import evaluate, log, positive
from train_report import write_json


def read_json(path):
    return json.loads(path.read_bytes())


def check_checkpoint(root, window, ticks):
    receipt = read_json(root / "checkpoint.json")
    if (receipt["window"] != window or receipt["trained_ticks"] != ticks
            or set(receipt["sha256"]) != {"actor.pt", "ppo.zip", "sampler.json"}
            or any(digest((root / filename).read_bytes()) != checksum for filename, checksum in receipt["sha256"].items())):
        raise ValueError(f"checkpoint differs from its receipt: {root}")
    return receipt


def audit_arm(root, config, courses):
    args = config["settings"]
    windows, ticks = config["windows"], config["window_ticks"]
    group_ticks = args["slots"] * args["rollout_steps"]
    if ticks != args["groups"] * group_ticks or ticks * windows != args["steps"]:
        raise ValueError("inconsistent rollout settings")
    initial = check_checkpoint(root / "initial", 0, 0)
    final = check_checkpoint(root / "final", windows, args["steps"])
    sampler = LevelSampler([Level(key, row["split"], "frontier" in row["buckets"])
                            for key, (row, _) in courses.items()], mode=config["sampler"], seed=args["seed"],
                           rho=args["rho"], beta=args["beta"], frontier_weight=args["frontier_weight"])
    if json.loads(json.dumps(sampler.state_dict())) != read_json(root / "initial/sampler.json"):
        raise ValueError("initial sampler does not match the train manifest and seed")
    rolls = [json.loads(line) for line in (root / "rollouts.jsonl").read_bytes().splitlines()]
    if len(rolls) != windows:
        raise ValueError("wrong number of rollouts")
    total = defaultdict(Counter)
    for window, row in enumerate(rolls, 1):
        probabilities = sampler.probabilities()
        drawn = sampler.sample(args["groups"])
        level_counts = Counter(drawn)
        if (row["window"] != window or row["trained_ticks"] != window * ticks or row["timesteps"] != ticks
                or row["world_seed"] != args["seed"] + window * args["groups"] * args["slots"]
                or row["groups"] != drawn or row["levels"].keys() != level_counts.keys()):
            raise ValueError(f"rollout schedule differs from the matched protocol at window {window}")
        feedback = {}
        visits = {}
        for key, values in row["levels"].items():
            counts = Counter({field: values.get(field, 0) for field in
                              ("draws", "ticks", "episodes", "solves", "progress_sum", "gae_sum")})
            score = learning_potential(counts, config.get("score_rule", "solve_discounted_gae"))
            if (counts["draws"] != level_counts[key] or counts["ticks"] != group_ticks * level_counts[key]
                    or not 0 <= counts["solves"] <= counts["progress_sum"] + 1e-9 <= counts["episodes"] + 1e-9
                    or not isclose(score, values["score"], abs_tol=1e-12)
                    or not isclose(probabilities[key], values["draw_probability"], abs_tol=1e-12)):
                raise ValueError(f"invalid level feedback at window {window}: {key}")
            feedback[key] = score
            # Preserve only keys present in the raw rollouts for canonical accumulation order.
            visits[key] = Counter({field: counts[field] for field in counts if field in values})
            total[key].update(visits[key])
        sampler.update(feedback)
        if row["buckets"] != bucket_stats(courses, visits, sampler.probabilities()):
            raise ValueError(f"bucket statistics differ from level logs at window {window}")
    end = json.loads(json.dumps(sampler.state_dict()))
    if end != read_json(root / "final/sampler.json"):
        raise ValueError("final sampler differs from the replayed rollout log")
    summary = read_json(root / "summary.json")
    buckets = bucket_stats(courses, total, sampler.probabilities())
    if (summary["buckets"] != buckets or summary["distinct_levels"] != len(total)
            or summary["initial"] != initial or summary["final"] != final):
        raise ValueError("arm summary differs from raw logs and checkpoint receipts")
    return {
        "initial_policy_sha256": initial["policy_sha256"], "initial_actor_sha256": initial["sha256"]["actor.pt"],
        "final_actor_sha256": final["sha256"]["actor.pt"], "ticks": final["trained_ticks"],
        "windows": windows, "wall_seconds": summary["wall_seconds"], "distinct_levels": len(total),
        "buckets": buckets, "rollouts_sha256": digest((root / "rollouts.jsonl").read_bytes()),
    }


def sealed_v3(path):
    raw = path.read_bytes()
    suite_sha = digest(raw)
    if suite_sha != BENCHMARKS["v3-sealed"][1]:
        raise ValueError("V3 suite differs from the committed benchmark digest")
    data = json.loads(raw)
    verification = read_json(path.with_name("verification.json"))
    freeze = read_json(path.with_name("course-freeze.json"))
    manifest = path.with_name("manifest.jsonl").read_bytes()
    audit = path.with_name("split-audit.json").read_bytes()
    opened = timestamp(data["created_utc"])
    freeze_sha = data["freeze_sha256"]
    if (data["schema"] != 1 or data["split"] != "final"
            or freeze_sha != freeze["freeze_sha256"] or freeze_sha != verification["freeze_sha256"]
            or suite_sha != verification["suite_sha256"] or digest(manifest) != verification["manifest_sha256"]
            or digest(audit) != verification["split_audit_sha256"]
            or json.loads(audit)["partitions"] != verification["partitions"]
            or not timestamp(freeze["frozen_utc"]) < opened <= timestamp(verification["verified_utc"])):
        raise ValueError("expected the verified sealed V3 suite")
    selection_path = path.parent.parent / "frozen/selection.json"
    selection = read_json(selection_path)
    candidate = next(row for row in selection["checkpoints"] if row["role"] == "candidate")
    verify_freeze(selection_path, freeze_sha, opened, (selection_path.parent / candidate["path"]).resolve(),
                  candidate["layout"], candidate["sha256"])
    witnesses = [json.loads(line) for line in manifest.splitlines()]
    by_id = {row["id"]: row for row in witnesses}
    if not len(by_id) == len(witnesses) == len(data["courses"]) == verification["count"]:
        raise ValueError("sealed V3 witness and course counts differ")
    cases = []
    for spec in data["courses"]:
        if Path(spec["path"]).parts != (f"{spec['id']}.course.json",):
            raise ValueError("unexpected V3 course path")
        course = (path.parent / spec["path"]).read_bytes()
        definition = json.loads(course)
        occupancy = geometry(course)
        witness = by_id[spec["id"]]
        if (digest(course) != spec["course_sha256"] or occupancy != spec["canonical_geometry_sha256"]
                or definition["id"] != spec["id"] or len(definition["route"]["targets"]) + 1 != spec["jump_count"]
                or any(witness[key] != spec[key] for key in ("course_sha256", "canonical_geometry_sha256", "jump_count"))
                or witness["status"] != "success"
                or digest(path.with_name(f"{spec['id']}.json").read_bytes()) != witness["replay_sha256"]):
            raise ValueError(f"V3 sealed course changed: {spec['id']}")
        cases.append(({"id": spec["id"], "fingerprint": course_fingerprint(definition),
                       "buckets": [spec["family"]], "occupancy_sha256": occupancy}, course))
    if not cases or len({row["occupancy_sha256"] for row, _ in cases}) != len(cases):
        raise ValueError("V3 suite is empty or contains repeated geometry")
    return cases, suite_sha


def aggregate(cases, scores):
    groups = defaultdict(list)
    for case, _ in cases:
        for key in ("all", *case["buckets"]):
            groups[key].extend(scores[case["id"]])
    return {key: {mode: pooled([row for row in rows if row["mode"] == mode])
                  for mode in ("greedy", "sampled")} for key, rows in sorted(groups.items())}


def pooled(rows):
    finishes = sum(row["status"] == "success" for row in rows)
    return {"attempts": len(rows), "solves": finishes, "solve_rate": finishes / len(rows),
            "mean_progress": sum(row["landings"] / row["stages"] for row in rows) / len(rows)}


def episode_key(split, arm, row):
    return {"split": split, "arm": arm, **{key: row[key] for key in ("id", "fingerprint", "buckets", "occupancy_sha256")}}


def verify_results(out, suites, arms, audits, protocol):
    summary = read_json(out / "summary.json")
    episode_file = out / "episodes.jsonl"
    if (read_json(out / "audit.json") != audits
            or any(summary[key] != value for key, value in protocol.items())
            or summary["episodes_sha256"] != digest(episode_file.read_bytes())):
        raise ValueError("evaluation receipts differ from the matched protocol")
    results = {}
    with episode_file.open(encoding="utf-8") as log_file:
        for split, cases in suites.items():
            scores = {arm: {} for arm in arms}
            for row, raw in cases:
                stages = len(json.loads(raw).get("route", {}).get("targets", ())) + 1
                seed = derived_seed(protocol["seed"], row["fingerprint"], 0)
                expected = {("greedy", 0, seed)} | {("sampled", i, seed + i) for i in range(protocol["samples"])}
                for arm in arms:
                    entry = json.loads(next(log_file))
                    attempts = entry.pop("attempts")
                    identities = {(attempt["mode"], attempt["index"], attempt["world_seed"]) for attempt in attempts}
                    if (entry != episode_key(split, arm, row) or identities != expected or len(attempts) != len(expected)
                            or any(attempt["stages"] != stages or not 0 <= attempt["landings"] <= stages
                                   or not 1 <= attempt["ticks"] <= min(1200, stages * 80)
                                   or attempt["status"] not in ("success", "fell", "truncated")
                                   or (attempt["status"] == "success") != (attempt["landings"] == stages)
                                   for attempt in attempts)):
                        raise ValueError(f"invalid evaluation attempts for {split}/{arm}/{row['id']}")
                    scores[arm][row["id"]] = attempts
            results[split] = {arm: aggregate(cases, rows) for arm, rows in scores.items()}
        if next(log_file, None) is not None or results != summary["results"]:
            raise ValueError("evaluation aggregates differ from the episode log")
    print(f"Verified matched PPO rollouts and {sum(map(len, suites.values()))} courses for {len(arms)} actors.")


def run(args):
    start = perf_counter()
    frozen, freeze_sha = checked_freeze(args.dataset, args.freeze)
    train = {row["fingerprint"]: (row, raw) for row, raw in read_manifest(
        args.dataset, "train", frozen["splits"]["train"]
    )}
    if len(train) != frozen["splits"]["train"]["count"]:
        raise ValueError("duplicate training fingerprints")
    configs = {mode: read_json(root / "config.json") for mode, root in args.arms.items()}
    common = [{key: value for key, value in config.items() if key != "sampler"} for config in configs.values()]
    if (common[0] != common[1] or any(config["sampler"] != arm for arm, config in configs.items())
            or common[0]["freeze_sha256"] != freeze_sha
            or common[0]["train_manifest_sha256"] != frozen["splits"]["train"]["manifest_sha256"]):
        raise ValueError("arm settings or training datasets differ")
    audits = {arm: audit_arm(root, configs[arm], train) for arm, root in args.arms.items()}
    first, second = audits.values()
    if first["initial_policy_sha256"] != second["initial_policy_sha256"]:
        raise ValueError("PPO actor/critic initializations differ")
    baseline = JointPolicy.load(args.arms["uniform"] / "initial/actor.pt")
    other = JointPolicy.load(args.arms["plr"] / "initial/actor.pt")
    if policy_digest(baseline) != policy_digest(other):
        raise ValueError("starting evaluation actor weights differ")
    actors = {"initial": baseline, **{arm: JointPolicy.load(root / "final/actor.pt") for arm, root in args.arms.items()}}
    suites = {split: read_manifest(args.dataset, split, frozen["splits"][split]) for split in ("dev", "held-out")}
    v3_sha = None
    if args.v3_suite is not None:
        suites["v3"], v3_sha = sealed_v3(args.v3_suite)
    occupancies = {row["occupancy_sha256"] for row, _ in train.values()}
    for split, cases in suites.items():
        if set(train).intersection(row["fingerprint"] for row, _ in cases):
            raise ValueError(f"{split} contains training fingerprints")
        for row, _ in cases:
            if row["occupancy_sha256"] not in occupancies:
                row["buckets"].append("novel_occupancy")
    protocol = {
        "freeze_sha256": freeze_sha, "v3_suite_sha256": v3_sha, "v3_status": "evaluated" if v3_sha else "not supplied",
        "seed": args.seed, "samples": args.samples, "slots": args.slots, "pose": "serialized spawn",
    }
    if args.verify_only:
        verify_results(args.out, suites, actors, audits, protocol)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "audit.json", audits)
    results = {}
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        if physics != common[0]["physics"]:
            raise ValueError("evaluation physics differs from training")
        for split, cases in suites.items():
            result = {arm: {} for arm in actors}
            for row, raw in cases:
                case_seed = derived_seed(args.seed, row["fingerprint"], 0)
                with closing(full_route_batch(raw, args.slots, resources, common[0]["settings"]["layout"])) as batch:
                    for arm, model in actors.items():
                        attempts, _, _ = evaluate(model, batch, args.samples, case_seed)
                        for attempt in attempts:
                            attempt["stages"] = batch.stage_count
                        result[arm][row["id"]] = attempts
                        log(args.out / "episodes.jsonl", {**episode_key(split, arm, row), "attempts": attempts})
            results[split] = {arm: aggregate(cases, scores) for arm, scores in result.items()}
            for arm, summary in results[split].items():
                greedy, sampled = (summary["all"][mode] for mode in ("greedy", "sampled"))
                print(f"{split:8} {arm:7} {len(cases):3} courses, greedy {greedy['solve_rate']:7.2%}, "
                      f"sampled {sampled['solve_rate']:7.2%}, sampled progress {sampled['mean_progress']:7.2%}", flush=True)
    write_json(args.out / "summary.json", {
        **protocol, "episodes_sha256": digest((args.out / "episodes.jsonl").read_bytes()),
        "results": results, "wall_seconds": perf_counter() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--uniform", type=Path, required=True)
    parser.add_argument("--plr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v3-suite", type=Path)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--samples", type=positive, default=16)
    parser.add_argument("--slots", type=positive, default=16)
    parser.add_argument("--verify-only", action="store_true", help="verify the raw rollout and evaluation receipts")
    args = parser.parse_args()
    args.arms = {"uniform": args.uniform, "plr": args.plr}
    configure_runtime()
    run(args)


if __name__ == "__main__":
    main()
