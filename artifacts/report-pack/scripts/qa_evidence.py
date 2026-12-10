"""Cross-check historical evaluation summaries and trial keys against frozen raw logs."""

from collections import Counter, defaultdict
import argparse
from datetime import datetime
from hashlib import file_digest
import json
from math import prod
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts"
PACK = ROOT / "artifacts/report-pack"
SEALS = {
    "v2-campaign/final/suite.json": "c6ae3bd830f8ecab32c6e39d4e734150cb1ef89ea5f2282bb2f84a69aeaa4d97",
    "v3-campaign/sealed/suite.json": "8ab2ec578bac7ce6b8c1b41fd433047cb1babf17f62baa4d5eda73b73ffa0797",
    "night/holdout/MANIFEST.sha256": "19a62b1575403016f1a5e4dbf3119dbe514541256d689525494df2242404fd60",
    "diverse-plr/dataset/frozen.json": "4cce3724fb6c5b1e461a50f927d5b2939ec3a57f396a4be7e36e66c47bd048ee",
}
ROLES = ("candidate", "matched_baseline", "historical")


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as stream:
        yield from map(json.loads, stream)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def archived_artifact(recorded_path):
    return ARTIFACTS / recorded_path.replace("\\", "/").split("/artifacts/", 1)[1]


def verify_seals():
    for relative, expected in SEALS.items():
        path = ARTIFACTS / relative
        assert sha(path) == expected, path
    for campaign, folder, count in (("v2-campaign", "final", 18), ("v3-campaign", "sealed", 28)):
        base = ARTIFACTS / campaign
        suite = load(base / folder / "suite.json")
        config = load(base / "sealed-eval/candidate/config.json")
        freeze = base / "frozen/selection.json"
        assert sha(freeze) == suite["freeze_sha256"] == config["suite"]["freeze"]["sha256"]
        assert sha(base / "frozen/candidate.pt") == config["checkpoint_sha256"]
        times = (load(freeze)["frozen_utc"], config["suite"]["created_utc"], config["created_utc"])
        frozen, created, evaluated = map(datetime.fromisoformat, times)
        assert frozen < created < evaluated
        assert len(suite["courses"]) == count
        for row in suite["courses"]:
            assert sha(base / folder / row["path"]) == row["course_sha256"], row["id"]
    night = ARTIFACTS / "night/holdout"
    for line in (night / "MANIFEST.sha256").read_text(encoding="ascii").splitlines():
        expected, relative = line.split()
        assert sha(night / relative) == expected, relative
    sealed = ARTIFACTS / "v3-campaign/sealed"
    for row in rows(sealed / "manifest.jsonl"):
        for key, checksum in (("course_file", "course_sha256"), ("replay_file", "replay_sha256")):
            assert sha(ROOT / row[key]) == row[checksum], row[key]
    for path, expected in load(sealed / "split-audit.json")["sources_sha256"].items():
        resolved = archived_artifact(path)
        assert sha(resolved) == expected, resolved
    print("Seals, bound candidates, chronology, V3 witness bytes and exposure-source digests verified")


def verify_v3_partitions():
    sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]
    import v3_campaign_splits as splits

    folder = ARTIFACTS / "v3-campaign/sealed"
    receipt = load(folder / "split-audit.json")
    paths = [archived_artifact(value) for value in receipt["sources_sha256"]]
    inherited = {ARTIFACTS / f"v2-campaign/{split}/manifest.jsonl" for split in ("train", "dev")}
    train = [path for path in paths if path.suffix == ".jsonl" and path not in inherited]
    dev = [path for path in paths if path.name == "suite.json"]
    # The historical split runner expects two benchmarks. V3 itself was added later.
    splits.BENCHMARKS = {name: splits.BENCHMARKS[name] for name in receipt["regression_sources_sha256"]}
    partitions, _ = splits.read_exposure(train, dev)
    sealed = load(folder / "suite.json")
    partitions["v3-sealed"] = [splits.checked_identity(row, folder / row["path"]) for row in sealed["courses"]]
    assert splits.audit_partitions(partitions) == receipt["partitions"]
    print("V3 sealed geometry, source-template and course-ID exposure partitions verified")


def campaign(folder):
    config = load(folder / "config.json")
    counts = defaultdict(Counter)
    trial_keys = set()
    for trial in rows(folder / "episodes.jsonl"):
        course, pose, mode = (trial[key] for key in ("course", "pose", "mode"))
        key = (course, pose, mode, trial["index"], trial["world_seed"], trial["pose_seed"])
        assert key not in trial_keys, (folder, key)
        trial_keys.add(key)
        group = counts[course, "canonical" if pose == 0 else "offset", mode]
        group.update(attempts=1, finishes=(trial["status"] == "success"))
    summary = load(folder / "summary.json")
    totals = defaultdict(Counter)
    for case in summary["courses"]:
        for spawn in ("canonical", "offset"):
            for mode in ("greedy", "sampled"):
                group = counts.pop((case["course"], spawn, mode))
                assert group == {key: case[spawn][mode][key] for key in group}, (folder, case["course"], spawn, mode)
                totals[spawn, mode].update(group)
    assert not counts, folder
    rates = [totals[spawn, mode] for spawn in ("canonical", "offset") for mode in ("greedy", "sampled")]
    print(f"{folder.relative_to(ARTIFACTS)} — " + " | ".join(f"{x['finishes']}/{x['attempts']}" for x in rates))
    protocol = tuple(config[key] for key in ("seed", "samples", "offsets", "offset_samples", "position_radius", "yaw_radius"))
    return protocol, trial_keys


def diverse(folder):
    summary = load(folder / "summary.json")
    path = folder / "episodes.jsonl"
    assert sha(path) == summary["episodes_sha256"], path
    counts = defaultdict(Counter)
    progress = defaultdict(float)
    trial_keys = defaultdict(set)
    historical_occupancy = {
        row["occupancy_sha256"] for row in rows(ARTIFACTS / "diverse-plr/dataset/train/manifest.jsonl")
    }
    for course in rows(path):
        split, actor, name = (course[key] for key in ("split", "arm", "id"))
        assert ("novel_occupancy" in course["buckets"]) == (course["occupancy_sha256"] not in historical_occupancy)
        for trial in course["attempts"]:
            mode = trial["mode"]
            key = (split, name, course["fingerprint"], course["occupancy_sha256"], mode, trial["index"], trial["world_seed"])
            assert key not in trial_keys[actor], (folder, key)
            trial_keys[actor].add(key)
            for bucket in {"all", *course["buckets"]}:
                group = (split, actor, bucket, mode)
                counts[group].update(attempts=1, solves=(trial["status"] == "success"))
                progress[group] += trial["landings"] / trial["stages"]
    for split, actors in summary["results"].items():
        for actor, buckets in actors.items():
            for bucket, modes in buckets.items():
                for mode, expected in modes.items():
                    group = (split, actor, bucket, mode)
                    result = counts[group]
                    assert result == {key: expected[key] for key in result} and result["attempts"] > 0, group
                    assert abs(expected["mean_progress"] - progress[group] / result["attempts"]) < 1e-11, group
            for bucket in ("all", "novel_occupancy", "neo-2-aligned-dyp0", "sparse_route"):
                if bucket not in buckets or (bucket != "all" and split != "held-out"):
                    continue
                result = buckets[bucket]
                pairs = " | ".join(f"{value['solves']}/{value['attempts']} ({value['mean_progress']:.2%} progress)" for value in (result["greedy"], result["sampled"]))
                print(f"{folder.relative_to(ARTIFACTS)} {actor} {split}/{bucket} — {pairs}")
    return list(trial_keys.values())


def verify_retention():
    base = ARTIFACTS / "diverse-voxel-10k"
    gate = load(base / "gate-decision.json")
    old = gate["old_voxel_sealed_v3"]["sampled"]
    tuned = gate["gate_sealed_v3"]["sampled"]
    assert (old["solves"], old["attempts"], tuned["solves"], tuned["attempts"]) == (305, 448, 319, 448)
    floor = old["solves"] / old["attempts"] - 0.03
    assert gate["sealed_v3_sampled_floor"] == floor and gate["passed"] == (tuned["solves"] / tuned["attempts"] >= floor)
    observed = load(base / "gate-dev-sealed/summary.json")["results"]
    assert (observed["v3"]["plr"]["all"], observed["dev"]["plr"]["all"]) == (gate["gate_sealed_v3"], gate["gate_dev"])
    assert sha(base / "gate-dev-sealed/episodes.jsonl") == load(base / "gate-dev-sealed/summary.json")["episodes_sha256"]
    best = load(base / "overnight/best-dev/selection.json")
    curve = list(rows(base / "overnight/learning-curve.jsonl"))
    winner = max(curve, key=lambda row: row["dev"]["all"]["sampled"]["solve_rate"])
    assert winner["samples"] == 4 and winner["window"] == best["window"] == 6512
    assert winner["dev"]["all"]["sampled"]["solve_rate"] == best["sampled_solve_rate"]
    print(f"10k retention floor {floor:.2%}, gate {tuned['solve_rate']:.2%}, dev selection window {best['window']}")


def verify_studio_exports(path):
    index = load(path)
    assert index["source_head"] == "89b4bddc256cbe0c85ed57d136b182c077c98035"
    logs = {}
    for pair in index["pairs"]:
        course = ROOT / pair["course_source"]
        assert sha(course) == pair["course_sha256"], course
        matched = set()
        for actor in pair["actors"]:
            trace_file = PACK / actor["trace"]
            assert sha(trace_file) == actor["trace_sha256"], trace_file
            assert sha(PACK / actor["course_file"]) == pair["course_sha256"], trace_file
            assert sha(ROOT / actor["checkpoint"]) == actor["checkpoint_sha256"], trace_file
            trace = load(trace_file)
            assert trace["action_version"] == 7 and trace["course"] == load(course)["id"], trace_file
            assert [frame["tick"] for frame in trace["frames"]] == list(range(actor["ticks"] + 1)), trace_file
            assert trace["frames"][-1]["status"] == actor["status"], trace_file
            size = actor["studio_volume_blocks"]
            assert len(size) == 3 and min(size) >= 1 and max(size) <= 64 and prod(size) <= 16_384, trace_file
            log = ROOT / actor["episode_log"]
            if log not in logs:
                assert sha(log) == actor["episode_log_sha256"], log
                logs[log] = list(rows(log))
            matches = [
                trial
                for row in logs[log]
                if row.get("id") == trace["course"]
                for trial in row["attempts"]
                if trial["world_seed"] == actor["world_seed"] and trial["mode"] == pair["attempt_mode"]
                and trial["index"] == pair["attempt_index_zero_based"]
                and all(trial[field] == actor[field] for field in ("ticks", "landings", "status"))
            ]
            assert matches, trace_file
            matched.add(actor["world_seed"])
        assert len(pair["actors"]) == 2 and len(matched) == 1, pair
    print(f"Verified archived trial keys and exported trace bytes for {len(index['pairs'])} Studio replay pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-partitions", action="store_true", help="recompute V3 exposure identities using the project environment")
    args = parser.parse_args()
    verify_seals()
    if args.v3_partitions:
        verify_v3_partitions()
    print("Campaign counts in canonical greedy, canonical sampled, offset greedy, offset sampled order")
    cohorts = defaultdict(list)
    for cohort, folder in (
        ("v2", "v2-campaign/sealed-eval"), ("v2", "v3-campaign/regression-v2"),
        ("v2", "v4-voxel/regressions/v2-final"), ("v3", "v3-campaign/sealed-eval"),
        ("v3", "v4-voxel/regressions/v3-sealed"), ("night", "v3-campaign/regression-night"),
        ("night", "v4-voxel/regressions/overnight-holdout"),
    ):
        for role in ROLES:
            cohorts[cohort].append(campaign(ARTIFACTS / folder / role))
    for name, cohort in cohorts.items():
        assert all(trials == cohort[0] for trials in cohort), name
    print("Diverse counts in greedy, sampled order")
    paired = []
    for folder in (
        "diverse-plr/evaluation", "diverse-plr-v2/evaluation", "diverse-plr-scale/stage-b-evaluation",
        "diverse-voxel-10k/baseline-voxel-eval", "diverse-voxel-10k/overnight-best-dev-eval",
        "diverse-voxel-10k/overnight-final-eval",
    ):
        paired.extend(diverse(ARTIFACTS / folder))
    for folder in sorted((PACK / "receipts/matched").glob("*/summary.json")):
        paired.extend(diverse(folder.parent))
    assert all(trials == paired[0] for trials in paired)
    print(f"Campaign trials pair within each suite. All {len(paired)} diverse actors share {len(paired[0])} trial keys.")
    verify_retention()
    studio = PACK / "studio-replays/manifest.json"
    if studio.is_file():
        verify_studio_exports(studio)


if __name__ == "__main__":
    main()
