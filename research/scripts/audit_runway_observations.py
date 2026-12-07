"""Compare ordinary and annotated runway signatures on verified decision poses."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from campaign_training import bytes_at
from horizon_parkour import _native
from horizon_parkour.research.route_policy import floor_probes
from multicourse_policy import digest
from train_report import write_json
from staged_training import PROJECT


LEAD_TICKS = (0, 1, 3, 6, 12)
PROFILE_BINS = 8
AUDITED_FAMILIES = ("beam_takeoff", "low_ceiling", "wall_wrap")


def cell(point):
    return tuple(point[axis] for axis in "xyz")


def target_centers(course):
    intermediates = [np.asarray(cell(block)) + [.5, 1., .5] for block in course["route"]["targets"]]
    low, high = (np.asarray(cell(course["goal"][bound])) for bound in ("min", "max"))
    return np.asarray([*intermediates, (low + high) * .5 + [.5, 1., .5]])


def rows_at(geometry, feet, yaw, target):
    targets = np.broadcast_to(target, feet.shape)
    buffers = (feet.astype("<f8").tobytes(), yaw.astype("<f4").tobytes(), targets.astype("<f8").tobytes())
    old = np.frombuffer(geometry.encode(*buffers), np.uint8).reshape(len(feet), -1)
    runway = np.frombuffer(geometry.encode_runway(*buffers), "<f4").reshape(len(feet), -1)
    return old, np.rint(PROFILE_BINS * runway).astype(np.uint8)


def controls_for(blocks, annotation):
    """Remove the obstacle, or widen the bare beam without advancing its lip."""
    removed = {tuple(block) for block in annotation.get("obstacle", [])}
    if removed:
        return blocks - removed
    if annotation["family"] == "beam_takeoff":
        x, z = annotation["forward_axis"]
        return blocks | {(bx + z * side, by, bz - x * side)
                         for bx, by, bz in annotation["takeoff_pad"] for side in (-1, 1)}
    return None


def classify_cases(row):
    course = json.loads(bytes_at(PROJECT / row["course_file"], row["course_sha256"]))
    trace = json.loads(bytes_at(PROJECT / row["replay_file"], row["replay_sha256"]))
    if course["id"] != row["id"] or trace["course"] != row["id"] or trace["action_version"] != 7:
        raise ValueError(f"unbound witness for {row['id']}")
    frames = trace["frames"]
    blocks = {cell(block["position"]) for block in course["blocks"]}
    geometry = _native.ClearanceGeometry(list(blocks))
    targets = target_centers(course)
    challenge = row.get("challenge") or {}
    annotations = {item["jump"]: item for item in challenge.get("sequence", [challenge]) if item}
    jumps = row["verified_jumps"]
    for stage, jump in enumerate(jumps):
        annotation = annotations.get(stage + 1)
        if row["family"] != "ordinary" and not annotation:
            continue
        takeoff = jump["takeoff_tick"] - 1
        previous = jumps[stage - 1]["landing_tick"] if stage else 0
        if takeoff < previous:
            continue  # One departure can land overlapping ordered targets.
        if not frames[takeoff]["grounded"] or not frames[takeoff + 1]["jumped"]:
            raise ValueError(f"witness has invalid takeoff at stage {stage + 1}: {row['id']}")
        phases = {"launch" if lead == 0 else f"lead-{lead}": takeoff - lead
                  for lead in LEAD_TICKS if takeoff - lead >= previous}
        if stage == 0:
            phases["spawn"] = 0
        indices = list(phases.values())
        if any(frames[index]["tick"] != index for index in indices):
            raise ValueError(f"witness has nonsequential ticks: {row['id']}")
        feet = np.asarray([frames[index]["position"] for index in indices])
        yaw = np.asarray([frames[index]["yaw"] for index in indices], np.float32)
        prior, runway = rows_at(geometry, feet, yaw, targets[stage])
        counterfactual = controls_for(blocks, annotation) if annotation else None
        changed = np.zeros(len(prior), dtype=np.int32)
        if counterfactual is not None:
            _, opened = rows_at(_native.ClearanceGeometry(list(counterfactual)), feet, yaw, targets[stage])
            changed = np.count_nonzero(runway != opened, axis=1)
        floors = np.floor(floor_probes(feet, yaw)).astype(np.int32)
        for i, (phase, tick) in enumerate(phases.items()):
            xz = floors[i]
            support = [int((x, round(feet[i, 1]) - 1, z) in blocks) for x, z in xz]
            if abs(feet[i, 1] - round(feet[i, 1])) > .05:
                support = [0] * len(support)
            yield {"id": row["id"], "source_template": row["source_template"], "jump": stage + 1,
                   "family": annotation["family"] if annotation else "ordinary", "phase": phase, "tick": tick,
                   "legacy": bytes((*prior[i], *support)).hex(), "runway": runway[i].tobytes().hex(),
                   "counterfactual_changed_channels": int(changed[i]) if counterfactual is not None else None}


def summarize(cases):
    ordinary = defaultdict(set)
    for row in cases:
        if row["family"] == "ordinary":
            ordinary[row["phase"]].add((row["legacy"], row["runway"]))
    if not ordinary["launch"]:
        raise ValueError("an alias comparison requires ordinary launch controls")
    groups = defaultdict(Counter)
    ordinary_old = {phase: {old for old, _ in rows} for phase, rows in ordinary.items()}
    for row in cases:
        phase, family = row["phase"], row["family"]
        if family == "ordinary":
            continue
        key = (row["legacy"], row["runway"])
        counts = groups[family, phase]
        counts["decisions"] += 1
        counts["legacy_aliases"] += key[0] in ordinary_old.get(phase, set())
        counts["extended_aliases"] += key in ordinary[phase]
        affected = row["counterfactual_changed_channels"]
        if affected is not None:
            counts["counterfactuals"] += 1
            counts["counterfactuals_changed"] += affected > 0
    result = defaultdict(dict)
    for (family, phase), counts in sorted(groups.items()):
        result[family][phase] = dict(counts)
    return {"ordinary_distinct_controls": {phase: len(rows) for phase, rows in ordinary.items()},
            "families": dict(result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-zero-at-launch", action="store_true")
    args = parser.parse_args()
    cases = []
    manifest_sha256 = {}
    seen = set()
    for path in args.manifest:
        raw = path.read_bytes()
        manifest_sha256[str(path)] = digest(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            if row["split"] not in ("train", "training", "dev", "development"):
                raise ValueError(f"observation audits require a development or training witness: {row['id']}")
            identity = row["id"], row["replay_sha256"]
            if identity in seen:
                continue
            seen.add(identity)
            cases.extend(classify_cases(row))
    summary = summarize(cases)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "decisions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
    write_json(args.out / "summary.json", {**summary, "manifest_sha256": manifest_sha256,
               "native_sha256": digest(Path(_native.__file__).read_bytes()),
               "runway_quantization_bins": PROFILE_BINS, "distinct_witnesses": len(seen)})
    print(json.dumps(summary), flush=True)
    if args.require_zero_at_launch:
        missing_or_aliased = [
            name for name in AUDITED_FAMILIES
            if summary["families"].get(name, {}).get("launch", {}).get("extended_aliases") != 0
        ]
        if missing_or_aliased:
            parser.exit(1, f"Missing observations or remaining launch aliases: {', '.join(missing_or_aliased)}\n")


if __name__ == "__main__":
    main()
