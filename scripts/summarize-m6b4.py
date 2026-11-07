#!/usr/bin/env python3
"""Compare the archived M6b4 endpoint with M6b3 on shared courses and seeds."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "experiments/m6b3-evidence"
IDENTITY = ("suite", "variant", "course", "mode", "action_seed")


def read(path):
    return json.loads(path.read_text())


def evaluation(directory):
    directory = directory / "after"
    summaries = map(json.loads, (directory / "episodes.jsonl").read_text().splitlines())
    rows = {}
    with gzip.open(directory / "trajectories.jsonl.gz", "rt") as stream:
        for row, trace in zip(summaries, map(json.loads, stream), strict=True):
            key = tuple(row[field] for field in IDENTITY)
            frames = trace["frames"]
            terminal = frames[-1]
            if (key in rows or key != tuple(trace[field] for field in IDENTITY)
                    or (row["outcome"], row["end_tick"], row["end_position"])
                    != (terminal["status"], terminal["tick"], terminal["position"])):
                raise ValueError(f"inconsistent evaluation evidence: {key}")
            row["airborne_strafe"] = Counter(
                after["action"][1] for before, after in zip(frames, frames[1:]) if not before["grounded"]
            )
            rows[key] = row
    return rows


def counts(rows):
    return {mode: [sum(r["native_landing"] for r in rows if r["mode"] == mode),
                   sum(r["mode"] == mode for r in rows)] for mode in ("greedy", "sampled")}


def launch_mean(takeoffs):
    if not takeoffs:
        return None
    return {
        "episodes": len(takeoffs),
        "tick": mean(t["tick"] for t in takeoffs),
        "position_xz": [mean(t["position"][axis] for t in takeoffs) for axis in (0, 2)],
        "distance_to_near_lip": mean(t["distance_to_near_lip"] for t in takeoffs),
        "forward_velocity": mean(t["forward_velocity"] for t in takeoffs),
    }


def movement(rows):
    strafe = sum((r["airborne_strafe"] for r in rows), Counter())
    return {
        "episodes": len(rows),
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "strict_clearances": sum(r["gap_clearance"] for r in rows),
        "valid_takeoffs": sum(r["valid_takeoff"] for r in rows),
        "first_launch_ticks": dict(Counter(r["takeoffs"][0]["tick"] for r in rows if r["takeoffs"])),
        "second_launch_ticks": dict(Counter(r["takeoffs"][1]["tick"] for r in rows if len(r["takeoffs"]) > 1)),
        "airborne_ticks": strafe.total(),
        "airborne_A_D_ticks": [strafe[1], strafe[2]],
    }


def group(before, after, matches):
    prior = [r for r in before.values() if matches(r)]
    current = [r for r in after.values() if matches(r)]
    paired = [(before[key], row) for key, row in after.items() if key in before and matches(row)]
    second_jumps = [(a["takeoffs"][1], b["takeoffs"][1]) for a, b in paired
                    if min(len(a["takeoffs"]), len(b["takeoffs"])) > 1]
    return {
        "landing_m6b3": counts(prior), "landing_m6b4": counts(current),
        "movement_m6b3": movement(prior), "movement_m6b4": movement(current),
        "paired_episodes": dict(Counter(b["mode"] for _, b in paired)),
        "paired_gains": dict(Counter(b["mode"] for a, b in paired if b["native_landing"] and not a["native_landing"])),
        "paired_losses": dict(Counter(a["mode"] for a, b in paired if a["native_landing"] and not b["native_landing"])),
        "paired_second_launch_m6b3": launch_mean([a for a, _ in second_jumps]),
        "paired_second_launch_m6b4": launch_mean([b for _, b in second_jumps]),
    }


def summarize(archive):
    prior, final = (read(path / "after/protocol.json") for path in (BASELINE, archive))
    for field in ("world_seed", "action_seeds", "original_64_seed", "validation_ids", "original_id"):
        if prior[field] != final[field]:
            raise ValueError(f"evaluation protocol differs: {field}")
    before, after = evaluation(BASELINE), evaluation(archive)
    expected = {
        (suite, "original", cid, mode, seed)
        for suite, ids in (("training", final["training_ids"]), ("original", [final["original_id"]]),
                           ("validation", final["validation_ids"]))
        for cid in ids
        for mode, seed in [("greedy", None), *(("sampled", seed) for seed in final["action_seeds"])]
    }
    if after.keys() != expected or before.keys() - after.keys():
        raise ValueError("unexpected final episode identities")

    manifest = {}
    for line in (ROOT / "benchmark/m5b2-v1/manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["split"] in ("training", "validation"):
            case = entry["case"]
            manifest[case["id"]] = (entry["split"], case)
    suites = {"training": final["training_ids"], "original": [final["original_id"]],
              "validation": final["validation_ids"]}
    online = read(archive / "training/windows.json")
    data = {}
    course_columns = ("label", "course_id", "gap", "shift_x", "ticks", "online_landings", "online_episodes",
                      "m6b3_greedy", "m6b3_sampled", "m6b4_greedy", "m6b4_sampled")
    with (archive / "courses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(course_columns)
        for suite, ids in suites.items():
            if any(manifest[cid][0] != ("training" if suite == "original" else suite) for cid in ids):
                raise ValueError(f"unexpected frozen split: {suite}")
            groups = {
                "all": ids, "shared": [cid for cid in ids if cid in prior["training_ids"]],
                "straight": [cid for cid in ids if manifest[cid][1]["course"]["shift_x"] == 0],
                "diagonal": [cid for cid in ids if manifest[cid][1]["course"]["shift_x"] != 0],
                "four_block": [cid for cid in ids if manifest[cid][1]["course"]["gap"] == 4],
            }
            if suite == "training":
                groups["added"] = [cid for cid in ids if cid not in prior["training_ids"]]
            data[suite] = {name: group(before, after, lambda r: r["suite"] == suite and r["course"] in members)
                           for name, members in groups.items() if members}
            for i, cid in enumerate(ids, 1):
                label = "original" if suite == "original" else f"{suite[0].upper()}{i:02d}"
                layout = manifest[cid][1]["course"]
                observed = [w["per_course"][cid] for w in online] if suite == "training" else []
                online_fields = [sum(w[key] for w in observed) for key in ("ticks", "episodes")]
                landings = sum(w["outcomes"].get("success", 0) for w in observed)
                endpoint = group(before, after, lambda r: r["suite"] == suite and r["course"] == cid)
                rates = [f"{wins}/{total}" if total else "" for exp in ("m6b3", "m6b4")
                         for wins, total in endpoint[f"landing_{exp}"].values()]
                writer.writerow([label, cid, layout["gap"], layout["shift_x"],
                                 *([online_fields[0], landings, online_fields[1]] if observed else [""] * 3),
                                 *rates])
    data["original_64"] = {}
    for name, directory in (("m6b3", BASELINE), ("m6b4", archive)):
        results = read(directory / "after/original-64.json")
        data["original_64"][name] = {mode: [row["metrics"]["outcomes"].get("success", 0), row["metrics"]["episodes"]]
                                     for mode, row in results.items()}
    (archive / "comparison.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
