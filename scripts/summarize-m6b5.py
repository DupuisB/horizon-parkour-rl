#!/usr/bin/env python3
"""Verify M6b5 run accounting and compare fixed endpoints on common episode identities."""

from collections import Counter
import csv
import json
from pathlib import Path
import runpy
from statistics import mean
import sys

M6B5 = runpy.run_path(str(Path(__file__).with_name("m6b5.py")))
M6B2 = M6B5["M6B2"]
SUMMARY = runpy.run_path(str(Path(__file__).with_name("summarize-m6b4.py")))
ROOT, read, digest = (M6B5[key] for key in ("ROOT", "read_json", "digest"))
EXPERIMENTS = ("m6b3", "m6b4", "m6b5")


def check_training(archive):
    config, pools, plan, source, prior_ticks = M6B5["configuration"]()
    start, stop = (plan[key] for key in ("source_lifetime_ticks", "final_lifetime_ticks"))
    run = archive / "training"
    windows = read(run / "windows.json")
    metadata = read(run / "training.json")
    provenance = read(run / "provenance.json")
    checkpoint = run / "checkpoints" / f"{stop:09d}.zip"
    protocol = read(archive / "after/protocol.json")
    if (read(run / "config.json") != config or metadata["step"] != stop or protocol["step"] != stop
            or metadata["additional_ticks"] != plan["additional_ticks"]
            or digest(checkpoint) != metadata["checkpoint_sha256"]
            or metadata["checkpoint_sha256"] != protocol["checkpoint_sha256"]
            or provenance["source_checkpoint_sha256"] != digest(source)
            or provenance["segment_seed"] != plan["segment_seed"] or provenance["working_tree_dirty"]
            or provenance["start_step"] != start or provenance["stop_at"] != stop
            or provenance["plan_sha256"] != M6B2["plan_digests"](M6B5["PLAN"], M6B5["CONTINUATION"])):
        raise ValueError("unexpected continuation configuration or checkpoint")
    for name, expected in protocol["evidence_sha256"].items():
        if digest(archive / "after" / name) != expected:
            raise ValueError(f"invalid inference artifact checksum: {name}")
    initial_updates, final_updates = (metadata[f"{stage}_ppo_epoch_updates"] for stage in ("initial", "final"))
    rollout, window_size = provenance["rollout_ticks"], provenance["metrics_window_ticks"]
    model = M6B5["TRAINER"]["TimedPPO"].load(checkpoint, device="cpu")
    adam = M6B5["adam_steps"](model)
    if (rollout != 2048 or model.num_timesteps != stop or model._n_updates != final_updates
            or (initial_updates, final_updates) != (768, 1536) or adam != [12288] * 12
            or M6B2["GENERAL"]["policy_state_digest"](model) != protocol["policy_state_sha256"]):
        raise ValueError("unexpected final policy or Adam state")
    diagnostic = read(run / "diagnostic-checkpoints.json")
    ancestor = start - plan["prior_branch_ticks"]
    for row, branch in zip(diagnostic, plan["diagnostic_branch_ticks"], strict=True):
        step = ancestor + branch
        if (row["step"] != step or row["additional_ticks"] != step - start
                or row["ppo_epoch_updates"] != initial_updates + (step - start) // rollout * config["ppo"]["n_epochs"]):
            raise ValueError("unexpected diagnostic checkpoint step")
        local = run / "checkpoints" / f"{step:09d}.zip"
        if local.exists() and digest(local) != row["checkpoint_sha256"]:
            raise ValueError("invalid diagnostic checkpoint checksum")
    course_ticks = Counter()
    for step, window in zip(range(start + window_size, stop + 1, window_size), windows, strict=True):
        rows = window["per_course"]
        outcomes = Counter()
        for row in rows.values():
            outcomes.update(row["outcomes"])
        if (window["step"] != step or window["timesteps"] != window_size or outcomes != window["outcomes"]
                or window["episodes"] != outcomes.total() or window["episodes"] != sum(r["episodes"] for r in rows.values())
                or any(sum(axis) != window_size for axis in window["action_counts"])
                or window["last_update"]["n_updates"] != initial_updates + (step - start) // rollout * config["ppo"]["n_epochs"]
                or rows.keys() != prior_ticks.keys()):
            raise ValueError(f"invalid training-window accounting: {step}")
        for slot, pool in enumerate(pools):
            if (sum(rows[cid]["ticks"] for cid in pool) != window_size // len(pools)
                    or any(rows[cid]["slot"] != slot for cid in pool)):
                raise ValueError(f"invalid slot accounting: {step}, {slot}")
        course_ticks.update({cid: row["ticks"] for cid, row in rows.items()})
    cumulative = course_ticks + prior_ticks
    for pool in pools:
        totals = [cumulative[cid] for cid in pool]
        if sum(totals) != plan["final_branch_ticks"] // len(pools) or max(totals) - min(totals) > config["episode"]["max_ticks"]:
            raise ValueError("invalid cumulative scheduler balance")
    print(f"Verified {len(windows)} training windows, {sum(course_ticks.values())} additional ticks, "
          f"{sum(cumulative.values())} branch ticks, and 12 final Adam entries at step {adam[0]}.")


def paired(before, after):
    pairs = [(before[key], row) for key, row in after.items() if key in before]
    takeoffs = [(a["takeoffs"][1], b["takeoffs"][1]) for a, b in pairs if min(len(a["takeoffs"]), len(b["takeoffs"])) > 1]
    both_short = [(a, b) for a, b in pairs if a["failure"] == b["failure"] == "insufficient_forward_reach"]

    def launches(rows):
        return {**SUMMARY["launch_mean"](rows), "lateral_velocity": mean(row["lateral_velocity"] for row in rows)} if rows else None

    return {
        "episodes": len(pairs),
        "gains": Counter(b["mode"] for a, b in pairs if b["native_landing"] and not a["native_landing"]),
        "losses": Counter(a["mode"] for a, b in pairs if a["native_landing"] and not b["native_landing"]),
        "failure_transitions": Counter(f"{a['failure'] or 'landing'} -> {b['failure'] or 'landing'}" for a, b in pairs),
        "second_launch_before": launches([a for a, _ in takeoffs]),
        "second_launch_after": launches([b for _, b in takeoffs]),
        "paired_forward_misses": len(both_short),
        "mean_shortfall_before_after": [mean(pair[i]["last_excursion_shortfall_at_height"] for pair in both_short)
                                        for i in (0, 1)] if both_short else None,
    }


def summarize(archive):
    check_training(archive)
    directories = {**{name: ROOT / f"experiments/{name}-evidence" for name in EXPERIMENTS[:2]}, "m6b5": archive}
    protocols = {name: read(path / "after/protocol.json") for name, path in directories.items()}
    prior, final = (protocols[name] for name in ("m6b4", "m6b5"))
    shared_fields = ("world_seed", "action_seeds", "original_64_seed", "validation_ids", "original_id", "validation_sha256")
    for protocol in protocols.values():
        if any(protocol[field] != final[field] for field in shared_fields):
            raise ValueError("evaluation protocols differ")
    if prior["training_ids"] != final["training_ids"]:
        raise ValueError("M6b4 and M6b5 training course order differs")
    suites = {"training": final["training_ids"], "original": [final["original_id"]], "validation": final["validation_ids"]}
    expected = {(suite, "original", cid, mode, seed) for suite, ids in suites.items() for cid in ids
                for mode, seed in [("greedy", None), *(("sampled", s) for s in final["action_seeds"])]}
    rows = {name: SUMMARY["evaluation"](path) for name, path in directories.items()}
    if (rows["m6b4"].keys() != expected or rows["m6b5"].keys() != expected
            or rows["m6b3"].keys() - expected or len(rows["m6b3"]) != 261):
        raise ValueError("unexpected endpoint episode identities")
    manifest = {entry["case"]["id"]: entry for entry in map(json.loads, (M6B2["FROZEN"] / "manifest.jsonl").read_text().splitlines())
                if entry["split"] in ("training", "validation")}
    layouts = {cid: manifest[cid]["case"]["course"] for ids in suites.values() for cid in ids}
    online = {name: read(path / "training/windows.json") for name, path in directories.items()}
    result = {}
    columns = ["label", "course_id", "gap", "shift_x"]
    for exp in (*EXPERIMENTS, "branch_total"):
        columns.extend(f"{exp}_{field}" for field in ("ticks", "online_landings", "online_episodes"))
    columns.extend(f"{exp}_{mode}" for exp in EXPERIMENTS for mode in ("greedy", "sampled"))
    with (archive / "courses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for suite, ids in suites.items():
            if any(manifest[cid]["split"] != ("training" if suite == "original" else suite) for cid in ids):
                raise ValueError(f"unexpected frozen split: {suite}")
            groups = {"all": ids, "straight": [cid for cid in ids if layouts[cid]["shift_x"] == 0],
                      "diagonal": [cid for cid in ids if layouts[cid]["shift_x"] != 0],
                      "four_block": [cid for cid in ids if layouts[cid]["gap"] == 4]}
            if suite == "training":
                shared = protocols["m6b3"]["training_ids"]
                groups.update(shared=shared, added=[cid for cid in ids if cid not in shared])
            result[suite] = {}
            for group, members in groups.items():
                if not members:
                    continue
                selected = {name: {key: r for key, r in records.items() if key[0] == suite and key[2] in members}
                            for name, records in rows.items()}
                result[suite][group] = {
                    **{name: {"landing": SUMMARY["counts"](list(episodes.values())),
                              "movement": SUMMARY["movement"](list(episodes.values()))}
                       for name, episodes in selected.items()},
                    **{f"{name}_to_m6b5": paired(selected[name], selected["m6b5"]) for name in EXPERIMENTS[:2]},
                }
            for i, cid in enumerate(ids, 1):
                label = "original" if suite == "original" else f"{suite[0].upper()}{i:02d}"
                exposures, landings = [], []
                for name in EXPERIMENTS:
                    courses = [w["per_course"][cid] for w in online[name] if cid in w["per_course"]]
                    exposures.append([sum(w["ticks"] for w in courses), sum(w["outcomes"].get("success", 0) for w in courses),
                                      sum(w["episodes"] for w in courses)] if courses else [None] * 3)
                    selected = [r for key, r in rows[name].items() if key[0] == suite and key[2] == cid]
                    landings.extend(f"{wins}/{total}" if total else "" for wins, total in SUMMARY["counts"](selected).values())
                exposures.append([a + b for a, b in zip(*exposures[1:], strict=True)] if suite == "training" else [None] * 3)
                writer.writerow([label, cid, layouts[cid]["gap"], layouts[cid]["shift_x"],
                                 *(v for exposure in exposures for v in exposure), *landings])
    result["original_64"] = {}
    for name, path in directories.items():
        results = read(path / "after/original-64.json")
        result["original_64"][name] = {mode: [r["metrics"]["outcomes"].get("success", 0), r["metrics"]["episodes"]]
                                      for mode, r in results.items()}
    (archive / "comparison.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("Verified 477 matched M6b4/M6b5 episode summaries and traces and 261 shared M6b3 episode identities.")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
