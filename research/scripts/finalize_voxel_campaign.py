"""Confirm voxel finalists on development, freeze, and run the archived regression suites."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from subprocess import check_output

from campaign_regressions import publish_view
from campaign_results import evaluation_pose_keys, read_results
from freeze_campaign import MATCHED_AUDIT_FIELDS, V3_DEVELOPMENT, check_v3_confirmation, read_audit, v3_targets
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.voxel_observation import VOXEL_LAYOUT
from train_report import write_bytes, write_json
from rank_v3_development import rank_audits
from reflect_joint_policy import reflect_checkpoint
from run_voxel_campaign import V3, json_read, keep_awake, run_blocking
from evaluate_campaign import file_digest


# Keep the legacy freeze roles so the same validator authenticates all three checkpoint files.
V3_ROLES = {"historical": "candidate", "matched_baseline": "matched_baseline"}
V3_FREEZE_SHA256 = "c07d05833c3d3b6bf6e772a004bdf09064d33e82998a4bb25ee7e5912a340004"
REGRESSIONS = {"v3-sealed": (907151983, 100), "v2-final": (302750411, 100),
               "overnight-holdout": (11880381, 256)}


def comparators():
    freeze = V3 / "frozen/selection.json"
    if file_digest(freeze) != V3_FREEZE_SHA256:
        raise ValueError("the original v3 freeze changed")
    source = {row["role"]: row for row in json_read(freeze)["checkpoints"]}
    controls = {}
    for role, previous in V3_ROLES.items():
        row = source[previous]
        path = (freeze.parent / row["path"]).resolve(strict=True)
        if file_digest(path) != row["sha256"]:
            raise ValueError(f"frozen v3 comparator changed: {previous}")
        controls[role] = (path, row["layout"])
    return controls


def evaluate(out, suite, checkpoint, layout, seed, samples, offsets, *, freeze=None):
    args = ("research/run.py", "evaluate_campaign", "--manifest", suite, "--checkpoint", checkpoint, "--layout", layout,
            "--out", out, "--seed", seed, "--samples", samples, "--offsets", offsets, "--offset-samples", 3,
            "--slots", 20, "--ghosts", "none")
    return args if freeze is None else (*args, "--freeze", freeze)


def finalists(out):
    cloning = json_read(out / "cloning-selection.json")
    results = {"bc-compact": cloning["best"]["compact"], "bc-deep": cloning["best"]["deep"],
               "bc-selected": cloning["selected"], "ppo": json_read(out / "ppo/summary.json")["best"]}
    optional = out / "follow-up/summary.json"
    if optional.exists():
        results["follow-up"] = json_read(optional)["best"]
    candidates = {}
    seen = set()
    for name, result in results.items():
        checkpoint = Path(result["checkpoint"])
        identity = file_digest(checkpoint)
        if identity not in seen:
            candidates[name] = (checkpoint, VOXEL_LAYOUT)
            seen.add(identity)
    source = Path(max(results.values(), key=lambda row: row["score"])["checkpoint"])
    folded = out / "reflected-finalist.pt"
    write_json(out / "reflection-export.json", reflect_checkpoint(source, folded), replace=False)
    candidates["folded"] = (folded, VOXEL_LAYOUT)
    return candidates


def confirm(out, candidates, controls):
    dev = out / "development"
    run_blocking(out, [(f"dev-{name}", evaluate(dev / name, V3_DEVELOPMENT, checkpoint, layout, 463025193, 48, 8))
                       for name, (checkpoint, layout) in {**candidates, **controls}.items()])
    ranking = rank_audits([dev / name for name in candidates], "candidate")
    write_json(out / "development-ranking.json", ranking, replace=False)
    return Path(ranking["ranked"][0]["audit"])


def freeze(out, chosen, controls):
    checks = {"candidate": chosen, **{role: out / "development" / role for role in controls}}
    audits = {role: read_audit(path, "matched_baseline" if role == "matched_baseline" else "candidate")
              for role, path in checks.items()}
    reference, summary, _, _ = audits["candidate"]
    poses = evaluation_pose_keys(summary)
    for role, (config, results, checkpoint, _) in audits.items():
        check_v3_confirmation(config, results)
        if (any(config[key] != reference[key] for key in MATCHED_AUDIT_FIELDS)
                or evaluation_pose_keys(results) != poses):
            raise ValueError(f"development evaluation differs for {role}")
        if role in controls and (checkpoint, config["layout"]) != controls[role]:
            raise ValueError(f"development used the wrong frozen comparator for {role}")
    if reference["layout"] != VOXEL_LAYOUT or not JointPolicy.load(audits["candidate"][2]).voxel_encoder:
        raise ValueError("the selected checkpoint must be a spatial voxel actor")

    directory = out / "frozen"
    directory.mkdir(exist_ok=False)
    actors = []
    for role, (config, summary, checkpoint, proof) in audits.items():
        path = directory / "voxel.pt" if role == "candidate" else checkpoint
        if role == "candidate":
            write_bytes(path, checkpoint.read_bytes(), replace=False)
        if file_digest(path) != config["checkpoint_sha256"]:
            raise ValueError(f"frozen bytes differ from development audit for {role}")
        actors.append({"role": role, "path": Path(os.path.relpath(path, directory)).as_posix(),
                       "sha256": config["checkpoint_sha256"], "layout": config["layout"],
                       "temperature": config["temperature"], "development_audit": proof,
                       "development_metrics": v3_targets(summary), "source_checkpoint": str(checkpoint)})
    path = directory / "selection.json"
    write_json(path, {"schema": 1, "frozen_utc": datetime.now(timezone.utc).isoformat(),
                      "git_head": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "development_suite": reference["suite"], "development_seed": reference["seed"],
                      "checkpoints": actors}, replace=False)
    return path


def benchmark(out, binding):
    actors = {row["role"]: (binding.parent / row["path"], row["layout"])
              for row in json_read(binding)["checkpoints"]}
    jobs = []
    for name, (seed, samples) in REGRESSIONS.items():
        suite = out / f"regressions/{name}.json"
        publish_view(name, suite.resolve(), binding.resolve())
        for role, (checkpoint, layout) in actors.items():
            dest = out / f"regressions/{name}/{role}"
            jobs.append((f"{name}-{role}", evaluate(dest, suite, checkpoint, layout, seed, samples, 12, freeze=binding)))
    for role, (checkpoint, layout) in actors.items():
        jobs.append((f"recovery-{role}", ("research/run.py", "audit_campaign_recovery", "--dev", V3_DEVELOPMENT,
                                         "--checkpoint", checkpoint, "--layout", layout,
                                         "--out", out / "recovery" / role,
                                         "--seed", 39283061, "--samples", 32, "--slots", 20)))
    run_blocking(out, jobs)
    for name, (_, samples) in REGRESSIONS.items():
        read_results(out / "regressions" / name, split="regression", samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    with keep_awake():
        controls = comparators()
        chosen = confirm(options.out, finalists(options.out), controls)
        binding = freeze(options.out, chosen, controls)
        benchmark(options.out, binding)


if __name__ == "__main__":
    main()
