"""Bind three development-audited actors before opening the reserved course suite."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory

from campaign_exposure import exposure_path
from campaign_results import evaluation_pose_keys
from campaign_training import FAMILIES, LAYOUT_WIDTHS
from evaluate_campaign import file_digest
from horizon_parkour.research.joint_policy import JointPolicy
from train_report import write_bytes, write_json
from staged_training import PROJECT


LAYOUTS = {"candidate": tuple(layout for layout in LAYOUT_WIDTHS if layout != "clearance"),
           "matched_baseline": ("clearance",),
           "historical": ("clearance",)}
MATCHED_AUDIT_FIELDS = ("suite", "seed", "samples", "slots", "offsets", "offset_samples", "position_radius",
                        "yaw_radius", "physics", "native_sha256", "runner_sha256", "python_sources_sha256",
                        "action_version", "hop_ticks", "tick_control", "dependency_versions")
V3_DEVELOPMENT = PROJECT / "artifacts/v3-campaign/dev/suite.json"


def read_audit(directory, role):
    config_path = directory / "config.json"
    summary_path = directory / "summary.json"
    config = json.loads(config_path.read_bytes())
    summary = json.loads(summary_path.read_bytes())
    if config["suite"]["split"] != "development" or config["layout"] not in LAYOUTS[role]:
        raise ValueError(f"expected a development audit of the {role} with its assigned layout")
    if any(config[key] != 0 for key in ("practice_starts", "prefix_ticks", "training_updates")):
        raise ValueError("development selection requires continuous evaluation")
    if config["offsets"] < 1:
        raise ValueError("development freeze evidence requires spawn stress tests")
    checkpoint = Path(config["checkpoint"]).resolve(strict=True)
    if file_digest(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError(f"development audit checkpoint bytes changed for {role}")
    actor = JointPolicy.load(checkpoint)
    if actor.observation_width != LAYOUT_WIDTHS[config["layout"]]:
        raise ValueError(f"observation width does not match the audited layout for {role}")
    if config["temperature"] != actor.temperature:
        raise ValueError(f"save the calibrated temperature in the {role} and audit that exact checkpoint")
    cases = summary["courses"]
    if len({row["course"] for row in cases}) != len(cases):
        raise ValueError("development audit contains duplicate courses")
    return config, summary, checkpoint, {"config": str(config_path.resolve()), "config_sha256": file_digest(config_path),
                                         "summary": str(summary_path.resolve()), "summary_sha256": file_digest(summary_path)}


def transfer_metrics(summary):
    families = summary["groups"]["family"]
    if set(families) != set(FAMILIES):
        raise ValueError("all development families must be evaluated before the freeze")
    ordinary = families["ordinary"]
    unusual = {family: outcomes["canonical"]["sampled"]["finish_rate"]
               for family, outcomes in families.items() if family != "ordinary"}
    return {"ordinary_sampled_rate": ordinary["canonical"]["sampled"]["finish_rate"],
            "ordinary_greedy_finishes": ordinary["canonical"]["greedy"]["finishes"],
            "ordinary_pose_sampled_rate": ordinary["offset"]["sampled"]["finish_rate"],
            "unusual_sampled_rates": unusual, "unusual_macro_sampled_rate": sum(unusual.values()) / len(unusual),
            "unusual_families_at_15_percent": sum(rate >= .15 for rate in unusual.values())}


def transfer_gates(candidate, baseline, historical):
    rates = candidate["unusual_sampled_rates"]
    return {
        "ordinary_sampled_at_least_90_percent_of_historical": (
            candidate["ordinary_sampled_rate"] >= .9 * historical["ordinary_sampled_rate"]),
        "ordinary_greedy_within_two_courses_of_historical": (
            candidate["ordinary_greedy_finishes"] >= historical["ordinary_greedy_finishes"] - 2),
        "ordinary_offset_at_least_90_percent_of_historical": (
            candidate["ordinary_pose_sampled_rate"] >= .9 * historical["ordinary_pose_sampled_rate"]),
        "four_unusual_families_finish_at_15_percent": candidate["unusual_families_at_15_percent"] >= 4,
        "wall_or_neo_family_finishes_at_15_percent": max(rates["wall_wrap"], rates["neo_left"], rates["neo_right"]) >= .15,
        "low_ceiling_finishes_at_15_percent": rates["low_ceiling"] >= .15,
        "unusual_macro_improves_on_matched_baseline": (
            candidate["unusual_macro_sampled_rate"] > baseline["unusual_macro_sampled_rate"]),
    }


def v3_targets(summary):
    families = summary["groups"]["family"]
    if set(families) != set(FAMILIES):
        raise ValueError("v3 development targets require every route family")
    scores = {}
    for name, outcomes in families.items():
        sampled = outcomes["canonical"]["sampled"]["finish_rate"]
        greedy = outcomes["canonical"]["greedy"]["finish_rate"]
        scores[name] = {"sampled": sampled, "greedy": greedy,
                        "offset_sampled": outcomes["offset"]["sampled"]["finish_rate"],
                        "exceeds_early_stop_target": sampled > .85 and greedy > .80}
    ordinary = scores["ordinary"]
    return {"family_scores": scores, "all_families_exceed_early_stop_target": all(
                score["exceeds_early_stop_target"] for score in scores.values()),
            "ordinary_meets_90_percent_target": min(ordinary["sampled"], ordinary["greedy"]) >= .90}


def check_v3_confirmation(config, summary, fixed_suite=None):
    """Require the frozen development decision to cover the entire fixed v3 bank."""
    path = exposure_path(fixed_suite or V3_DEVELOPMENT)
    audited_suite = config["suite"]
    if (audited_suite["split"] != "development" or exposure_path(audited_suite["path"]) != path
            or audited_suite["sha256"] != file_digest(path)):
        raise ValueError("v3 confirmation requires the fixed full development suite")
    manifest = json.loads(path.read_bytes())
    expected = sorted((row["id"], row["course_sha256"], row["family"], row["jump_count"]) for row in manifest["courses"])
    actual = sorted((row["course"], row["course_sha256"], row["family"], row["stages"]) for row in summary["courses"])
    if expected != actual:
        raise ValueError("v3 confirmation must contain every course in the fixed full development suite")


def freeze(args):
    inputs = {"candidate": args.candidate, "matched_baseline": args.baseline, "historical": args.historical}
    audits = {role: read_audit(directory.resolve(), role) for role, directory in inputs.items()}
    common = audits["candidate"][0]
    candidate_summary = audits["candidate"][1]
    for role, (config, summary, _, _) in audits.items():
        fields = [field for field in MATCHED_AUDIT_FIELDS if config[field] != common[field]]
        if fields:
            raise ValueError(f"development evaluation protocol differs for {role}: {', '.join(fields)}")
        bank = [(row["course"], row["course_sha256"]) for row in summary["courses"]]
        if bank != [(row["course"], row["course_sha256"]) for row in candidate_summary["courses"]]:
            raise ValueError(f"development evaluated courses differ for {role}")
        if args.v3_targets:
            check_v3_confirmation(config, summary)
            if evaluation_pose_keys(summary) != evaluation_pose_keys(candidate_summary):
                raise ValueError(f"development evaluated pose banks differ for {role}")
    historic_selection = json.loads((PROJECT / "artifacts/night/frozen/selection.json").read_bytes())
    if historic_selection["checkpoint_sha256"] != audits["historical"][0]["checkpoint_sha256"]:
        raise ValueError("historical audit must use the unchanged overnight checkpoint")

    metrics = {role: transfer_metrics(summary) for role, (_, summary, _, _) in audits.items()}
    gates = transfer_gates(metrics["candidate"], metrics["matched_baseline"], metrics["historical"])
    robustness = {role: v3_targets(summary) for role, (_, summary, _, _) in audits.items()} if args.v3_targets else None
    if args.require_v3_early_stop and (robustness is None or not robustness["candidate"]["all_families_exceed_early_stop_target"]):
        raise ValueError("early freeze requires every family above 85% sampled and 80% greedy on the fixed full development suite")
    checksums = {config["checkpoint_sha256"] for config, _, _, _ in audits.values()}
    if len(checksums) != len(audits):
        raise ValueError("the three frozen checkpoints must have distinct identities")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as staging:
        entries = []
        for role, (config, _, checkpoint, evidence) in audits.items():
            chosen = checkpoint
            relative = Path(os.path.relpath(checkpoint, args.out)).as_posix()
            if role != "historical":
                relative = f"{role}.pt"
                chosen = Path(staging) / relative
                write_bytes(chosen, checkpoint.read_bytes(), replace=False)
            if file_digest(chosen) != config["checkpoint_sha256"]:
                raise ValueError(f"frozen checkpoint diverges from audited bytes for {role}")
            entries.append({"role": role, "path": relative, "sha256": config["checkpoint_sha256"],
                            "layout": config["layout"], "temperature": config["temperature"],
                            "source_checkpoint": str(checkpoint), "development_audit": evidence})
        manifest = {"schema": 1, "frozen_utc": datetime.now(timezone.utc).isoformat(),
                    "git_head": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                    "development_suite": common["suite"], "development_seed": common["seed"], "development_metrics": metrics,
                    "development_quality_gates": gates, "met_all_gates": all(gates.values()), "checkpoints": entries}
        if robustness is not None:
            manifest["v3_development_targets"] = robustness
        write_json(Path(staging) / "selection.json", manifest, replace=False)
        Path(staging).rename(args.out)
    print(json.dumps({"gates": gates, "checksums": [row["sha256"] for row in entries]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="candidate's independent development audit directory")
    parser.add_argument("--baseline", type=Path, required=True, help="matched baseline's development audit directory")
    parser.add_argument("--historical", type=Path, required=True, help="overnight actor's development audit directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v3-targets", action="store_true",
                        help="verify paired poses and record the v3 per-family thresholds")
    parser.add_argument("--require-v3-early-stop", action="store_true",
                        help="permit a v3 freeze only if every family strictly exceeds the early-stop thresholds")
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
