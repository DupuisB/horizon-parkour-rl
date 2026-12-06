"""Rank development finalists on a paired full-course and spawn-offset bank."""

import argparse
import json
from pathlib import Path
from statistics import mean

from freeze_campaign import MATCHED_AUDIT_FIELDS, check_v3_confirmation, evaluation_pose_keys, read_audit, v3_targets
from overnight_report import write_json


def ranking_score(targets):
    scores = targets["family_scores"]
    combined = {family: .60 * row["sampled"] + .25 * row["greedy"] + .15 * row["offset_sampled"]
                for family, row in scores.items()}
    unusual = sorted(score for family, score in combined.items() if family != "ordinary")
    score = .55 * mean(unusual) + .25 * mean(unusual[:2]) + .20 * combined["ordinary"]
    return targets["all_families_exceed_early_stop_target"], targets["ordinary_meets_90_percent_target"], score


def rank_audits(directories, role):
    results = []
    protocol = poses = None
    for path in directories:
        config, summary, checkpoint, evidence = read_audit(path.resolve(), role)
        check_v3_confirmation(config, summary)
        fields = {key: config[key] for key in MATCHED_AUDIT_FIELDS}
        keys = evaluation_pose_keys(summary)
        if protocol is None:
            protocol, poses = fields, keys
        elif fields != protocol or keys != poses:
            raise ValueError(f"development trial protocol or poses differ: {path}")
        scores = v3_targets(summary)
        results.append({"audit": str(path.resolve()), "checkpoint": str(checkpoint),
                        "checkpoint_sha256": config["checkpoint_sha256"], "layout": config["layout"],
                        "temperature": config["temperature"], **scores, "score": ranking_score(scores),
                        "evidence": evidence})
    results.sort(key=lambda row: row["score"], reverse=True)
    return {"role": role, "suite": protocol["suite"], "evaluation_seed": protocol["seed"], "ranked": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, action="append")
    parser.add_argument("--role", choices=("candidate", "matched_baseline"), default="candidate")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ranked = rank_audits(args.audit, args.role)
    write_json(args.out, ranked)
    print(json.dumps(ranked["ranked"][0]), flush=True)


if __name__ == "__main__":
    main()
