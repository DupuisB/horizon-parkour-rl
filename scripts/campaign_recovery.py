"""Collect verified ordinary-course recovery traces for matched rehearsal."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from campaign_training import bytes_at, parse_aware
from collect_transition_recovery import run as collect
from multicourse_policy import digest
from overnight_report import write_bytes, write_json, write_text
from staged_training import PROJECT, positive


def load_training(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] not in ("train", "training"):
            raise ValueError("recovery collection only takes training courses")
        if row["family"] == "ordinary":
            rows.setdefault(row["id"], row)
    if not rows:
        raise ValueError("ordinary-course recovery collection has no inputs")
    return rows


def run(args):
    rows = load_training(args.manifest)
    checkpoint = args.checkpoint.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    source, reference, destination = (args.out / name for name in ("source", "teacher", "traces"))
    source.mkdir()
    reference.mkdir()
    write_json(reference / "config.json", {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint.read_bytes()),
                                          "layout": args.layout})
    for row in rows.values():
        sidecar = PROJECT / row["course_file"]
        write_bytes(source / sidecar.name, bytes_at(sidecar, row["course_sha256"]), replace=False)
    collect(SimpleNamespace(audit=reference, course_dir=[source], out=destination, seed=args.seed, samples=args.samples,
                            courses=args.courses, max_keep=args.max_keep, deadline=args.deadline))

    manifest = destination / "manifest.jsonl"
    recovered = []
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            evidence = json.loads(line)
            source_row = rows[evidence["course"]]
            replay = Path(evidence["trace"]).resolve(strict=True)
            replay_file = replay.relative_to(PROJECT).as_posix()
            witness = json.loads(bytes_at(replay, evidence["sha256"]))
            if witness["course"] != source_row["id"] or witness["frames"][-1]["status"] != "success":
                raise ValueError("recovery witness and source course disagree")
            keep = {key: source_row[key] for key in ("id", "split", "family", "source_template", "course_file",
                                                     "course_sha256", "geometry_sha256", "canonical_geometry_sha256",
                                                     "jump_count", "difficulty", "tags", "fall_below_y")}
            recovered.append({**keep, "replay_file": replay_file, "replay_sha256": evidence["sha256"],
                              "native_ticks": evidence["ticks"], "status": "success", "origin": "disturbed_policy",
                              "intervention_after_landing": evidence["intervention_after_landing"],
                              "excluded_imitation_ticks": evidence["excluded_imitation_ticks"]})
    write_text(args.out / "manifest.jsonl", "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in recovered))
    write_json(args.out / "summary.json", {"source_manifest_sha256": digest(args.manifest.read_bytes()),
                                          "checkpoint": str(checkpoint), "layout": args.layout,
                                          "seed": args.seed, "witnesses": len(recovered),
                                          "collection": json.loads((destination / "summary.json").read_bytes())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layout", choices=("clearance", "clearance_3d"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=positive, required=True)
    parser.add_argument("--deadline", type=parse_aware, required=True)
    parser.add_argument("--courses", type=positive, default=96)
    parser.add_argument("--samples", type=positive, default=32)
    parser.add_argument("--max-keep", type=positive, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
