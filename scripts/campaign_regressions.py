"""Publish read-only benchmark views for matched evaluation of a new freeze."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

from multicourse_policy import geometry
from overnight_report import write_json
from staged_training import PROJECT
from v2_campaign_courses import validate_freeze


BENCHMARKS = {
    "v3-sealed": ("artifacts/v3-campaign/sealed/suite.json",
                  "8ab2ec578bac7ce6b8c1b41fd433047cb1babf17f62baa4d5eda73b73ffa0797"),
    "v2-final": ("artifacts/v2-campaign/final/suite.json",
                 "c6ae3bd830f8ecab32c6e39d4e734150cb1ef89ea5f2282bb2f84a69aeaa4d97"),
    "overnight-holdout": ("artifacts/night/holdout/MANIFEST.sha256",
                          "19a62b1575403016f1a5e4dbf3119dbe514541256d689525494df2242404fd60"),
}


def benchmark_courses(name, relative_to):
    try:
        source, expected_sha256 = BENCHMARKS[name]
    except KeyError as error:
        raise ValueError(f"unknown regression benchmark: {name}") from error
    source = PROJECT / source
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"regression source checksum changed: {source}")
    if source.suffix == ".json":
        rows = json.loads(raw)["courses"]
    else:
        rows = []
        for line in raw.decode().splitlines():
            expected_course_sha256, filename = line.split()
            if not filename.endswith(".course.json"):
                continue
            raw_course = (source.parent / filename).read_bytes()
            if sha256(raw_course).hexdigest() != expected_course_sha256:
                raise ValueError(f"regression course checksum changed: {filename}")
            course = json.loads(raw_course)
            rows.append({"id": course["id"], "path": filename, "course_sha256": expected_course_sha256,
                         "canonical_geometry_sha256": geometry(raw_course), "family": "historical",
                         "difficulty": "benchmark", "tags": ["overnight-holdout"],
                         "jump_count": len(course["route"]["targets"]) + 1})
    return {"name": name, "source_sha256": expected_sha256}, [
        {**row, "path": Path(os.path.relpath(source.parent / row["path"], relative_to)).as_posix()} for row in rows
    ]


def check_benchmark_view(path, manifest):
    benchmark, courses = benchmark_courses(manifest["benchmark"]["name"], path.parent)
    if manifest["benchmark"] != benchmark or manifest["courses"] != courses:
        raise ValueError("regression view differs from the pinned source benchmark")


def publish_view(name, path, freeze_path):
    binding = validate_freeze(freeze_path)
    benchmark, courses = benchmark_courses(name, path.parent)
    manifest = {"schema": 1, "split": "regression", "created_utc": datetime.now(timezone.utc).isoformat(),
                "freeze_sha256": binding["freeze_sha256"], "benchmark": benchmark, "courses": courses}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, manifest, replace=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    publish_view(args.benchmark, args.out.resolve(), args.freeze.resolve(strict=True))


if __name__ == "__main__":
    main()
