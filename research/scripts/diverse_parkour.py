"""Generate, verify, and export a diverse, Horizon-witnessed Course v1 batch."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

from diverse_parkour_generator import Bank, Slot, candidate, restore_plan
from generate_training_routes import DEFAULT_RESOURCES, ROOT
from horizon_parkour import ACTION_VERSION, Resources
from parkour_course_oracle import REQUIRED, Receipt, Rejected, assess, coverage, require_coverage


DEFAULT_ROOT = ROOT / "artifacts/diverse-generator"
_bank = None
_resources = None


def initialise(resource_path: Path) -> None:
    global _bank, _resources
    _bank = Bank()
    _resources = Resources(str(resource_path))


def course_bytes(course: dict) -> bytes:
    # Keep each block on its own line so exported large courses stay easy to inspect.
    body = []
    for key, value in course.items():
        encoded = json.dumps(value, separators=(", ", ": "))
        if key == "blocks":
            encoded = "[\n" + ",\n".join("    " + json.dumps(block) for block in value) + "\n  ]"
        body.append(f"  {json.dumps(key)}: {encoded}")
    return ("{\n" + ",\n".join(body) + "\n}\n").encode()


def receipt_data(receipt: Receipt) -> dict:
    return {"jumps": [list(pair) for pair in receipt.jumps], "constrained": receipt.constrained,
            "shortcut_trials": receipt.shortcut_trials, "buckets": {k: sorted(v) for k, v in receipt.buckets.items()}}


def write_json(path: Path, data: dict) -> None:
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def generate_slot(job: tuple[int, int, Slot, bool], *, start_attempt=0) -> tuple[dict | None, bytes | None, list[dict]]:
    if _bank is None or _resources is None:
        raise RuntimeError("generation worker has not loaded its recipe bank and Horizon resources")
    seed, ordinal, slot, fast = job
    failures = []
    for attempt in range(start_attempt, 3 if fast else 8):
        try:
            publication, course = candidate(slot, seed, ordinal, attempt, _bank, _resources, fast=fast)
        except Rejected as error:
            failures.append({"slot": ordinal, "case": slot.recipe, "attempt": attempt, "code": error.code,
                             "detail": str(error)})
            continue
        raw = course_bytes(course)
        return {
            "course": f"courses/{slot.label}/{course['id']}.json", "sha256": sha256(raw).hexdigest(),
            "case": slot.recipe, "slot": ordinal, "attempt": attempt, "preview": slot.preview,
            "plan": asdict(publication.plan), "actions": publication.actions, "receipt": receipt_data(publication.receipt),
        }, raw, failures
    return None, None, failures


def verify_row(row: dict, raw: bytes, resources) -> Receipt:
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"course digest changed: {row['course']}")
    receipt = assess(json.loads(raw), restore_plan(row["plan"]), row["actions"], resources)
    if receipt_data(receipt) != row["receipt"]:
        raise ValueError(f"oracle receipt changed: {row['course']}")
    return receipt


def verify_job(job: tuple[Path, dict]) -> Receipt:
    folder, row = job
    if _resources is None:
        raise RuntimeError("verification worker has not loaded Horizon resources")
    return verify_row(row, (folder / row["course"]).read_bytes(), _resources)


def gap_cells(plan: dict) -> set[str]:
    found = set()
    for source, target in zip(plan["pads"], plan["pads"][1:]):
        ax, ay, az = source[-1]
        bx, by, bz = target[0]
        major, minor = sorted((max(0, abs(bx - ax) - 1), max(0, abs(bz - az) - 1)), reverse=True)
        found.add(f"{major}x{minor}-dy{by - ay:+d}".replace("+", "p"))
    return found


def progress(receipts: list[Receipt], requested: int, failures: Counter, gaps: set[str]) -> dict:
    counts = coverage(receipts)
    required_gaps = Bank().gap_recipes.keys()
    return {
        "requested": requested, "published": len(receipts), "rejected_candidates": dict(failures),
        "drills": sum(len(r.jumps) <= 2 for r in receipts),
        "courses": sum(6 <= len(r.jumps) <= 12 for r in receipts),
        "jumps": sum(len(r.jumps) for r in receipts), "verified_obstacles": sum(r.constrained for r in receipts),
        "with_obstacles": sum(r.constrained > 0 for r in receipts),
        "shortcut_trials": sum(r.shortcut_trials for r in receipts),
        "verified_gap_cells": sorted(gaps),
        "missing_measured_gaps": sorted(required_gaps - gaps),
        "coverage": {axis: dict(sorted(buckets.items())) for axis, buckets in counts.items()},
        "missing_required": {axis: sorted(REQUIRED[axis] - buckets.keys()) for axis, buckets in counts.items()},
    }


def print_summary(summary: dict) -> None:
    print(f"Published {summary['published']}/{summary['requested']}, {summary['drills']} drills, "
          f"{summary['courses']} courses, {summary['verified_obstacles']} verified obstacle modifiers, "
          f"{summary['shortcut_trials']} targeted shortcut trials.")
    for axis, found in summary["coverage"].items():
        missing = summary["missing_required"][axis]
        print(f"{axis:18} {len(REQUIRED[axis]) - len(missing):2}/{len(REQUIRED[axis]):2} required; "
              f"{len(found):2} measured buckets" + (f"; missing {', '.join(missing)}" if missing else ""))
    if summary["rejected_candidates"]:
        print(f"Rejected candidates {summary['rejected_candidates']}")
    print(f"Previously witnessed gap/elevation cells still missing: {len(summary['missing_measured_gaps'])}")


def require_gap_coverage(summary: dict) -> None:
    if summary["missing_measured_gaps"]:
        raise Rejected("coverage", f"missing measured gap/elevation cells {summary['missing_measured_gaps']}")


def record_batch(folder: Path, seed: int, slots: list[Slot], results, *, fast: bool) -> None:
    receipts = []
    failures = []
    gaps = set()
    with (folder / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as manifest:
        for row, raw, rejected in results:
            failures.extend(rejected)
            if row is None:
                continue
            path = folder / row["course"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            manifest.write(json.dumps(row, separators=(",", ":")) + "\n")
            result = row["receipt"]
            gaps.update(gap_cells(row["plan"]))
            receipts.append(Receipt(tuple((start, end) for start, end in result["jumps"]), result["constrained"], result["shortcut_trials"],
                                    {k: set(v) for k, v in result["buckets"].items()}))
    stats = progress(receipts, len(slots), Counter(f["code"] for f in failures), gaps)
    run = {"seed": seed, "fast": fast, "action_version": ACTION_VERSION, **stats,
           "diagnostic_samples": failures[:30]}
    write_json(folder / "summary.json", run)
    print_summary(stats)
    if len(receipts) != len(slots):
        raise ValueError("one or more quota slots were exhausted; see summary.json")
    if not fast:
        require_coverage(receipts)
        require_gap_coverage(stats)


def load_manifest(folder: Path) -> list[dict]:
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({row["course"] for row in rows}) != len(rows) or len({row["slot"] for row in rows}) != len(rows):
        raise ValueError("manifest contains duplicate course paths or quota slots")
    return rows


def export_preview(folder: Path, output: Path) -> None:
    rows = [row for row in load_manifest(folder) if row["preview"]]
    if not 35 <= len(rows) <= 45:
        raise ValueError(f"preview requires 35–45 certified entries, found {len(rows)}")
    output.mkdir(parents=True, exist_ok=False)
    groups = Counter()
    for row in rows:
        relative = Path(row["course"])
        source = folder / relative
        if sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"preview source changed: {source}")
        group = relative.parent.name
        target = output / group / relative.name
        target.parent.mkdir(exist_ok=True)
        copyfile(source, target)
        groups[group] += 1
    print(f"Exported {len(rows)} certified Course v1 files in {len(groups)} mechanic groups.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify", "preview"))
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "batch")
    parser.add_argument("--preview-root", type=Path, default=DEFAULT_ROOT / "preview")
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--seed", type=int, default=70119)
    parser.add_argument("--count", type=int, help="default is 140, or 12 with --fast")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.count is None:
        args.count = 12 if args.fast else 140
    if ACTION_VERSION != 7 or args.workers < 1 or args.seed < 0 or args.count < 1:
        parser.error("Action v7, positive workers/count, and a nonnegative seed are required")
    if args.command == "preview":
        export_preview(args.out, args.preview_root)
        return
    if args.command == "verify":
        rows = load_manifest(args.out)
        summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
        jobs = [(args.out, row) for row in rows]
        if args.workers == 1:
            initialise(args.resources)
            receipts = [verify_job(job) for job in jobs]
        else:
            with ProcessPoolExecutor(args.workers, initializer=initialise, initargs=(args.resources,)) as workers:
                receipts = list(workers.map(verify_job, jobs))
        if len(receipts) != summary["requested"]:
            raise ValueError("the manifest does not fill the requested quota")
        stats = progress(receipts, summary["requested"], Counter(summary["rejected_candidates"]),
                         set().union(*(gap_cells(row["plan"]) for row in rows)))
        if not summary["fast"]:
            require_coverage(receipts)
            require_gap_coverage(stats)
        print_summary(stats)
        return
    if not args.fast and args.count < 100:
        parser.error("use --fast for a smoke batch or request at least 100 courses for quota verification")
    if args.fast and args.count > 12:
        parser.error("the smoke batch has 12 named test slots")
    args.out.mkdir(parents=True, exist_ok=False)
    slots = Bank().slots(args.count, args.seed, fast=args.fast)
    jobs = [(args.seed, i, slot, args.fast) for i, slot in enumerate(slots)]
    if args.workers == 1:
        initialise(args.resources)
        record_batch(args.out, args.seed, slots, map(generate_slot, jobs), fast=args.fast)
    else:
        with ProcessPoolExecutor(args.workers, initializer=initialise, initargs=(args.resources,)) as workers:
            record_batch(args.out, args.seed, slots, workers.map(generate_slot, jobs), fast=args.fast)


if __name__ == "__main__":
    main()
