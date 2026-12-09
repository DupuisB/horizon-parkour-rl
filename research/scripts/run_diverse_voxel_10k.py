"""Run the dev and Sealed V3 gate, then size and evaluate the overnight voxel run."""

import argparse
import json
from math import ceil, floor
from pathlib import Path

from diverse_ppo import DEFAULT_V3_SUITE
from diverse_splits import digest
from diverse_voxel_pool import RECEIPT
from run_voxel_campaign import keep_awake, run_blocking
from train_report import write_json


DATASET = Path("artifacts/diverse-plr/dataset")
OUT = Path("artifacts/diverse-voxel-10k")
SOURCE = Path("artifacts/v4-voxel/frozen/voxel.pt")
V3_TRAIN = Path("artifacts/v3-campaign/train/manifest.jsonl")
WINDOW_TICKS = 12 * 2 * 128
GATE_WINDOWS = 192
SEALED_RETENTION = .03
FULL_HOURS = 5
MIN_FULL_HOURS = 4


def read(path):
    return json.loads(path.read_bytes())


def eval_command(args, name, run, select="final", suites=("dev", "held-out", "v3")):
    return ("research/run.py", "evaluate_diverse_ppo", "--dataset", args.dataset,
            "--single-arm", "--plr", run, "--train-pool", args.pool, "--train-pool-receipt", args.receipt,
            "--select", select, "--v3-suite", args.v3_suite, "--out", args.out / name,
            "--seed", 70123, "--samples", 16, "--slots", 16, "--suites", *suites)


def run_and_verify(args, name, command):
    run_blocking(args.out, [(name, command)])
    run_blocking(args.out, [(f"{name}-verify", (*command, "--verify-only"))])


def train_command(args, run, windows, every, *, resume=None):
    cli = ("research/run.py", "diverse_ppo", "--dataset", args.dataset, "--train-pool", args.pool,
           "--train-pool-receipt", args.receipt, "--checkpoint", args.source, "--out", run,
           "--seed", 70122, "--steps", windows * WINDOW_TICKS, "--groups", 12, "--slots", 2,
           "--rollout-steps", 128, "--batch-size", 256, "--layout", "voxel", "--lr", 0.000035,
           "--lr-schedule", "cosine", "--sampler", "plr", "--prior-mode", "none", "--bc-weight", .30,
           "--bc-hard-weight", 4, "--live-kl-weight", 0, "--staged-start-prob", .35,
           "--v3-kl-weight", 3, "--v3-train-manifest", args.v3_train, "--v3-suite", args.v3_suite,
           "--v3-courses-per-family", 16, "--aux-batches", 4, "--checkpoint-every", every, "--dev-samples", 4)
    return (*cli, "--resume", resume) if resume else cli


def gate(args):
    baseline_path = args.out / "baseline-voxel-eval"
    baseline = read(baseline_path / "summary.json")
    if (read(baseline_path / "audit.json")["checkpoint"]["actor_sha256"] != digest(args.source.read_bytes())
            or baseline["v3_suite_sha256"] != digest(args.v3_suite.read_bytes())
            or (baseline["seed"], baseline["samples"], baseline["slots"]) != (70123, 16, 16)):
        raise ValueError("gate requires the unchanged Old Voxel evaluation")
    gate_run = args.out / "gate"
    run_blocking(args.out, [("gate-train", train_command(args, gate_run, GATE_WINDOWS, 48))])
    name = "gate-dev-sealed"
    run_and_verify(args, name, eval_command(args, name, gate_run, suites=("dev", "v3")))
    baseline_v3 = baseline["results"]["v3"]["checkpoint"]["all"]
    evaluation = read(args.out / name / "summary.json")
    tuned_v3 = evaluation["results"]["v3"]["plr"]["all"]
    old_sampled = baseline_v3["sampled"]["solve_rate"]
    gate_sampled = tuned_v3["sampled"]["solve_rate"]
    training = read(gate_run / "summary.json")
    trained = training["final"]["trained_ticks"]
    seconds = training["final"]["wall_seconds"] - training["prepare_seconds"]
    report = {
        "passed": gate_sampled >= old_sampled - SEALED_RETENTION,
        "sealed_v3_sampled_floor": old_sampled - SEALED_RETENTION,
        "old_voxel_sealed_v3": baseline_v3, "gate_sealed_v3": tuned_v3,
        "gate_dev": evaluation["results"]["dev"]["plr"]["all"],
        "train_pool_receipt_sha256": digest(args.receipt.read_bytes()),
        "source_checkpoint_sha256": digest(args.source.read_bytes()),
        "policy_ticks": trained, "training_seconds_through_final_checkpoint": seconds,
        "preprocessing_seconds": training["prepare_seconds"], "policy_ticks_per_second": trained / seconds,
        "peak_working_set_bytes": training["peak_working_set_bytes"],
    }
    write_json(args.out / "gate-decision.json", report, replace=False)
    print(json.dumps(report), flush=True)
    return report


def full(args, report):
    if (not report["passed"] or report["train_pool_receipt_sha256"] != digest(args.receipt.read_bytes())
            or report["source_checkpoint_sha256"] != digest(args.source.read_bytes())):
        raise ValueError("full run requires a passing retention gate on these weights and this pool")
    every = ceil(1_250_000 / WINDOW_TICKS)
    available = FULL_HOURS * 3600 - report["preprocessing_seconds"]
    minimum = MIN_FULL_HOURS * 3600 - report["preprocessing_seconds"]
    rate = report["policy_ticks_per_second"]
    # Prefer the target tick range when it fits the requested wall-time range.
    ticks = max(minimum * rate, min(20_000_000, available * rate))
    windows = floor(ticks / WINDOW_TICKS)
    if windows < 1:
        raise ValueError("measured gate throughput leaves no full-run budget")
    run = args.out / "overnight"
    plan = {"policy_ticks": windows * WINDOW_TICKS, "window_ticks": WINDOW_TICKS,
            "estimated_hours": (windows * WINDOW_TICKS / rate + report["preprocessing_seconds"]) / 3600,
            "checkpoint_every_windows": every, "gate_policy_ticks_per_second": report["policy_ticks_per_second"]}
    if args.resume:
        if read(args.out / "overnight-budget.json") != plan:
            raise ValueError("resume must use the original full-run budget")
        run = args.out / f"overnight-resumed-{args.resume.parent.name}-{args.resume.name}"
    else:
        write_json(args.out / "overnight-budget.json", plan, replace=False)
    print(json.dumps(plan), flush=True)
    run_blocking(args.out, [(run.name, train_command(args, run, windows, every, resume=args.resume))])
    for select in ("best-dev", "final"):
        name = f"overnight-{select}-eval"
        run_and_verify(args, name, eval_command(args, name, run, select))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--v3-suite", type=Path, default=DEFAULT_V3_SUITE)
    parser.add_argument("--v3-train", type=Path, default=V3_TRAIN)
    parser.add_argument("--pool", type=Path, default=OUT / "train-pool-10k")
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--phase", choices=("gate", "full", "both"), default="both")
    parser.add_argument("--resume", type=Path, help="resume the full run from an existing window checkpoint")
    args = parser.parse_args()
    if args.resume and args.phase != "full":
        parser.error("--resume requires --phase full")
    with keep_awake():
        report = gate(args) if args.phase in ("gate", "both") else read(args.out / "gate-decision.json")
        if args.phase in ("full", "both"):
            full(args, report)


if __name__ == "__main__":
    main()
