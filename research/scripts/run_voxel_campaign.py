"""Run the v4 encoder ablation and native PPO with development-only selection."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

from train_report import write_json
from staged_training import log, positive


V3 = Path("artifacts/v3-campaign")
DEV = V3 / "dev/suite-tune.json"
TEACHER = Path("artifacts/v2-campaign/frozen/matched_baseline.pt")
ENCODERS = ("compact", "deep")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@contextmanager
def keep_awake():
    if sys.platform != "win32":
        yield
        return
    execution_state = ctypes.windll.kernel32.SetThreadExecutionState
    execution_state.argtypes = (ctypes.c_uint,)
    execution_state.restype = ctypes.c_uint
    continuous = 0x80000000
    if not execution_state(continuous | 1):
        raise OSError("could not request that Windows stay awake for the campaign")
    try:
        yield
    finally:
        execution_state(continuous)


def run_blocking(out, commands):
    """Run independent arms concurrently and wait on their process handles."""
    logs = out / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        processes = []
        for name, args in commands:
            command = [sys.executable, *map(str, args)]
            log(logs / "commands.jsonl", {"name": name, "command": command,
                                         "utc": datetime.now(timezone.utc).isoformat()})
            output = stack.enter_context((logs / f"{name}.log").open("xb"))
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                       creationflags=CREATE_NO_WINDOW)
            processes.append((name, process))
        status = {name: process.wait() for name, process in processes}
        log(logs / "worker-exits.jsonl", {"utc": datetime.now(timezone.utc).isoformat(), "exits": status})
    if any(status.values()):
        raise RuntimeError(f"worker did not exit successfully: {status}")


def deadline(minutes):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def json_read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def common(dataset):
    return ("--dataset", dataset, "--dev", DEV, "--layout", "voxel", "--eval-seed", 54380723,
            "--samples", 20, "--slots", 16, "--ordinary-fraction", .59,
            "--challenge-emphasis", 4.2, "--launch-emphasis", 1.6, "--reflection-weight", .13)


def train_clone(args):
    end = deadline(args.clone_minutes)
    run_blocking(args.out, [
        (f"clone-{encoder}", (
            "research/run.py", "campaign_training", "clone", *common(args.dataset), "--voxel-encoder", encoder,
            "--out", args.out / f"clone-{encoder}", "--deadline", end, "--parent", TEACHER, "--seed", 7733204,
            "--epochs", args.clone_epochs, "--every", 4, "--examples-per-epoch", args.examples_per_epoch,
            "--minibatch", 512, "--hidden-width", 128, "--lr", .0006, "--distill", .30, "--jump-loss", .13,
            "--temperatures", .7, .85, 1.0,
        ))
        for encoder in ENCODERS
    ])
    histories = {encoder: jsonl(args.out / f"clone-{encoder}/evaluations.jsonl") for encoder in ENCODERS}
    visited = [{row["counter"] for row in histories[encoder] if row["counter"]} for encoder in ENCODERS]
    candidates = set.intersection(*visited)
    if not candidates:
        raise ValueError("cloning arms have no shared evaluation after epoch zero")
    draws = {
        encoder: {row["epoch"]: row["samples"] for row in jsonl(args.out / f"clone-{encoder}/updates.jsonl")}
        for encoder in ENCODERS
    }
    complete = [counter for counter in sorted(candidates) if all(
        draws[encoder].get(i) == args.examples_per_epoch for encoder in ENCODERS for i in range(1, counter + 1)
    )]
    if not complete:
        raise ValueError("no paired cloning checkpoints with complete equal draw counts")
    best = {encoder: max((row for row in histories[encoder] if row["counter"] in complete),
                         key=lambda row: row["score"]) for encoder in ENCODERS}
    winner = max(best, key=lambda encoder: best[encoder]["score"])
    selected = best[winner]
    calibration = args.out / f"clone-{winner}/calibration.jsonl"
    if calibration.exists():
        same_checkpoint = [row for row in jsonl(calibration) if row["counter"] == selected["counter"]]
        selected = max([selected, *same_checkpoint], key=lambda row: row["score"])
    write_json(args.out / "cloning-selection.json",
               {"shared_complete_epochs": complete, "best": best, "selected": selected, "encoder": winner},
               replace=False)
    return selected


def train_ppo(args, name, start, minutes, *, focus=None):
    command = (
        "research/run.py", "campaign_ppo", *common(args.dataset), "--deadline", deadline(minutes),
        "--checkpoint", start["checkpoint"], "--out", args.out / name,
        "--seed", 86851081 if focus is None else 95721107, "--windows", 2600,
        "--every", 100, "--rotate", 12, "--groups", 20, "--training-slots", 4,
        "--live-ordinary-fraction", .48, "--lookback", 2, "--lr", .000012, "--entropy", .0011,
        "--progress", .05, "--unusual-progress-scale", .41, "--landing", .18, "--fall", .18, "--launch", .11,
        "--practice-probability", .74, "--obstacle-practice", .92, "--practice-group-fraction", .30,
        "--practice-approach-prefixes", "--minimum-course-jumps", 4, "--arrival-disturbance", .22,
        "--arrival-scope", "obstacles", "--aux-batches", 7, "--aux-lr", .000020, "--teacher", TEACHER,
        "--distill", .72, "--prior-kl", .60, "--live-prior-kl", .40, "--final-lr-scale", .40,
        "--spawn-jitter-scale", 1.25, "--critic-warmup", 8,
    )
    if focus is not None:
        command += ("--focus-family", focus, "--focus-fraction", .50)
    run_blocking(args.out, [(name, command)])
    return json_read(args.out / name / "summary.json")["best"]


def recovery_focus(result):
    """Require repeated misses at an annotated obstacle before spending the follow-up."""
    ordinary = result["family_scores"]["ordinary"][0]
    diagnostics = {}
    for family in ("beam_takeoff", "neo_left", "neo_right"):
        courses = [row for row in result["courses"] if row["family"] == family and row["challenge_jump"]]
        entries = sum(row["sampled_attempts"] if row["challenge_jump"] == 1
                      else row["reached"][row["challenge_jump"] - 2] for row in courses)
        losses = sum(row["jump_lost"][row["challenge_jump"] - 1] for row in courses)
        finishes = result["family_scores"][family][0]
        rate = losses / entries if entries else 0.
        diagnostics[family] = {"sampled_finish_rate": finishes, "obstacle_entries": entries,
                               "obstacle_losses": losses, "obstacle_loss_rate": rate,
                               "eligible": entries >= 30 and rate >= .25 and ordinary - finishes >= .18}
    eligible = [family for family, row in diagnostics.items() if row["eligible"]]
    focus = max(eligible, key=lambda family: diagnostics[family]["obstacle_loss_rate"], default=None)
    return {"ordinary_sampled_finish_rate": ordinary, "families": diagnostics, "focus": focus}


def get_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--clone-minutes", type=positive, default=52)
    parser.add_argument("--clone-epochs", type=positive, default=36)
    parser.add_argument("--examples-per-epoch", type=positive, default=384000)
    parser.add_argument("--ppo-minutes", type=positive, default=108)
    parser.add_argument("--follow-up-minutes", type=positive, default=50)
    return parser.parse_args()


def main():
    args = get_options()
    with keep_awake():
        selected = train_clone(args)
        refined = train_ppo(args, "ppo", selected, args.ppo_minutes)
        start = max((selected, refined), key=lambda row: row["score"])
        focus = recovery_focus(start)
        write_json(args.out / "follow-up-decision.json", {"checkpoint": start["checkpoint"], **focus}, replace=False)
        if focus["focus"]:
            train_ppo(args, "follow-up", start, args.follow_up_minutes, focus=focus["focus"])


if __name__ == "__main__":
    main()
