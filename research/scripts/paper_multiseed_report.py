"""Audit benchmark artifacts and write seed-level receipts for the final report."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
import shutil

import numpy as np

from paper_multiseed import (
    BASELINES, COURSES, DEFAULT_ROOT, HORIZON_PIN, METHODS, PILOT_COURSES, PILOT_METHODS, PILOT_SEED, POLICY_SEED,
    ROOT, SAMPLED, SEEDS, WORLD_SEED, expected_runs, file_hash, run_path, schedule, write_json,
)
from paper_multiseed_methods import A2C_RECIPES, SLOTS


METRICS = ("completion", "mean_finish_ticks", "route_progress", "shaped_return", "sparse_return")
LABELS = {"random": "Random", "scripted": "Scripted", "reinforce": "REINFORCE", "a2c": "A2C",
          "ppo": "PPO", "ppo-sparse": "PPO sparse"}
PILOT_LABELS = {**LABELS, "a2c-adam-entropy": "A2C Adam (entropy 0.015)",
                "a2c-adam": "A2C Adam (entropy 0)", "a2c-rmsprop": "A2C RMSprop (entropy 0)"}
BOOTSTRAP_SEED = 35410
BOOTSTRAP_DRAWS = 20_000
# Two-sided 95% Student t critical values for 1 through 9 degrees of freedom.
T95 = (0, 12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004, 2.262157)


def describe(values):
    data = np.array([value for value in values if value is not None], dtype=float)
    n = len(data)
    if not n:
        return {"n": 0, "mean": None, "se": None, "bootstrap_ci95": None, "t_ci95": None}
    mean = float(data.mean())
    if n == 1:
        return {"n": n, "mean": mean, "se": None, "bootstrap_ci95": None, "t_ci95": None}
    se = float(data.std(ddof=1) / sqrt(n))
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    ci = np.quantile(data[draws].mean(axis=1), [0.025, 0.975]).tolist()
    half_width = T95[n - 1] * se
    return {"n": n, "mean": mean, "se": se, "bootstrap_ci95": ci,
            "t_ci95": [mean - half_width, mean + half_width]}


def sign_flip_p(differences):
    data = np.asarray(differences, dtype=float)
    signs = np.array(list(product((-1, 1), repeat=len(data))))
    observed = abs(data.sum())
    return float(np.mean(np.abs(signs @ data) >= observed - 1e-12))


def holm(rows):
    lower = 0.0
    for index, row in enumerate(sorted(rows, key=lambda item: item["p_sign_flip"])):
        lower = min(1.0, max(lower, (len(rows) - index) * row["p_sign_flip"]))
        row["p_holm"] = lower


def overlap(left, right):
    return max(left[0], right[0]) <= min(left[1], right[1])


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def episode_metrics(rows):
    finishes = [row["ticks"] for row in rows if row["status"] == "success"]
    return {
        "attempts": len(rows), "finishes": len(finishes), "completion": len(finishes) / len(rows),
        "mean_finish_ticks": sum(finishes) / len(finishes) if finishes else None,
        **{key: sum(row[key] for row in rows) / len(rows) for key in METRICS[2:]},
    }


def audit_run(root, manifest, course, method, seed):
    path = run_path(root, course, method, seed)
    meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
    ticks = manifest["checkpoints"]
    shaped = course["shaped"]
    checked((meta["course"], meta["method"], meta["seed"], meta["ticks"], meta["evaluation_profile"],
             meta["training_profile"]) == (course["name"], method, seed, ticks, shaped,
                                            course["sparse"] if method == "ppo-sparse" else shaped), path)
    for name, key in (("checkpoints.jsonl", "checkpoints_sha256"), ("episodes.jsonl", "episode_sha256")):
        checked(file_hash(path / name) == meta[key], f"{path}: {name} digest mismatch")
    windows = load_jsonl(path / "checkpoints.jsonl")
    checked([window["tick"] for window in windows] == ticks, f"{path}: checkpoint schedule mismatch")
    a2c_steps = None
    if manifest["schema"] == 2:
        a2c = manifest["hyperparameters"]["a2c"]
        if method == "a2c":
            a2c_steps = a2c["n_steps"]
        elif method.startswith("a2c-"):
            a2c_steps = a2c[method.removeprefix("a2c-")]["n_steps"]
    by_tick = defaultdict(list)
    for row in load_jsonl(path / "episodes.jsonl"):
        checked(row["status"] in ("success", "fell", "truncated"), f"{path}: invalid episode status")
        checked((row["status"] == "success") == bool(row["goal_landings"]), f"{path}: finish inconsistency")
        max_ticks = course["profiles"][shaped]["task"]["max_ticks"]
        checked(1 <= row["ticks"] <= max_ticks and (row["status"] != "truncated" or row["ticks"] == max_ticks),
                f"{path}: invalid episode duration")
        checked(0 <= row["route_progress"] <= 1 and all(isfinite(row[key]) for key in METRICS[2:]),
                f"{path}: invalid episode metrics")
        checked(isclose(row["shaped_return"], sum(row["reward_components"].values()), abs_tol=1e-10),
                f"{path}: shaped reward components do not sum")
        by_tick[row["checkpoint_tick"]].append(row)
    checked(sorted(by_tick) == ticks, f"{path}: evaluation schedule mismatch")
    receipts = []
    for window in windows:
        tick = window["tick"]
        if method in BASELINES:
            checked(window["training_ticks"] == 0 and window["checkpoint"] is None, f"{path}: baseline trained")
        else:
            suffix = "pt" if method == "reinforce" else "zip"
            name = f"{tick:08d}.{suffix}"
            checked(window["training_ticks"] == tick and window["checkpoint"] == name and
                    file_hash(path / name) == window["checkpoint_sha256"], f"{path}: invalid model checkpoint")
        if a2c_steps:
            rollout_ticks = manifest["hyperparameters"]["slots"] * a2c_steps
            checked(not tick % rollout_ticks and window["training_metrics"]["optimizer_updates"] == tick // rollout_ticks,
                    f"{path}: A2C optimizer update count mismatch at {tick} ticks")
        eval_rows = by_tick[tick]
        slots = {"greedy": 1, "sampled": manifest["sampled_episodes"]}
        checked(len(eval_rows) == sum(slots.values()), f"{path}: incorrect number of evaluation episodes")
        for mode, count in slots.items():
            rows = sorted((row for row in eval_rows if row["mode"] == mode), key=lambda row: row["slot"])
            world = manifest["world_seed"] + (mode == "sampled")
            policy = None if mode == "greedy" or method == "scripted" else manifest["policy_seed_offset"] + seed
            checked([(row["slot"], row["world_seed"], row["policy_seed"]) for row in rows] ==
                    [(slot, world + slot, policy) for slot in range(count)], f"{path}: invalid evaluation seeds")
            metrics = episode_metrics(rows)
            checked(mode != "sampled" or metrics["finishes"] == window["sampled_finishes"],
                    f"{path}: finish count mismatch")
            receipts.append({"course": course["name"], "method": method, "seed": seed, "tick": tick, "mode": mode,
                             **metrics})
    return receipts, meta, windows


def audit_cohort(root, cohort):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    schema = manifest["schema"]
    specs, seeds, methods = COURSES, list(SEEDS), METHODS
    if cohort == "pilot":
        seeds = [PILOT_SEED]
        if schema == 1:
            methods = ("ppo",)
        else:
            specs, methods = PILOT_COURSES, PILOT_METHODS
    checked(schema in (1, 2) and
            (manifest["cohort"], manifest["seeds"], tuple(manifest["methods"]), manifest["sampled_episodes"],
             manifest["horizon"], manifest["world_seed"], manifest["policy_seed_offset"],
             [course["name"] for course in manifest["courses"]]) ==
            (cohort, seeds, methods, SAMPLED, HORIZON_PIN, WORLD_SEED, POLICY_SEED, [course.name for course in specs]),
            f"{root}: unexpected benchmark design")
    if schema == 2:
        ticks = manifest["checkpoints"]
        checked(len(ticks) >= 2 and ticks == schedule(ticks[-1], ticks[1]), f"{root}: invalid checkpoint schedule")
        params = manifest["hyperparameters"]
        recipe = params["a2c_recipe"]
        expected_a2c = A2C_RECIPES if cohort == "pilot" else A2C_RECIPES.get(recipe)
        checked(params["slots"] == SLOTS and expected_a2c is not None and params["a2c"] == expected_a2c and
                (recipe is None) == (cohort == "pilot"), f"{root}: invalid A2C settings")
    for spec, course in zip(specs, manifest["courses"]):
        checked(course["sha256"] == file_hash(spec.path) and
                (course["rung"], course["sparse"], course["shaped"]) == (spec.rung, spec.sparse, spec.shaped),
                f"{root}: unexpected course inputs for {spec.name}")
    rows, runs = [], []
    for course, method, seed in expected_runs(manifest):
        receipts, meta, windows = audit_run(root, manifest, course, method, seed)
        rows.extend(receipts)
        runs.append({**meta,
                     "training_seconds": round(sum(window["training_seconds"] for window in windows), 3),
                     "eval_seconds": round(sum(window["eval_seconds"] for window in windows), 3),
                     "final_training_metrics": windows[-1]["training_metrics"]})
    return manifest, rows, runs


def comparisons(final_rows, course_names):
    by_pair = {(row["course"], row["method"], row["seed"]): row for row in final_rows}
    ablation = [("ppo-sparse", "ppo")]
    families = {"exp1": ("completion", list(combinations(METHODS[:-1], 2))),
                "exp2": ("completion", ablation), "exp2_shaped_return": ("shaped_return", ablation)}
    output = {}
    for name, (metric, pairs) in families.items():
        rows = []
        for course in course_names:
            for left, right in pairs:
                a = [by_pair[course, left, seed][metric] for seed in SEEDS]
                b = [by_pair[course, right, seed][metric] for seed in SEEDS]
                stats_a, stats_b = describe(a), describe(b)
                differences = [y - x for x, y in zip(a, b)]
                rows.append({"course": course, "left": left, "right": right, "metric": metric,
                             "right_minus_left": describe(differences), "seed_differences": differences,
                             "p_sign_flip": sign_flip_p(differences),
                             "bootstrap_intervals_overlap": overlap(stats_a["bootstrap_ci95"], stats_b["bootstrap_ci95"]),
                             "t_intervals_overlap": overlap(stats_a["t_ci95"], stats_b["t_ci95"])})
        holm(rows)
        output[name] = rows
    return output


def final_groups(rows, final_tick):
    by_group = defaultdict(list)
    for row in rows:
        if row["tick"] == final_tick:
            by_group[row["course"], row["method"], row["mode"]].append(row)
    final = []
    for (course, method, mode), group in by_group.items():
        final.append({"course": course, "method": method, "mode": mode,
                      "finishes": sum(row["finishes"] for row in group),
                      "attempts": sum(row["attempts"] for row in group),
                      **{metric: describe([row[metric] for row in group]) for metric in METRICS}})
    return final


def learning_tails(rows, ticks):
    """Describe the late checkpoint changes without inferring an asymptotic plateau."""
    tail = ticks[-3:]
    groups = defaultdict(dict)
    for row in rows:
        if row["mode"] == "sampled" and row["tick"] in tail:
            groups[row["course"], row["method"]][row["tick"], row["seed"]] = row
    output = []
    for (course, method), group in groups.items():
        metrics = {}
        for metric in ("completion", "route_progress"):
            values = [[group[tick, seed][metric] for seed in SEEDS] for tick in tail]
            metrics[metric] = {"checkpoint_means": [float(np.mean(checkpoint)) for checkpoint in values],
                               "last_minus_first": describe([last - first for first, last in zip(values[0], values[-1])])}
        output.append({"course": course, "method": method, "ticks": tail, **metrics})
    return output


def estimate(stats, scale=1):
    if stats["mean"] is None:
        return "—"
    mean = f"{stats['mean'] * scale:.2f}"
    if stats["se"] is None:
        return f"{mean} (n={stats['n']})"
    se = f"{stats['se'] * scale:.2f}"
    return f"{mean} ± {se}"


def interval(stats, scale=100):
    if stats["bootstrap_ci95"] is None:
        return "—"
    low, high = stats["bootstrap_ci95"]
    return f"[{low * scale:.2f}, {high * scale:.2f}]"


def powershell_path(path):
    path = path.resolve()
    if path.is_relative_to(ROOT):
        path = path.relative_to(ROOT)
    value = path.as_posix()
    if any(character.isspace() or character in "'`$;&()" for character in value):
        return "'" + value.replace("'", "''") + "'"
    return value


def markdown(summary, root, pilot_root, archived_root, receipts_root):
    manifest = summary["manifest"]
    checkpoints = manifest["checkpoints"]
    model_ticks = checkpoints[-1]
    delta = checkpoints[1]
    groups = {(row["course"], row["method"], row["mode"]): row for row in summary["final"]}
    course_names = [course["name"] for course in manifest["courses"]]
    pilot_ticks = summary["pilot"]["manifest"]["checkpoints"]
    params = manifest["hyperparameters"]
    a2c, recipe = params["a2c"], params["a2c_recipe"]
    a2c_updates = model_ticks // (a2c["n_steps"] * params["slots"])
    optimizer = "RMSprop" if a2c["use_rms_prop"] else "Adam"
    pilot_dir = f" --root {powershell_path(pilot_root.parent)}" if pilot_root.parent.resolve() != DEFAULT_ROOT else ""
    sweep_dir = f" --root {powershell_path(root)}" if root.resolve() != DEFAULT_ROOT else ""
    archived_arg = f" --archived-a2c-root {powershell_path(archived_root)}" if archived_root else ""
    receipts_arg = f" --receipts {powershell_path(receipts_root)}" if receipts_root else ""
    figures = root / "figures"
    lines = [
        "# INF8250AE fixed-course benchmark receipt", "",
        f"Audited {summary['runs']} runs and {summary['evaluation_episodes']:,} evaluation episodes. "
        f"Each learned policy received {model_ticks:,} native training ticks per course and seed. "
        "Shaped PPO is shared across the two experiments.", "",
        f"Benchmark checkout base `{manifest['git_commit']}`. The manifest records the SHA-256 of each training "
        f"script used for the run. Horizon pin `{manifest['horizon']}`.", "",
        "## Reproduce on Windows", "", "```powershell",
        ".\\scripts\\setup-windows.ps1",
        f"uv pip install --python .\\.venv\\Scripts\\python.exe matplotlib=={manifest['packages']['matplotlib']}",
        f".\\.venv\\Scripts\\python.exe research/run.py paper_multiseed pilot --ticks {pilot_ticks[-1]} "
        f"--eval-every {pilot_ticks[1]} --workers {summary['pilot_workers']}{pilot_dir}",
        f".\\.venv\\Scripts\\python.exe research/run.py paper_multiseed sweep --ticks {model_ticks} "
        f"--eval-every {delta} --a2c-recipe {recipe} --workers {summary['workers']}{sweep_dir}",
        f".\\.venv\\Scripts\\python.exe research/run.py paper_multiseed_report --pilot-root {powershell_path(pilot_root)}"
        f"{archived_arg}{sweep_dir} --pilot-workers {summary['pilot_workers']} --workers {summary['workers']}{receipts_arg}",
        f".\\.venv\\Scripts\\python.exe research/run.py plot_paper_multiseed --receipts "
        f"{powershell_path(receipts_root or root)} --out {powershell_path(figures)}",
        ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests/ppo -p 'test_paper_multiseed*.py' -v",
        ".\\.venv\\Scripts\\python.exe -m ruff check python/horizon_parkour research/scripts/paper_multiseed*.py "
        "research/scripts/plot_paper_multiseed.py tests/ppo/test_paper_multiseed*.py",
        ".\\.venv\\Scripts\\python.exe -m ty check",
        ".\\scripts\\verify-windows.ps1", "```", "",
        "Completed seed directories are published atomically and skipped on rerun with identical inputs. "
        "Interrupted seeds restart from tick zero and leave their partial logs in hidden attempt directories. "
        "The receipts audit the complete run matrix, checkpoint and log hashes, A2C optimizer update counts, "
        "episode counts and RNG schedule.", "",
        "## Pilot", "",
        "Seed 100 screened the same A2C settings on both courses and was excluded from sweep estimates. "
        "All A2C candidates used five steps per slot. RMSprop uses the SB3 defaults for advantage normalization and "
        "GAE, with the same gamma as the other arms. Adam used normalized advantages and GAE 0.95 in both candidates.",
        "",
        f"Pilot checkpoint ticks were {', '.join(f'{tick:,}' for tick in pilot_ticks)}. "
        "Elapsed run seconds include evaluation and checkpoint writing. Throughput uses training seconds only.", "",
        "| Course | Method | Sampled finishes / 32 in checkpoint order | Elapsed seconds | Training ticks/s |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    pilot_finishes = defaultdict(list)
    for row in summary["pilot"]["sampled"]:
        pilot_finishes[row["course"], row["method"]].append(str(row["finishes"]))
    for run in summary["pilot"]["runs"]:
        course, method = run["course"], run["method"]
        lines.append(f"| {course} | {PILOT_LABELS[method]} | {', '.join(pilot_finishes[course, method])} | "
                     f"{run['seconds']:.1f} | {run['train_ticks_per_second']:.1f} |")
    lines.extend(["", f"The sweep used {PILOT_LABELS[f'a2c-{recipe}']} across all three courses and "
                  f"{model_ticks:,} ticks per learner and seed."])
    lines.extend(["", "The final design initializes all learned actors with a shared, course-independent keyboard prior. "
                  "The original benchmark selected that prior using PPO on seed 100.", "",
                  "## Hyperparameters", "", "| Setting | Value |", "| --- | --- |",
                  "| Environment | Action v7 (3, 3, 2, 2, 2, 7), Observation v6, scored_deadline_v1 (600 ticks) |",
                  "| Actor | FullMapExtractorV2, shared features, 128 × 128 actor MLP, six categorical heads |",
                  "| Actor-critic | Same shared extractor, separate 128 × 128 value MLP for PPO/A2C |",
                  "| Profiles | Easy/medium A0 vs A1, hard G0 vs G2 |",
                  "| Training | CPU, single-thread deterministic PyTorch per worker, 8 Horizon slots |",
                  f"| Common | Gamma {params['gamma']}, grad norm {params['max_grad_norm']} |",
                  "| Actor initialization | Log prior biases for 60% forward, 70% zero strafe, 45% jump, 75% sprint, "
                  "8% crouch and 40% zero yaw. Full six-head probability vectors are in `summary.json`. |",
                  "| PPO | 128 steps × 8 slots, batch 256, 4 epochs, Adam (3e-4, epsilon 1e-5), entropy 0.015, "
                  "GAE 0.95, clip 0.2, value coefficient 0.5 |",
                  f"| A2C | {a2c['n_steps']} steps × {params['slots']} slots, {optimizer} ({a2c['learning_rate']:g}, "
                  f"epsilon 1e-5), entropy {a2c['ent_coef']:g}, GAE {a2c['gae_lambda']:g}, "
                  f"{'normalized' if a2c['normalize_advantage'] else 'unnormalized'} advantages, value coefficient 0.5, "
                  f"{a2c_updates:,} full-batch updates per seed |",
                  "| REINFORCE | At least 1,024 ticks per update when possible, then finish in-flight episodes. "
                  "One Adam step (3e-4, epsilon 1e-5) over complete trajectories, entropy 0.015. "
                  "Discounted reward-to-go, prior-update EMA moments "
                  "(decay 0.9, scale floor 0.1), no learned critic. Incomplete checkpoint tails count against budget. |",
                  f"| Checkpoints | {', '.join(f'{tick:,}' for tick in checkpoints)} |",
                  f"| Training seeds | {SEEDS[0]}–{SEEDS[-1]} |",
                  "| Evaluation | 1 greedy + 32 sampled episodes per checkpoint, from original spawn |",
                  "| Evaluation RNG | World seeds 92611–92643, policy seed 61337 + replicate seed, same at each checkpoint |",
                  "| Random | Independently uniform Action v7 heads. Greedy ties select the first index. |",
                  "| Scripted | Aim with quantized yaw at the public finish or active route hint. Sprint when aligned, "
                  "jump as short velocity-based lookahead loses local support, release forward near predicted landing. |",
                  "", "## Experiment 1 — final sampled results", "",
                  "Completion is native finishes per attempt. Each table cell shows the mean ± SE across seed means. "
                  "Finish ticks condition on success and include only seeds with at least one finish. "
                  "`summary.json` gives both 95% intervals, available seed counts, and greedy results.", "",
                  "| Course | Method | Completion (%) | 95% bootstrap CI (%) | Greedy finishes / 10 | "
                  "Finish ticks | Finish-tick 95% CI | "
                  "Route progress (%) | Shaped return |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for course in course_names:
        for method in METHODS[:-1]:
            row = groups[course, method, "sampled"]
            greedy = groups[course, method, "greedy"]["finishes"]
            lines.append(f"| {course} | {LABELS[method]} | {estimate(row['completion'], 100)} | "
                         f"{interval(row['completion'])} | {greedy} | {estimate(row['mean_finish_ticks'])} | "
                         f"{interval(row['mean_finish_ticks'], 1)} | "
                         f"{estimate(row['route_progress'], 100)} | {estimate(row['shaped_return'])} |")
    lines.extend(["", "## Experiment 2 — final reward ablation", "",
                  "Both PPO arms use the same shaped evaluator within each course. The common sparse score is also "
                  "archived per seed. The G0/G2 contrast changes progress, terminal coefficients and crouch costs together. "
                  "A1 and G2 return scales differ across courses.", "",
                  "| Course | PPO training reward | Completion (%) | 95% bootstrap CI (%) | Finish ticks | "
                  "Finish-tick 95% CI | Common shaped return | Route progress (%) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for course in course_names:
        for method in ("ppo-sparse", "ppo"):
            row = groups[course, method, "sampled"]
            label = "Sparse" if method == "ppo-sparse" else "Shaped"
            lines.append(f"| {course} | {label} | {estimate(row['completion'], 100)} | {interval(row['completion'])} | "
                         f"{estimate(row['mean_finish_ticks'])} | {interval(row['mean_finish_ticks'], 1)} | "
                         f"{estimate(row['shaped_return'])} | "
                         f"{estimate(row['route_progress'], 100)} |")
    lines.extend(["", "## Paired completion checks", "",
                  "The independent unit is the seed. SE uses sample standard deviation divided by √N. The intervals are "
                  "percentile bootstrap (20,000 seed resamples) and two-sided Student t. Paired differences use an exact "
                  "two-sided sign-flip test under sign exchangeability, Holm-adjusted within each experiment "
                  "(30 comparisons in Experiment 1 and three for Experiment 2 completion). Endpoint touching counts as overlap. "
                  "Course instructions rule out superiority claims whenever arm CIs overlap. With ten pairs, "
                  "the smallest two-sided sign-flip p is 2/1,024. Over 30 tests the minimum Holm-adjusted p is 0.0586, "
                  "so Experiment 1 cannot reach a 0.05 family-wise threshold with this test.", "",
                  "| Experiment | Course | Right − left | Completion Δ (percentage points) | Paired 95% bootstrap CI | "
                  "Holm p | Arm CI overlaps (bootstrap / t) |",
                  "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for family in ("exp1", "exp2"):
        for row in summary["paired"][family]:
            stats = row["right_minus_left"]
            bootstrap = "yes" if row["bootstrap_intervals_overlap"] else "no"
            student = "yes" if row["t_intervals_overlap"] else "no"
            lines.append(f"| {family} | {row['course']} | {LABELS[row['right']]} − {LABELS[row['left']]} | "
                         f"{estimate(stats, 100)} | {interval(stats)} | {row['p_holm']:.4f} | {bootstrap} / {student} |")
    lines.extend(["", "The common shaped-return contrasts form a secondary family of three comparisons.", "",
                  "| Course | Shaped-trained − sparse-trained return | Paired 95% bootstrap CI | Holm p | "
                  "Arm CI overlaps (bootstrap / t) |", "| --- | ---: | ---: | ---: | --- |"])
    for row in summary["paired"]["exp2_shaped_return"]:
        stats = row["right_minus_left"]
        bootstrap = "yes" if row["bootstrap_intervals_overlap"] else "no"
        student = "yes" if row["t_intervals_overlap"] else "no"
        lines.append(f"| {row['course']} | {estimate(stats)} | {interval(stats, 1)} | {row['p_holm']:.4f} | "
                     f"{bootstrap} / {student} |")
    lines.extend(["", "## Late-checkpoint learning", "",
                  "The table reports the last three sampled completion means. The paired bootstrap interval describes "
                  "the observed change across that window. Zero completion on the guided course can coexist with "
                  "increasing ordered route progress.", "",
                  "| Course | Method | Last three completion means (%) | Paired 95% CI for change (pp) |",
                  "| --- | --- | ---: | ---: |"])
    for row in summary["learning_tails"]:
        if row["method"] not in BASELINES:
            stats = row["completion"]
            means = ' → '.join(f"{100 * value:.2f}" for value in stats["checkpoint_means"])
            lines.append(f"| {row['course']} | {LABELS[row['method']]} | {means} | {interval(stats['last_minus_first'])} |")
    increasing = [f"{LABELS[row['method']]} on {row['course']}" for row in summary["learning_tails"]
                  if row["completion"]["last_minus_first"]["bootstrap_ci95"][0] > 0]
    if increasing:
        lines.extend(["", "The paired bootstrap interval for late completion change was above zero for "
                      f"{', '.join(increasing)}."])
    if archived_root:
        lines.extend(["", "The A2C diagnostic compares the archived 128-step configuration with the selected five-step "
                      "configuration on the same seeds. Training budgets are printed in the figure. The configurations "
                      "differ in more than rollout length, so the comparison describes the whole recipe change."])
    lines.extend(["", "## Interpretation limits", "",
                  "- The three hand-authored courses are fixed training and evaluation tasks. Treat this as a within-course "
                  "benchmark with fixed spawns and geometry.",
                  "- Baselines have zero training ticks and use the same scheduled evaluations. The scripted controller "
                  "uses observable geometry, velocity, support and hints. It repeats a deterministic trajectory when "
                  "the world reset has no effect. Zero-width all-zero or all-one CIs cannot establish equivalence.",
                  "- Greedy and sampled results stay separate. The 32 sampled attempts estimate each seed’s policy success "
                  "and do not enlarge the training-seed sample size. For Autonomous tasks route progress is the native finish "
                  "indicator. For Guided it includes ordered landings and the finish.",
                  "- The methods share policy capacity and a native training tick budget. The pilot screened three A2C "
                  "settings on one seed. Late-checkpoint changes describe the observed window. "
                  "The experiment does not estimate asymptotic performance or generalization to new courses.",
                  "- The benchmark code and receipts were produced with AI assistance. Course-report prose remains team-authored.",
                  "", f"Figures are generated under `{powershell_path(figures)}` in 300 DPI PNG and SVG. "
                  "Ribbons and error bars show one seed-level SE on either side of the mean. Dots in the final "
                  "comparison, ablation, and A2C diagnostic represent individual seeds. "
                  "Use `seeds.csv` for per-seed trajectories and `summary.json` for the audit and final intervals.", "",
                  "## Method references", "",
                  "- [Horizon at the pinned revision](https://github.com/ludovic111/horizon/commit/41f822b659789780f58d32c63ddfb6887ea1b8bf)",
                  "- [Williams (1992), REINFORCE](https://doi.org/10.1007/BF00992696)",
                  "- [Mnih et al. (2016), advantage actor-critic](https://proceedings.mlr.press/v48/mniha16.html)",
                  "- [Schulman et al. (2017), PPO](https://arxiv.org/abs/1707.06347)",
                  "- [Patterson et al. (2024), empirical design](https://www.jmlr.org/papers/v25/23-0183.html)", ""])
    return "\n".join(lines)


def pilot_summary(root):
    pilot, rows, runs = audit_cohort(root, "pilot")
    budget = pilot["checkpoints"][-1]
    return {"manifest": pilot,
            "sampled": [row for row in rows if row["mode"] == "sampled"],
            "runs": [{**run, "train_ticks_per_second": round(budget / run["training_seconds"], 1)} for run in runs]}


def archived_a2c(root):
    manifest, rows, runs = audit_cohort(root, "sweep")
    params = manifest["hyperparameters"]
    tick = manifest["checkpoints"][-1]
    checked((manifest["schema"], tick, params["slots"], params["rollout_steps"]) == (1, 163_840, 8, 128),
            f"{root}: expected the original 163,840-tick archive")
    return {"tick": tick, "optimizer_updates": tick // (params["slots"] * params["rollout_steps"]),
            "manifest_sha256": file_hash(root / "manifest.json"),
            "logs_digest_sha256": logs_digest(runs),
            "sampled": [row for row in rows if row["method"] == "a2c" and row["mode"] == "sampled" and row["tick"] == tick]}


def logs_digest(runs):
    return sha256("".join(run["episode_sha256"] + run["checkpoints_sha256"] for run in runs).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--archived-a2c-root", type=Path, help="optional read-only original sweep for the diagnostic figure")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--workers", type=int, required=True, help="worker count used in the sweep replay command")
    parser.add_argument("--pilot-workers", type=int, default=12, help="worker count used in the pilot replay command")
    args = parser.parse_args()
    pilot_root = args.pilot_root if args.pilot_root is not None else args.root / "pilot"
    manifest, rows, runs = audit_cohort(args.root / "sweep", "sweep")
    tick = manifest["checkpoints"][-1]
    checked(manifest["schema"] == 2, "receipt generation requires the v2 sweep")
    summary = {"manifest": manifest, "workers": args.workers, "pilot_workers": args.pilot_workers, "runs": len(runs),
               "trained_ticks": len([run for run in runs if run["method"] not in BASELINES]) * tick,
               "evaluation_episodes": sum(row["attempts"] for row in rows), "logs_digest_sha256": logs_digest(runs),
               "timing_seconds_by_method": {method: round(sum(run["seconds"] for run in runs
                                                               if run["method"] == method), 3) for method in METHODS},
               "a2c_updates_by_seed": [{"course": run["course"], "seed": run["seed"],
                                        "optimizer_updates": run["final_training_metrics"]["optimizer_updates"]}
                                       for run in runs if run["method"] == "a2c"],
               "pilot": pilot_summary(pilot_root),
               "final": final_groups(rows, tick),
               "learning_tails": learning_tails(rows, manifest["checkpoints"]),
               "paired": comparisons([row for row in rows if row["tick"] == tick and row["mode"] == "sampled"],
                                     [course["name"] for course in manifest["courses"]])}
    pilot = summary["pilot"]["manifest"]
    for key in ("schema", "source_sha256", "horizon", "resources_manifest_sha256", "packages"):
        checked(pilot[key] == manifest[key], f"pilot and sweep must share {key}")
    for course in pilot["courses"]:
        checked(course in manifest["courses"], f"pilot and sweep inputs differ on {course['name']}")
    if args.archived_a2c_root:
        summary["archived_a2c"] = archived_a2c(args.archived_a2c_root)
    rendered = markdown(summary, args.root, pilot_root, args.archived_a2c_root, args.receipts)
    csv_path = args.root / "seeds.csv"
    with csv_path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".tmp").replace(csv_path)
    summary["seeds_csv_sha256"] = file_hash(csv_path)
    write_json(args.root / "summary.json", summary)
    (args.root / "SUMMARY.md").write_text(rendered, encoding="utf-8")
    if args.receipts:
        args.receipts.mkdir(parents=True, exist_ok=True)
        for name in ("seeds.csv", "summary.json", "SUMMARY.md"):
            shutil.copyfile(args.root / name, args.receipts / name)
    print(f"Audited {summary['runs']} runs, {summary['trained_ticks']:,} training ticks, "
          f"and {summary['evaluation_episodes']:,} evaluation episodes.")


if __name__ == "__main__":
    main()
