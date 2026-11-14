"""Generate a standalone report from the durable overnight run files."""

import process_lock as fcntl
from collections import Counter, deque
from html import escape
import json
import os
from pathlib import Path
import shlex
import tempfile
from time import monotonic, sleep
from safe_files import open_shared_read
from migration_paths import historical_path


def windows_replace(source, destination, backup=None):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    replace = kernel.ReplaceFileW
    replace.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                        wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    replace.restype = wintypes.BOOL
    if not replace(str(destination), str(source), str(backup) if backup else None, 0, None, None):
        raise ctypes.WinError(ctypes.get_last_error())


def atomic_replace(source, destination):
    # NTFS replacement stays atomic. Never unlink the previous manifest.
    deadline = monotonic() + 5
    while True:
        try:
            if os.name == "nt" and destination.exists():
                windows_replace(source, destination)
            else:
                source.replace(destination)
            return
        except PermissionError:
            if os.name != "nt" or monotonic() >= deadline:
                raise
            sleep(0.01)


def write_text(path, contents, *, replace=True, replace_using=None):
    write_bytes(path, contents.encode("utf-8"), replace=replace, replace_using=replace_using)


def write_bytes(path, contents, *, replace=True, replace_using=None, staging=None):
    try:
        with tempfile.NamedTemporaryFile(dir=staging or path.parent,
                                         prefix=path.name + "." if staging else None, delete=False) as file:
            temp = Path(file.name)
            try:
                file.write(contents)
                file.close()
                if replace:
                    (replace_using or atomic_replace)(temp, path)
                elif os.name == "nt" and staging is not None:
                    # Unlike POSIX rename, Windows rename fails if the destination exists.
                    temp.rename(path)
                else:
                    os.link(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    except OSError as error:
        if staging is not None and getattr(error, "winerror", None) != 1177:
            # A retry may allocate a new temp only when cleanup succeeded. Keep
            # the original exception (and WinError) for ordinary sharing races.
            try:
                with os.scandir(staging) as files:
                    if next(files, None) is not None:
                        raise OSError("staging still contains a temporary file or previous head")
            except OSError as cleanup_error:
                raise OSError(f"could not clear replay staging after {error}: {cleanup_error}") from error
        raise


def json_text(data, *, pretty=True):
    return json.dumps(data, indent=2 if pretty else None, allow_nan=False) + "\n"


def write_json(path, data, *, pretty=True, replace=True, replace_using=None):
    write_text(path, json_text(data, pretty=pretty), replace=replace, replace_using=replace_using)


def read_json(path):
    with open_shared_read(path) as file:
        return json.load(file)


def read_rows(path):
    try:
        file = open_shared_read(path, binary=True)
    except FileNotFoundError:
        return
    with file:
        for number, line in enumerate(file, 1):
            # Check framing before decoding, including a torn UTF-8 code point.
            if not line.endswith(b"\n"):
                break
            try:
                yield json.loads(line.decode("utf-8"))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: malformed complete journal record: {error}") from error


def run_status(run):
    with (run / "worker.lock").open("r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            active = True
        else:
            active = False
        state = read_json(run / "state.json")
    if not active and state["status"] in {"starting", "running", "finalizing"}:
        state.update(status="interrupted", error="Worker exited before recording a final status. See train.log.")
    state.update(active=active)
    return state


PALETTE = ("#55c4ff", "#ffbd62", "#66dfa6", "#ed9cec", "#e3ec78", "#fa907d")
PLATFORMS = ("Platform 1", "Platform 2", "Platform 3", "Platform 4", "Platform 5", "Finish")
REPORT_ROWS = 512


def chart_rows(rows, *, keep=None):
    """Sample at a growing power-of-two stride, keeping both endpoints."""
    stride = 1
    sampled = []
    selected = last = None
    count = 0
    for index, row in enumerate(rows):
        count += 1
        last = row
        if keep is not None and row["checkpoint"] == keep:
            selected = row
        if index % stride == 0:
            sampled.append(row)
            if len(sampled) == REPORT_ROWS:
                sampled = sampled[::2]
                stride *= 2
    if last is not None and sampled[-1] is not last:
        sampled.append(last)
    return sampled, selected, count


def chart(title, series, elapsed, *, y_range=None, suffix=""):
    """Draw time-aligned SVG curves with a common wall clock and no external JS."""
    width, height = 640, 220
    left, right, top, bottom = 58, 622, 13, 180
    values = [value for _, points in series for _, value in points if value is not None]
    if not values:
        return f"<figure><h3>{escape(title)}</h3><p>No samples recorded.</p></figure>"
    low, high = y_range if y_range else (min(values + [0]), max(values + [0]))
    high = high if high > low else low + 1
    parts = [f'<figure><h3>{escape(title)}</h3><svg viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="{escape(title)}">']
    for i in range(5):
        pct = i / 4
        y = bottom - (bottom - top) * pct
        x = left + (right - left) * pct
        value = low + (high - low) * pct
        parts.append(f'<path class="grid" d="M{left},{y}H{right} M{x},{top}V{bottom}"/>'
                     f'<text x="{left - 7}" y="{y + 4}" text-anchor="end">{value:.3g}{suffix}</text>'
                     f'<text x="{x}" y="{bottom + 19}" text-anchor="middle">{elapsed * pct / 60:.2f}</text>')
    parts.append(f'<text x="{(left + right) / 2}" y="{height - 2}" text-anchor="middle">Elapsed minutes</text>')
    legend = []
    for (label, points), color in zip(series, PALETTE):
        present = [(time, value) for time, value in points if value is not None]
        if not present:
            continue
        coords = [(left + (right - left) * time / max(elapsed, 0.001),
                   bottom - (bottom - top) * (value - low) / (high - low)) for time, value in present]
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
        if len(coords) <= 40:
            parts.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>'
                         for x, y in coords)
        legend.append(f'<span style="color:{color}">● {escape(label)}</span>')
    parts.extend(["</svg><figcaption>", " · ".join(legend), "</figcaption></figure>"])
    return "".join(parts)


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def seconds(value):
    return f"{value:.1f} s"


def report_contents(run, root):
    state = run_status(run)
    config = read_json(run / "config.json")
    ceiling = config.get("course_id") == "ceiling-two-jump"
    platforms = ("Platform 1", "Finish") if ceiling else PLATFORMS
    experimental = config.get("reward_version") in (
        "experimental_sparse_v1", "guided_potential_v1", "ordered_landing_v1", "goal_potential_v1",
    )
    guided = experimental and config.get("task_version") == "guided_parkour_v1"
    custom = (config.get("reward_version", "").startswith("m1_goal_distance_v")
              or config.get("reward_version") == "native_sparse_v1"
              or config.get("policy_version") == "sb3_ppo_full_map_v2")
    ordered = config.get("reward_version") == "m1_ordered_route_v1"
    if guided:
        targets = read_json(run / "course.json")["route"]["targets"]
        platforms = tuple(f"Target {i}" for i in range(1, len(targets) + 1))
    elif custom:
        platforms = ()
    elif ordered:
        targets = read_json(run / "course.json")["route"]["targets"]
        platforms = (*[f"Target {i}" for i in range(1, len(targets) + 1)], "Finish")
    title = "Ceiling two-jump PPO run" if ceiling else "Six-jump PPO run"
    if custom or ordered:
        title = f"{escape(config['course_id'])} PPO run"

    def label(index):
        if experimental:
            if index is None:
                return "Unavailable"
            return f"{index} / {len(platforms)}" if guided else "Not applicable"
        return ("—" if custom else "Start") if not index else platforms[index - 1]

    def episode_landed(row):
        if guided and len(row.get("first_landed_ticks") or ()) != len(platforms):
            return None
        return row["highest_landed"]

    def summary_landed(summary):
        if guided and len(summary.get("landed_rates") or ()) != len(platforms):
            return None
        return summary["highest_landed"]

    updates, _, update_count = chart_rows(read_rows(run / "training-updates.jsonl"))
    evaluations, best_eval, evaluation_count = chart_rows(
        read_rows(run / "evaluations.jsonl"), keep=state.get("best_checkpoint"))
    checkpoints = deque(maxlen=REPORT_ROWS)
    checkpoint_count = 0
    for row in read_rows(run / "checkpoints.jsonl"):
        checkpoints.append(row)
        checkpoint_count += 1
    timeline = {}
    timeline_trimmed = False
    best_policy_checkpoints = set()
    for row in read_rows(run / "replays.jsonl"):
        if "best_policy" in row["roles"]:
            # Best policy improvements are emitted in chronological order.
            best_policy_checkpoints = {row["checkpoint"]}
        if row["id"] not in timeline and len(timeline) == REPORT_ROWS:
            del timeline[next(iter(timeline))]
            timeline_trimmed = True
        entry = timeline.setdefault(row["id"], {**row, "roles": []})
        entry["roles"] = list(dict.fromkeys([*entry["roles"], *row["roles"]]))
    elapsed = max([state.get("seconds", 0)] +
                  [rows[-1]["seconds"] for rows in (updates, evaluations, checkpoints) if rows] +
                  [row["seconds"] for row in timeline.values()])
    sampled = [(row["seconds"], row["summary"]["sampled"]) for row in evaluations]
    final_eval = evaluations[-1] if evaluations else None
    if best_eval is None and best_policy_checkpoints:
        _, best_eval, _ = chart_rows(
            read_rows(run / "evaluations.jsonl"), keep=next(iter(best_policy_checkpoints)))

    # Include all flushed episodes, including the tail of an interrupted rollout.
    counts = {"training": 0, "evaluation": 0}
    outcomes = {"training": 0, "evaluation": 0}
    highest_reached = None if experimental else 0
    highest_landed = None if guided else 0
    progress = 0
    training_controls = Counter()
    ticks = max(state.get("ticks", 0), updates[-1]["env_ticks"] if updates else 0)
    for stream in counts:
        for row in read_rows(run / f"{stream}-episodes.jsonl"):
            counts[stream] += 1
            outcomes[stream] += row["status"] == "success"
            ticks = max(ticks, row["env_ticks"])
            elapsed = max(elapsed, row["seconds"])
            if highest_reached is not None and row["highest_reached"] is not None:
                highest_reached = max(highest_reached, row["highest_reached"])
            landed = episode_landed(row)
            if landed is not None:
                highest_landed = max(highest_landed or 0, landed)
            progress = max(progress, row["route_progress"])
            if stream == "training":
                training_controls.update(row.get("controls", {}))

    def training(key, transform=lambda x: x):
        return [(row["seconds"], None if row[key] is None
                 or (key == "highest_landed" and summary_landed(row) is None) else transform(row[key]))
                for row in updates]

    def evaluation(key, transform=lambda x: x):
        return [(time, None if row[key] is None
                 or (key == "highest_landed" and summary_landed(row) is None) else transform(row[key]))
                for time, row in sampled]

    def ppo(key, sign=1):
        return [(row["seconds"], row["ppo"][key] * sign if row["ppo"].get(key) is not None else None)
                for row in updates]

    def curves(title, series, **kwargs):
        return chart(title, series, elapsed, **kwargs)

    def target_rate(values, index):
        # Pre-fix experimental archives have empty arrays; do not invent zero rates.
        return values[index] if values is not None and index < len(values) else None

    def platform_series(key, eval_only=False):
        def percentage(values, index):
            value = target_rate(values, index)
            return None if value is None else 100 * value

        return [(platform, evaluation(key, lambda values: percentage(values, i)) if eval_only else
                 training(key, lambda values: percentage(values, i)))
                for i, platform in enumerate(platforms)]

    rate = {"y_range": (0, 100), "suffix": "%"}
    depth_charts = []
    if guided:
        depth_charts.append(curves("Ordered intermediate landings per window", [
            ("Training", training("highest_landed")),
            ("Sampled evaluation", evaluation("highest_landed"))], y_range=(0, len(platforms))))
    elif not experimental:
        depth_charts.append(curves("Highest platform per window", [
            ("Training reached", training("highest_reached")), ("Training landed", training("highest_landed")),
            ("Sampled eval reached", evaluation("highest_reached")),
            ("Sampled eval landed", evaluation("highest_landed"))], y_range=(0, len(platforms))))
    landing_charts = []
    if guided or not experimental:
        landing_charts = [
            curves("Training ordered landing rates" if guided else "Training landing rates",
                   platform_series("landed_rates"), **rate),
            curves("Fixed-seed sampled ordered landing rates" if guided else "Fixed-seed sampled landing rates",
                   platform_series("landed_rates", True), **rate),
        ]
    charts = [
        curves("Episode reward", [("Training mean", training("mean_reward")),
                                  ("Training median", training("median_reward")),
                                  ("Sampled eval mean", evaluation("mean_reward")),
                                  ("Sampled eval median", evaluation("median_reward"))]),
        *depth_charts,
        curves("Ordered route progress" if guided else "Native finish indicator" if experimental else "Furthest route progress",
               [("Training", training("max_progress", lambda value: 100 * value)),
                                           ("Sampled eval", evaluation("max_progress", lambda value: 100 * value))],
               **rate),
        *landing_charts,
        curves("Full-course success rate", [
            ("Training", training("success_rate", lambda value: 100 * value)),
            ("Sampled eval", evaluation("success_rate", lambda value: 100 * value)),
            ("Greedy eval", [(row["seconds"], 100 * row["summary"]["greedy"]["success_rate"])
                             for row in evaluations])], **rate),
        curves("Mean episode length (ticks)", [("Training", training("mean_length")),
                                                ("Sampled eval", evaluation("mean_length"))]),
        curves("Falls and timeouts per rollout window",
               [("Falls", training("falls")), ("Timeouts", training("timeouts"))]),
        curves("PPO policy and value losses", [("Policy", ppo("policy_gradient_loss")), ("Value", ppo("value_loss"))]),
        curves("PPO entropy", [("Entropy", ppo("entropy_loss", -1))]),
        curves("PPO explained variance", [("Explained variance", ppo("explained_variance"))]),
        curves("PPO approximate KL", [("Approximate KL", ppo("approx_kl"))]),
        curves("Training speed (environment ticks/s)", [("Rollout", training("ticks_per_second")),
                                                         ("Overall", training("elapsed_ticks_per_second"))]),
    ]
    status = state["status"]
    info = table(("Run summary", "Value"), [
        ("Status", f"{status} · {state.get('reason', state.get('error', ''))}".rstrip(" ·")),
        ("Duration", seconds(elapsed)),
        ("Environment ticks", f"{ticks:,}"),
        ("Ticks used for optimizer updates", f"{state.get('trained_ticks', 0):,}"),
        ("Completed training episodes", f"{counts['training']:,}"),
        ("Highest reached (undefined)" if experimental else "Highest platform reached", label(highest_reached)),
        ("Ordered intermediate targets completed" if experimental else "Highest platform landed on", label(highest_landed)),
        ("Maximum ordered route progress" if guided else "Native finish indicator" if experimental else
         "Maximum goal progress" if custom else "Maximum route progress", percent(progress)),
        ("Training finishes", outcomes["training"]),
        ("Evaluation finishes (all checkpoints)", outcomes["evaluation"]),
        ("Final fixed-seed sampled success", percent(final_eval["summary"]["sampled"]["success_rate"])
         if final_eval and status in {"completed", "stopped"} else "—"),
        ("Initialization", "Checkpoint policy and Adam" if config["resume"] else "Random weights"),
        ("Seed", config["seed"]),
    ])
    policies = []
    platform_results = []
    for name, row in (("Best evaluated policy", best_eval),
                      ("Final policy" if status in {"completed", "stopped"} else "Latest evaluation", final_eval)):
        if row:
            suite = row["summary"]
            policies.append((name, row["trained_ticks"], row["checkpoint"], percent(suite["greedy"]["success_rate"]),
                             percent(suite["sampled"]["success_rate"]),
                             label(None if summary_landed(suite["sampled"]) is None else suite["best_attempt_landed"]),
                             percent(suite["best_attempt_progress"]),
                             "Capture skipped" if suite.get("best_attempt_archived") is False else suite["best_attempt"]))
            for i, platform in enumerate(platforms):
                sample = suite["sampled"]
                platform_results.append((name, platform,
                                         *(() if experimental else (percent(target_rate(sample["reached_rates"], i)),)),
                                         percent(target_rate(sample["landed_rates"], i))))
    comparison = table(("Policy", "Optimized ticks", "Checkpoint", "Greedy success", "Sampled success",
                        "Best ordered landings" if experimental else "Best landing", "Best progress", "Replay ID"), policies)
    storage = ""
    if "replay_retention" in config:
        publication = state.get("replay_publication", {})
        storage = "<h2>Replay storage</h2>" + table(
            ("Publication metric", "Value"), sorted(publication.items()))
    coverage = (table(("Policy", "Authored target", "Sampled ordered landing rate"), platform_results)
                if guided else "" if experimental else
                table(("Policy", "Platform", "Sampled reach rate", "Sampled landing rate"), platform_results))
    metric_description = (
        "Only eligible ordered native intermediate contacts count as landings. "
        "Reached metrics are unavailable: proximity and walking do not count as landings. "
        "Missing per-target telemetry in earlier experimental archives is shown as unavailable. "
        "Closest-to-next tracks the pending target's stage minimum, then the finish after all targets. "
        "Native finish success is reported separately and remains valid on shortcuts."
        if guided else
        "Autonomous profiles have no ordered intermediate targets. Reached metrics are unavailable. "
        "Closest-to-next measures finish distance; the finish indicator records native success."
        if experimental else
        "A reach records a native landing or a feet-center crossing above the block. Finish counts require native success."
    )
    diagnostics = ""
    if final_eval and "control_totals" in final_eval["summary"]["sampled"]:
        sample = final_eval["summary"]["sampled"]
        diagnostics = "<h2>Episode diagnostics</h2>" + table(
            ("Control metric", "Completed training total", "Latest sampled evaluation total"),
            [(key.replace("_", " "), training_controls[key], value)
             for key, value in sample["control_totals"].items()],
        ) + table(
            ("Reward component", "Latest sampled evaluation mean per episode"),
            [(key.replace("_", " "), f"{value:.6g}") for key, value in sample["mean_reward_components"].items()],
        )
    # Mark representative elapsed-time snapshots for a shorter viewing sequence.
    periodic = [row for row in timeline.values() if "evaluation" in row["roles"]
                and not {"initial_policy", "final_policy"}.intersection(row["roles"])]
    for name, fraction in (("Early", 0.25), ("Mid-run", 0.5), ("Late", 0.75)):
        if periodic:
            row = min(periodic, key=lambda row: abs(row["seconds"] - fraction * elapsed))
            row["roles"].append(name)
    replay_rows = []
    for row in sorted(timeline.values(), key=lambda row: row["seconds"]):
        cmd = (f"HORIZON_RESOURCES={shlex.quote(config['resources'])} " + shlex.join([
            str(root / "target/release/replay-viewer"), "--course", str(run / "course.json"),
            "--trace", str(run / row["trace"]), "--camera", "fixed",
        ]))
        if os.name == "nt":
            def quote(value):
                return "'" + str(value).replace("'", "''") + "'"
            resources = historical_path(config["resources"])
            cmd = (f"$env:HORIZON_RESOURCES = {quote(resources)}; & "
                   f"{quote(root / 'target/release/replay-viewer.exe')} "
                   f"--course {quote(run / 'course.json')} "
                   f"--trace {quote(run / row['trace'])} --camera fixed")
        replay_rows.append((seconds(row["seconds"]), row["env_ticks"], row["id"],
                            ", ".join(row["roles"]), row["status"], label(episode_landed(row)),
                            percent(row["route_progress"]), cmd))
    replays = table(("Time", "Environment ticks", "Replay ID", "Why saved", "Outcome",
                     "Ordered targets landed" if experimental else "Landed", "Progress",
                     "Command"), replay_rows)
    checkpoint_table = table(("Time", "Run ticks optimized", "Cumulative model ticks", "Checkpoint"), [
        (seconds(row["seconds"]), row["trained_ticks"], row["model_ticks"], row["checkpoint"])
        for row in checkpoints
    ])
    sources = ["config.json", "provenance.json", "train.log", "state.json", "training-episodes.jsonl",
               "training-updates.jsonl", "evaluation-episodes.jsonl", "evaluations.jsonl",
               "checkpoints.jsonl", "replays.jsonl", "course.json", "latest-best.json", "latest-attempt.json"]
    links = " · ".join(f'<a href="{name}">{name}</a>' for name in sources if (run / name).exists())
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; font: 16px/1.5 system-ui, sans-serif; background: #101623; color: #e8edf7; }}
main {{ max-width: 1400px; margin: auto; padding: 1rem 2rem 3rem; }}
h1, h2, h3 {{ line-height: 1.15; }} h2 {{ margin-top: 2rem; }}
a {{ color: #8fd6ff; }}
figure, .scroll {{ margin: 0; padding: 0.9rem; background: #1a2436; border-radius: 0.5rem; }}
.scroll {{ overflow: auto; margin-bottom: 0.75rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; padding: 0.45rem 0.75rem; border-bottom: 1px solid #34435c; }}
tr:nth-child(even) {{ background: #202c40; }}
.replays td:last-child {{ font: 0.82rem/1.55 monospace; min-width: 22rem; overflow-wrap: anywhere; }}
.gridset {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 510px), 1fr)); gap: 0.85rem; }}
svg {{ width: 100%; }} svg text {{ fill: #bbc8df; font-size: 12px; }}
.grid {{ stroke: #384762; stroke-width: 1; }}
</style>
</head>
<body><main>
<h1>{title}</h1><p>{escape(run.name)}</p>
{info}
<p>Each training point summarizes episodes ending in one rollout window. Fixed-seed evaluation
uses one greedy attempt and {config["evaluation"]["sampled_episodes"]} sampled attempts per policy.
{metric_description}</p>
<h2>Learning curves</h2>
<p>Showing {len(updates)} of {update_count} training updates and {len(evaluations)}
of {evaluation_count} evaluations. The source journals retain the full data.</p>
<div class="gridset">{"".join(charts)}</div>
<h2>Best and final policies</h2>
{comparison}{coverage}
<p>The best policy is selected by sampled full-course success, then the depth of its best native attempt.
A training replay may span multiple PPO updates. Episode timings in the source files include physics ticks
and simulated seconds at 20 ticks per second.</p>
{diagnostics}
{storage}
<h2>Replay timeline</h2>
{"<p>Showing a bounded subset of the replay journal.</p>" if timeline_trimmed else ""}
<p>Run a command below with Horizon's prepared graphics resources and a display. The viewer opens paused.
Use Space to play and Left or Right to step through native frames.</p>
<div class="replays">{replays}</div>
<h2>Checkpoint history</h2>
<p>Showing {len(checkpoints)} of {checkpoint_count} checkpoints.</p>
{checkpoint_table}
<h2>Run files</h2>
<p>{links}</p>
</main></body></html>
"""


def write_report(run, root):
    with (run / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / "report.html"
        write_text(path, report_contents(run, root))
        return path
