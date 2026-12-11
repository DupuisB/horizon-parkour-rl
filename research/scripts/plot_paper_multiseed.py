"""Plot the audited fixed-course multi-seed receipt as 300 DPI PNG and vector SVG."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from paper_multiseed import DEFAULT_ROOT, METHODS, SEEDS, file_hash
from paper_multiseed_report import LABELS


COLORS = {"random": "#62676B", "scripted": "#9B4D16", "reinforce": "#6A4C93", "a2c": "#137A68",
          "ppo": "#2465A1", "ppo-sparse": "#A13859"}
LINE_STYLES: dict[str, tuple[Literal["--", ":", "-.", "-"] | tuple[float, tuple[float, ...]], str]] = {
    "random": ("--", "x"), "scripted": (":", "s"), "reinforce": ("-.", "^"),
    "a2c": ((0, (6, 2, 1, 2)), "D"), "ppo": ("-", "o"), "ppo-sparse": ("--", "v"),
}
RUNG_NAMES = {"easy": "Easy · Two-platform gap", "medium": "Medium · Diagonal jump", "hard": "Hard · Six-jump guided"}


def load_data(path, manifest):
    schedule = manifest["checkpoints"]
    samples = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != "sampled":
                continue
            key = row["course"], row["method"], int(row["tick"])
            seed = int(row["seed"])
            if seed in samples[key]:
                raise ValueError(f"duplicate sampled seed {key}/{seed}")
            samples[key][seed] = {"completion": 100 * float(row["completion"]),
                                  "route_progress": 100 * float(row["route_progress"]),
                                  "shaped_return": float(row["shaped_return"])}
    for course in manifest["courses"]:
        for method in METHODS:
            for tick in schedule:
                key = course["name"], method, tick
                if sorted(samples[key]) != list(SEEDS):
                    raise ValueError(f"missing sampled seeds for {key}")
    return samples


def observations(data, course, method, tick, metric):
    return np.array([data[course, method, tick][seed][metric] for seed in SEEDS])


def tint(color, strength):
    """Blend on white so SVG viewers without opacity support preserve legibility."""
    return to_hex(tuple(1 - strength * (1 - channel) for channel in to_rgb(color)))


def bar(ax, x, values, method):
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    color = COLORS[method]
    ax.bar(x, mean, width=0.68, color=tint(color, 0.24), edgecolor=tint(color, 0.30), zorder=0.4)
    ax.scatter(x + np.linspace(-0.27, 0.27, len(values)), values, color=COLORS[method], edgecolor="white",
               linewidth=0.4, s=14, zorder=4, clip_on=False)
    ax.errorbar(x, mean, yerr=se, color="#242A2E", capsize=3, lw=1.05, zorder=5, fmt="_")


def completion_axis(axis):
    axis.set_ylim(-5, 105)
    axis.set_yticks([0, 25, 50, 75, 100])


def learning_legend(fig, methods):
    handles = [Line2D([], [], color=COLORS[method], linestyle=LINE_STYLES[method][0], marker=LINE_STYLES[method][1],
                      markersize=4, markerfacecolor="white", label=LABELS[method]) for method in methods]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(methods), frameon=False, handlelength=2.4)


def learning_panel(ax, data, course, methods, ticks, metric):
    x = np.array(ticks) / 1000
    ax.set_title(RUNG_NAMES[course["rung"]], loc="left")
    completion_axis(ax)
    ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
    for method in methods:
        values = np.stack([observations(data, course["name"], method, tick, metric) for tick in ticks])
        mean, se = values.mean(axis=1), values.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
        color = COLORS[method]
        stroke, marker = LINE_STYLES[method]
        ax.fill_between(x, np.maximum(0, mean - se), np.minimum(100, mean + se),
                        color=tint(color, 0.14), lw=0, zorder=0.4)
        ax.plot(x, mean, color=color, linestyle=stroke, linewidth=1.35, marker=marker, markersize=3.5,
                markerfacecolor="white")
    if all(not observations(data, course["name"], method, tick, metric).any() for method in methods for tick in ticks):
        ax.text(0.5, 0.13, "Zero finishes for all methods", ha="center", transform=ax.transAxes)


def draw_learning_curves(data, courses, ticks):
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.7), layout="constrained")
    for idx, (ax, course) in enumerate(zip(axes, courses)):
        is_hard = course["rung"] == "hard"
        metric = "route_progress" if is_hard else "completion"
        learning_panel(ax, data, course, METHODS[:-1], ticks, metric)
        if is_hard:
            ax.set_title("Hard · Six-jump (route progress)", loc="left")
            ax.set_ylabel("Ordered route progress (%)")
            ax.text(0.5, 0.94, "0% full finishes for all methods", ha="center", va="top",
                    fontsize=7.2, color="#4E555B", transform=ax.transAxes)
        elif idx == 1:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Actual course completion (%)")
    fig.supxlabel("Training ticks (thousands)")
    learning_legend(fig, METHODS[:-1])
    return fig


def draw_final_comparison(data, courses, tick):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for ax, course in zip(axes, courses):
        ax.set_title(RUNG_NAMES[course["rung"]], loc="left")
        completion_axis(ax)
        for index, method in enumerate(METHODS[:-1]):
            bar(ax, index, observations(data, course["name"], method, tick, "completion"), method)
        ax.set_xticks(range(5), [LABELS[method] for method in METHODS[:-1]], rotation=33, ha="right")
        ax.set_xlim(-0.55, 4.55)
    axes[0].set_ylabel("Actual course completion (%)")
    return fig


def draw_reward_ablation(data, courses, tick):
    fig, axes = plt.subplots(3, 2, figsize=(5.6, 5.6), layout="constrained")
    for index, (course, row) in enumerate(zip(courses, axes)):
        for ax, metric in zip(row, ("completion", "shaped_return")):
            for x, method in enumerate(("ppo-sparse", "ppo")):
                bar(ax, x, observations(data, course["name"], method, tick, metric), method)
            ax.set_xticks([0, 1], ["Sparse", "Shaped"] if index == 2 else [])
            ax.set_xlim(-0.65, 1.65)
            if metric == "completion":
                completion_axis(ax)
            else:
                ax.axhline(0, color="#A3A9AD", lw=0.65, zorder=1)
                ax.margins(y=0.13)
        row[0].set_ylabel(RUNG_NAMES[course["rung"]].split(" · ")[0])
    axes[0, 0].set_title("Actual course completion (%)", loc="left")
    axes[0, 1].set_title("Common shaped episode return", loc="left")
    fig.supxlabel("PPO training reward")
    return fig


def draw_guided_progress(data, course, ticks):
    fig, ax = plt.subplots(figsize=(6.1, 2.85), layout="constrained")
    learning_panel(ax, data, course, METHODS, ticks, "route_progress")
    ax.set_ylabel("Ordered route progress (%)")
    ax.set_xlabel("Training ticks (thousands)")
    learning_legend(fig, METHODS)
    return fig


def draw_a2c_diagnostic(data, courses, ticks, archived, rollout_ticks):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.05), sharey=True, layout="constrained")
    matched_tick = max(tick for tick in ticks if tick <= archived["tick"])
    old = {(row["course"], row["seed"]): 100 * row["completion"] for row in archived["sampled"]}
    labels = [f"128-step A2C\n{archived['tick']:,} ticks\n{archived['optimizer_updates']:,} updates",
              f"5-step A2C\n{matched_tick:,} ticks\n{matched_tick // rollout_ticks:,} updates",
              f"5-step A2C\n{ticks[-1]:,} ticks\n{ticks[-1] // rollout_ticks:,} updates"]
    for ax, course in zip(axes, courses):
        name = course["name"]
        ax.set_title(RUNG_NAMES[course["rung"]], loc="left")
        completion_axis(ax)
        values = (np.array([old[name, seed] for seed in SEEDS]),
                  observations(data, name, "a2c", matched_tick, "completion"),
                  observations(data, name, "a2c", ticks[-1], "completion"))
        for index, values_at_tick in enumerate(values):
            bar(ax, index, values_at_tick, "random" if index == 0 else "a2c")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.55, 2.55)
    axes[0].set_ylabel("Actual course completion (%)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "figures")
    args = parser.parse_args()
    summary = json.loads((args.receipts / "summary.json").read_text(encoding="utf-8"))
    manifest = summary["manifest"]
    seeds_path = args.receipts / "seeds.csv"
    if manifest["schema"] == 2 and file_hash(seeds_path) != summary["seeds_csv_sha256"]:
        raise ValueError(f"seed receipt digest mismatch: {seeds_path}")
    data = load_data(seeds_path, manifest)
    ticks, courses = manifest["checkpoints"], manifest["courses"]
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                         "axes.titleweight": "normal", "axes.labelsize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "axes.axisbelow": True, "grid.color": "#D9DEE2", "grid.linewidth": 0.55,
                         "axes.edgecolor": "#90979C", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "text.color": "#242A2E", "svg.fonttype": "path",
                         "svg.hashsalt": "horizon-parkour-multiseed"})
    figures = [
        ("exp1-learning-curves", draw_learning_curves(data, courses, ticks)),
        ("exp1-final-comparison", draw_final_comparison(data, courses, ticks[-1])),
        ("exp2-sparse-vs-shaped", draw_reward_ablation(data, courses, ticks[-1])),
        ("exp1-guided-route-progress", draw_guided_progress(data, courses[-1], ticks)),
    ]
    if "archived_a2c" in summary:
        params = manifest["hyperparameters"]
        rollout_ticks = params["slots"] * params["a2c"]["n_steps"]
        figures.append(("exp1-a2c-rollout-diagnostic", draw_a2c_diagnostic(data, courses[:2], ticks,
                                                                         summary["archived_a2c"], rollout_ticks)))
    for name, fig in figures:
        fig.savefig(args.out / f"{name}.png", dpi=300)
        fig.savefig(args.out / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
