"""Plot the audited INF8250AE seed receipt as 300 DPI PNG and vector SVG."""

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
import numpy as np

from paper_multiseed import DEFAULT_ROOT, METHODS, SEEDS
from paper_multiseed_report import LABELS


COLORS = {"random": "#62676B", "scripted": "#9B4D16", "reinforce": "#6A4C93", "a2c": "#137A68",
          "ppo": "#2465A1", "ppo-sparse": "#A75029"}
LINE_STYLES: dict[str, tuple[Literal["--", ":", "-.", "-"] | tuple[float, tuple[float, ...]], str]] = {
    "random": ("--", "x"), "scripted": (":", "s"), "reinforce": ("-.", "^"),
    "a2c": ((0, (6, 2, 1, 2)), "D"), "ppo": ("-", "o"),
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


def draw_learning_curves(data, courses, ticks):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=True, layout="constrained")
    handles = []
    for method in METHODS[:-1]:
        stroke, marker = LINE_STYLES[method]
        handles.append(Line2D([], [], color=COLORS[method], linestyle=stroke, marker=marker, markersize=4,
                              label=LABELS[method]))
    x = np.array(ticks) / 1000
    for ax, course in zip(axes, courses):
        ax.set_title(RUNG_NAMES[course["rung"]], loc="left")
        completion_axis(ax)
        ax.set_xticks(np.linspace(0, x[-1], 5).round())
        for index, method in enumerate(METHODS[:-1]):
            values = np.stack([observations(data, course["name"], method, tick, "completion") for tick in ticks])
            mean, se = values.mean(axis=1), values.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))
            color = COLORS[method]
            stroke, marker = LINE_STYLES[method]
            ax.fill_between(x, np.maximum(0, mean - se), np.minimum(100, mean + se),
                            color=tint(color, 0.15), lw=0, zorder=0.4)
            ax.plot(x, mean, color=color, linestyle=stroke, linewidth=1.25, marker=marker, markersize=3.7,
                    markerfacecolor="white", markevery=(index / 38, 0.15))
    axes[0].set_ylabel("Actual course completion (%)")
    fig.supxlabel("Training ticks (thousands)")
    fig.legend(handles=handles, loc="outside upper center", ncols=5, frameon=False, handlelength=2.4)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "figures")
    args = parser.parse_args()
    manifest = json.loads((args.receipts / "summary.json").read_text(encoding="utf-8"))["manifest"]
    data = load_data(args.receipts / "seeds.csv", manifest)
    ticks, courses = manifest["checkpoints"], manifest["courses"]
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                         "axes.titleweight": "normal", "axes.labelsize": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "axes.axisbelow": True, "grid.color": "#D9DEE2", "grid.linewidth": 0.55,
                         "axes.edgecolor": "#90979C", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "text.color": "#242A2E", "svg.fonttype": "path",
                         "svg.hashsalt": "inf8250ae-paper-multiseed"})
    figures = (
        ("exp1-learning-curves", draw_learning_curves(data, courses, ticks)),
        ("exp1-final-comparison", draw_final_comparison(data, courses, ticks[-1])),
        ("exp2-sparse-vs-shaped", draw_reward_ablation(data, courses, ticks[-1])),
    )
    for name, fig in figures:
        fig.savefig(args.out / f"{name}.png", dpi=300)
        fig.savefig(args.out / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
