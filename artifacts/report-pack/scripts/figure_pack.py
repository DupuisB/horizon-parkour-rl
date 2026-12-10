"""Regenerate the report's static PNG and SVG figures from local evidence receipts."""
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACK = Path(__file__).resolve().parents[1]
OUT = PACK / "figures"
INK = "#162a3a"
MUTED = "#506575"
PAPER = "#f6f9fc"
GRID = "#dce5ed"
BLUE = "#265b9b"
TEAL = "#00796b"
ORANGE = "#ad561e"
PURPLE = "#6c4b99"
PALETTE = (BLUE, TEAL, ORANGE, PURPLE, "#a74263", "#51684c")
COLOR = LinearSegmentedColormap.from_list("rates", ["#edf6f6", "#9ed8cc", "#00665e"])
COLOR.set_bad("#e2e6eb")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.axisbelow": True, "svg.hashsalt": "horizon-parkour-report",
    "svg.fonttype": "path", "xtick.major.size": 0, "ytick.major.size": 0,
})

SOURCES = {}
GALLERY = []
HASHES = {}


def record(path):
    """Register a repository-relative source as an exact byte receipt."""
    path = Path(path)
    full_path = ROOT / path
    if path not in HASHES:
        with full_path.open("rb") as file:
            HASHES[path] = hashlib.file_digest(file, "sha256").hexdigest()
    SOURCES[path.as_posix()] = HASHES[path]
    return full_path


def read(path):
    return json.loads(record(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with record(path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def git_receipt(revision):
    output = subprocess.check_output(
        ["git", "show", "-s", "--format=%H%n%as%n%s", revision], cwd=ROOT, text=True,
        encoding="utf-8",
    )
    commit, date, subject = output.splitlines()
    SOURCES[f"git:{commit}"] = {"author_date": date, "subject": subject}
    return commit, date


def new(title, subtitle, size=(12, 6)):
    fig = plt.figure(figsize=size)
    fig.text(0.055, 0.94, title, fontsize=23, fontweight="bold", va="top")
    fig.text(0.055, 0.865, subtitle, fontsize=10.5, color=MUTED, va="top")
    return fig


def footer(fig, message):
    fig.text(0.055, 0.045, message, color=MUTED, fontsize=9, va="bottom")


def save(fig, slug, title, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{slug}.png", dpi=300, metadata={"Software": "Horizon Parkour report"})
    fig.savefig(OUT / f"{slug}.svg", metadata={"Date": None, "Title": title})
    plt.close(fig)
    GALLERY.append({"id": slug, "title": title, "caption": caption, "sources": dict(SOURCES)})
    SOURCES.clear()


def percent_axis(ax, axis="y", limit=1):
    if axis == "y":
        ax.set_ylim(0, limit)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.set_xlim(0, limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis=axis, color=GRID, linewidth=0.8)


def heatmap(ax, values, labels_y, labels_x, fontsize=9, counts=None):
    data = np.array(values, dtype=float)
    ax.imshow(np.ma.masked_invalid(data), aspect="auto", vmin=0, vmax=1, cmap=COLOR)
    ax.set_xticks(range(len(labels_x)), labels_x)
    ax.set_yticks(range(len(labels_y)), labels_y)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(labels_x), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels_y), 1), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=1.5)
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            label = "N/A" if np.isnan(val) else f"{val:.1%}"
            if counts and counts[i][j] is not None:
                label += "\n" + counts[i][j]
            ax.text(j, i, label, ha="center", va="center", fontsize=fontsize,
                    color="white" if val >= 0.77 else INK, linespacing=1.35)


def write_receipts():
    (OUT / "figure-receipts.json").write_text(
        json.dumps(GALLERY, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    lines = [
        "# Static figure evidence", "",
        "Regenerate from the repository root with "
        "`.\\.venv\\Scripts\\python.exe artifacts/report-pack/scripts/figure_pack.py`.",
        "The generator reads the existing local experiment archives and tracked receipts. "
        "PNG exports use 300 DPI and SVG exports embed glyph paths. "
        "The byte digests and full Git receipts are in [figure-receipts.json](figures/figure-receipts.json).",
        "",
    ]
    for item in GALLERY:
        slug = item["id"]
        lines.extend([
            f"## {item['title']}", "", item["caption"], "",
            f"[PNG](figures/{slug}.png) · [SVG](figures/{slug}.svg)", "", "Receipt inputs", "",
        ])
        for path, receipt in item["sources"].items():
            if path.startswith("git:"):
                lines.append(f"- `{path[4:]}` · {receipt['author_date']} · {receipt['subject']}")
            else:
                lines.append(f"- [`{path}`](../../{path}) · SHA-256 `{receipt}`")
        lines.append("")
    (PACK / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    # Share one receipt registry with the figure modules when executed as a script.
    import sys

    sys.modules["figure_pack"] = sys.modules[__name__]
    from figure_benchmarks import benchmarks
    from figure_campaigns import campaigns
    from figure_diagrams import diagrams
    from figure_generator import generator

    diagrams()
    campaigns()
    benchmarks()
    generator()
    write_receipts()
