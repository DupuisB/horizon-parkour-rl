"""Build a contact plate from actual archived Parkour Studio framebuffers."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
STATES = (
    ("Original course screen", "d1cedcf:docs/ux/evidence/before/1280x720-course.png"),
    ("Course-centered redesign", "019a161:docs/ux/evidence/after/1280x720-course.png"),
    ("Helix Spire · finished", "artifacts/night/studio-final/helix-spire/playback.png"),
    ("Razor Cutback · fell", "artifacts/night/studio-final/razor-cutback-miss-04/playback.png"),
)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4), facecolor="#f7f6f0")
    fig.subplots_adjust(left=.039, right=.965, top=.84, bottom=.08, hspace=.21, wspace=.06)
    fig.text(.038, .956, "From course editing to watching the miss", fontsize=24,
             fontweight="bold", color="#172b39", va="top")
    fig.text(.039, .901, "Archived Horizon framebuffers  /  Studio redesign and Overnight holdout",
             fontsize=11, color="#4a5d69")
    sources = []
    for ax, (label, source) in zip(axes.flat, STATES, strict=True):
        raw = (subprocess.check_output(["git", "show", source], cwd=ROOT)
               if ":" in source else (ROOT / source).read_bytes())
        with Image.open(BytesIO(raw)) as screenshot:
            ax.imshow(screenshot.convert("RGB"), interpolation="none")
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold", color="#172b39")
        ax.set_axis_off()
        sources.append({"label": label, "source": source, "sha256": sha256(raw).hexdigest()})
    fig.text(.040, .033, "Bottom row shows archived learned-policy playback in disposable Creative saves.",
             fontsize=9.5, color="#4a5d69")
    destination = PACK / "figures/studio-history"
    destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    fig.savefig(destination.with_suffix(".svg"))
    (PACK / "receipts/studio-history.json").write_text(
        json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
