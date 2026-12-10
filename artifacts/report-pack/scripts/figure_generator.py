"""Feasibility, certified course coverage and training-pool composition."""
from collections import Counter
import re

from matplotlib.colors import ListedColormap

from figure_benchmarks import MECHANICS
from figure_pack import BLUE, GRID, INK, MUTED, ORANGE, PALETTE, TEAL
from figure_pack import footer, new, percent_axis, read, rows, save

AXES = {
    "gap_elevation": "Gap and elevation", "pad_momentum": "Pad and momentum",
    "ceiling": "Ceilings", "neo": "Neos", "walls_openings": "Walls and openings",
    "turn_rhythm": "Turns and rhythm", "clutter_palette": "Clutter and palette",
}
PUBLISHED = "artifacts/diverse-generator/batch-v1-certified"
CLASS = {"unproven": 1, "proven_tight": 2, "proven_easy": 3}


def feasibility():
    receipts = [
        "research/data/parkour_feasibility_v1.json",
        "research/data/parkour_feasibility_rhythm_v1.json",
        "research/data/parkour_feasibility_publication_v1.json",
    ]
    data = [cell for path in receipts for cell in read(path)["cells"]]
    published = read(f"{PUBLISHED}/summary.json")
    title = "Seven axes of native feasibility and publication"
    fig = new(title, "Native Action v7 feasibility specimens and the certified V1 batch answer different questions", (12, 6.0))
    left = fig.add_axes([0.17, 0.21, 0.32, 0.53])
    right = fig.add_axes([0.61, 0.21, 0.32, 0.53])
    categories = Counter((cell["axis"], cell["classification"]) for cell in data)
    bottoms = [0] * len(AXES)
    for label, color in (("proven_easy", TEAL), ("proven_tight", ORANGE), ("unproven", "#9aabb7")):
        counts = [categories[axis, label] for axis in AXES]
        left.barh(range(len(AXES)), counts, left=bottoms, color=color, height=0.62,
                  label=label.replace("_", " ").title())
        bottoms = [a + b for a, b in zip(bottoms, counts)]
    manifest = rows(f"{PUBLISHED}/manifest.jsonl")
    counts = [sum(bool(row["receipt"]["buckets"][axis]) for row in manifest) for axis in AXES]
    assert len(manifest) == published["published"]
    bars = right.barh(range(len(AXES)), counts, color=BLUE, height=0.62)
    right.bar_label(bars, padding=4, fontsize=8)
    right.set_xlim(0, 161)
    for ax in (left, right):
        ax.grid(axis="x", color=GRID)
        ax.set_yticks(range(len(AXES)), list(AXES.values()) if ax is left else [""] * len(AXES))
        ax.invert_yaxis()
    left.set(title=f"Feasibility specimens · {len(data)} total", xlabel="Specimen count")
    right.set(title=f"Certified V1 coverage · {len(manifest)} courses", xlabel="Courses carrying an axis tag")
    left.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.17), ncols=3, frameon=False, fontsize=8)
    footer(fig, "Unproven means bounded search did not produce a witness. Axis tags can co-occur on the same course.")
    save(fig, "seven-axis-feasibility", title,
         "The original Phase 0 and two follow-up feasibility receipts classify concrete specimens under pinned Horizon physics. The certified V1 manifest counts a course once per represented axis. This compares the scope of the feasibility tests with the breadth of the published batch.")


def gap_matrix():
    tested = read("research/data/parkour_feasibility_v1.json")["cells"]
    published = set(read(f"{PUBLISHED}/summary.json")["verified_gap_cells"])
    assert len(published) == 44
    by_bucket = {}
    for cell in tested:
        if cell["axis"] == "gap_elevation":
            bucket = cell["bucket"]
            by_bucket[bucket] = max(by_bucket.get(bucket, 0), CLASS[cell["classification"]])
    pattern = re.compile(r"(\d+)x(\d+)-dy(p?)(-?\d+)")
    tested_gaps = [m for key in by_bucket if (m := pattern.fullmatch(key))]
    gaps = sorted({(int(m[1]), int(m[2])) for m in tested_gaps})
    heights = [1, 0, -1, -2, -3]
    title = "All 44 measured gap and elevation cells were published"
    labels = ["+1", "0", "−1", "−2", "−3"]
    keys = [[f"{x}x{z}-dy{'p' if dy >= 0 else ''}{dy}" for x, z in gaps] for dy in heights]
    assert set(k for line in keys for k in line).issuperset(published)
    fig = new(title, "Certified V1 summary · Phase 0 feasibility classification uses the strongest recorded specimen per cell", (12, 5.7))
    ax = fig.add_axes([0.12, 0.25, 0.81, 0.53])
    colors = ListedColormap(["#e3e9ef", "#bdcbd4", "#f2cd9e", "#91d0c0"])
    ax.imshow([[by_bucket.get(k, 0) for k in line] for line in keys], vmin=0, vmax=3, cmap=colors, aspect="auto")
    ax.set(xticks=range(len(gaps)), xticklabels=[f"{x}×{z}" for x, z in gaps],
           yticks=range(len(heights)), yticklabels=labels, ylabel="Landing elevation Δy (blocks)",
           xlabel="Horizontal gap along course axes (blocks)")
    for yy, line in enumerate(keys):
        for xx, key in enumerate(line):
            if key in published:
                ax.scatter(xx, yy, color=INK, s=22)
    fig.text(0.12, 0.105, "●  Published cell", color=INK, fontsize=10)
    for i, (color, label) in enumerate(zip(colors.colors, ("Untested", "Unproven", "Proven tight", "Proven easy"))):
        x = 0.30 + i * 0.15
        fig.text(x, 0.105, "■", color=color, fontsize=12)
        fig.text(x + 0.018, 0.105, label, color=MUTED, fontsize=10)
    footer(fig, "A cell can include more than one tested approach. The published marker comes from the complete certified batch.")
    save(fig, "gap-elevation-44-cells", title,
         "Phase 0 gap/elevation cells colored by the strongest classification recorded for a concrete specimen. A dot marks each of the 44 verified gap cells populated by the certified V1 batch. Blank-color cells had no Phase 0 specimen for that horizontal gap and elevation pair.")


def pools():
    paths = [
        "research/data/diverse_plr_scale_train_v1.json",
        "research/data/diverse_voxel_train_10k_v1.json",
    ]
    pools = [read(path)["pool"] for path in paths]
    title = "Certified training pool balance"
    fig = new(title, "5M Runway pool · 1,090 courses     /     27M Voxel pool · 10,000 courses", (12, 7))
    ax = fig.add_axes([0.26, 0.19, 0.64, 0.57])
    keys = [("v1_general", "V1 general"), ("v2", "V2 hard pool"), *MECHANICS]
    for i, pool in enumerate(pools):
        positions = [j + 0.31 * (i - 0.5) for j in range(len(keys))]
        counts = [pool["buckets"][key] for key, _ in keys]
        bars = ax.barh(positions, [n / pool["count"] for n in counts], height=0.28,
                       color=(BLUE, TEAL)[i], label=("5M Runway", "27M Voxel")[i])
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4, fontsize=8)
    ax.set_yticks(range(len(keys)), [name for _, name in keys])
    ax.invert_yaxis()
    percent_axis(ax, axis="x", limit=1.03)
    ax.set_xlabel("Share of certified training courses")
    ax.legend(loc="lower right", frameon=False)
    footer(fig, "Bar labels give course counts. Mechanic labels can overlap. V1 and V2 are disjoint generator groups.")
    save(fig, "certified-pool-balance", title,
         "Training course counts and shares from the committed 1,090-course and 10,000-course pool freezes. V1 and V2 partition both pools. Mechanic bars are observed label counts, which can exceed the dedicated quota because a course can satisfy several mechanic tags.")

    pool = read(paths[1])["pool"]
    title = "Dedicated quotas and observed mechanic counts"
    fig = new(title, "10,000-course voxel pool · 3,300 V2 quota slots", (11, 6.7))
    ax = fig.add_axes([0.28, 0.16, 0.62, 0.62])
    for i, kind in enumerate(("quotas", "buckets")):
        xx = [j + 0.33 * (i - 0.5) for j in range(len(MECHANICS))]
        yy = [pool[kind][key] for key, _ in MECHANICS]
        bars = ax.barh(xx, yy, height=0.29, color=(ORANGE, TEAL)[i],
                       label=("Dedicated quota", "Observed mechanic count")[i])
        ax.bar_label(bars, fmt="%d", padding=4, fontsize=8)
    ax.set_yticks(range(len(MECHANICS)), [name for _, name in MECHANICS])
    ax.invert_yaxis()
    ax.set(xlim=(0, 3800), xlabel="Certified courses")
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="lower right", frameon=False)
    footer(fig, "Dedicated V2 quotas partition 3,300 slots. Observed mechanic counts include overlapping course tags.")
    save(fig, "voxel-pool-quotas", title,
         "The 10k freeze separates dedicated quota slots from every observed occurrence of the same mechanics. Narrow counts such as sparse routes match their quotas, while common tags such as 3+1 can occur across many quota groups.")


def publication_failures():
    revisions = (
        ("First full batch", "batch-v1"), ("Tiered rhythm", "batch-tiered"),
        ("Expanded screen", "batch-reviewed"), ("Explicit quotas", "batch-final"),
        ("Certified V1", "batch-v1-certified"),
    )
    data = [read(f"artifacts/diverse-generator/{folder}/summary.json") for _, folder in revisions]
    v2 = read("artifacts/diverse-generator/batch-v2-reviewed/summary.json")
    title = "Generator iteration and rejected candidates"
    fig = new(title, "V1 fixed-seed publication attempts · reviewed V2 failures shown separately", (12, 6))
    ax = fig.add_axes([0.20, 0.24, 0.49, 0.51])
    left = [0] * len(revisions)
    for i, reason in enumerate(("search", "shortcut", "replay")):
        values = [d["rejected_candidates"].get(reason, 0) for d in data]
        ax.barh(range(len(data)), values, left=left, height=0.57, color=PALETTE[i], label=reason.title())
        left = [a + b for a, b in zip(left, values)]
    ax.set_yticks(range(len(data)), [f"{label} · {row['published']}/{row['requested']}"
                                   for (label, _), row in zip(revisions, data)])
    ax.invert_yaxis()
    ax.set_xlabel("Rejected candidates")
    ax.set_title("V1 batch revisions · courses published", loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, frameon=False, fontsize=8)
    right = fig.add_axes([0.78, 0.32, 0.16, 0.35])
    v2_counts = Counter(row["code"] for row in v2["failures"])
    bars = right.bar(range(len(v2_counts)), v2_counts.values(), color=[BLUE, ORANGE], width=0.55)
    right.bar_label(bars, padding=3)
    right.set_xticks(range(len(v2_counts)), ["Search", "Aligned Neo"])
    right.set(ylim=(0, 7), title=f"Reviewed V2 · {v2['published']}/{v2['requested']}")
    right.grid(axis="y", color=GRID)
    footer(fig, "Candidate counts include retries. Search rejection records exhausted bounded search, while shortcut/replay record observed failures.")
    save(fig, "generator-rejections", title,
         "Fixed-seed V1 revisions show how the rejection diagnoses changed as the generator and oracle were refined. The final V1 batch fills all 140 requested slots. The reviewed V2 batch filled all 48 slots and recorded seven candidate failures across bounded search and aligned-Neo certification.")


def generator():
    feasibility()
    gap_matrix()
    pools()
    publication_failures()
