"""Project timeline, system and policy schematics."""
from datetime import date
from math import cos, radians, sin
import re

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

from figure_pack import BLUE, GRID, INK, MUTED, ORANGE, PURPLE, TEAL
from figure_pack import footer, git_receipt, new, read, record, save


def canvas(fig):
    ax = fig.add_axes([0.055, 0.12, 0.89, 0.67])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    return ax


def card(ax, xy, width, height, title, lines, color=BLUE):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=2",
                                fc="white", ec=GRID, linewidth=1.1))
    ax.plot([x + 2, x + width - 2], [y + height, y + height], lw=3, color=color, solid_capstyle="round")
    ax.text(x + 1.8, y + height - 5, title, fontweight="bold", fontsize=12, va="top")
    ax.text(x + 1.8, y + height - 12.4, lines, fontsize=9.4, va="top", color=MUTED, linespacing=1.55)


def arrow(ax, start, end, color=MUTED, connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=color, linewidth=1.25,
                                 mutation_scale=12, connectionstyle=connection))


def timeline():
    milestones = (
        ("0090255", "Headless native physics", "Exercise Horizon's controlled tick\non pinned resources.", BLUE),
        ("8262af5", "Staged landing PPO", "Train on native contacts and\nvariable-duration actions.", BLUE),
        ("4fa9009", "V2 route clearance", "Add next-landing geometry and\ncurrent support information.", TEAL),
        ("b2eed2e", "V3 runway features", "Expose approach support, lips\nand obstacle clearance.", TEAL),
        ("62c3809", "V4 voxel occupancy", "Encode target-aligned blocks\nfor a spatial policy.", TEAL),
        ("51e22e4", "Certified course generation", "Verify diverse native witnesses\nand screen route shortcuts.", ORANGE),
        ("1c253c3", "Diverse PPO and PLR", "Freeze split geometry and compare\nuniform and prioritized replay.", PURPLE),
        ("2ac10c9", "5M Runway", "Scale witness starts, train pools\nand final benchmark evaluation.", PURPLE),
        ("d40bd89", "27M Voxel", "Scale to 10,000 certified courses\nand evaluate two checkpoints.", PURPLE),
    )
    title = "From native ticks to the 10k-course campaign"
    fig = new(title, "Repository milestones in research order · dates and short hashes are Git author receipts", (12, 7.0))
    ax = canvas(fig)
    for i, (commit, label, details, color) in enumerate(milestones):
        x, y = (i % 3) * 34.5, 70 - (i // 3) * 34
        digest, day = git_receipt(commit)
        card(ax, (x, y), 30.8, 28, label, details, color)
        ax.text(x + 1.8, y + 3, f"{date.fromisoformat(day):%d %b %Y}  ·  {digest[:7]}", fontsize=8,
                family="monospace", color=color, fontweight="bold")
    footer(fig, "Read left to right by row. Git dates mark selected implementation or integration commits.")
    save(fig, "milestone-timeline", title,
         "A Git-backed map from the first headless physics receipt through staged landing PPO, V2–V4 observation designs, certified geometry, diverse replay and the two scaled experiments. Dates are commit author dates and release integration points where indicated.")


def architecture():
    for path in ("docs/ARCHITECTURE.md", "docs/DECISIONS.md", "src/environment.rs", "src/python.rs"):
        record(path)
    pin = read("research/data/parkour_feasibility_v1.json")["horizon_commit"]
    title = "One physics tick serves training and replay"
    fig = new(title, "Native batch environment, Python policy worker and Parkour Studio", (12, 6.2))
    ax = canvas(fig)
    card(ax, (0, 60), 28, 31, "Course v1 JSON", "Creative export or generator\nBlocks, spawn and ordered targets")
    card(ax, (36, 60), 28, 31, "Rust batch environment", "Isolated world and player per slot\nShared resources, snapshot resets", TEAL)
    card(ax, (72, 60), 28, 31, "Pinned Horizon physics", f"Controlled movement and collisions\nMinecraft 26.3 · {pin[:8]}", TEAL)
    card(ax, (36, 8), 28, 31, "Python worker", "PyO3 observations and Action v7\nRollouts, PPO and checkpoints", PURPLE)
    card(ax, (72, 8), 28, 31, "Parkour Studio", "Creative authoring and run controls\nImmutable episode replays at 20 Hz", ORANGE)
    arrow(ax, (28.6, 75.5), (35.4, 75.5))
    arrow(ax, (64.6, 77.5), (71.4, 77.5))
    arrow(ax, (71.4, 72.5), (64.6, 72.5))
    arrow(ax, (48, 59), (48, 40))
    arrow(ax, (53, 40), (53, 59))
    arrow(ax, (64.6, 23.5), (71.4, 23.5))
    ax.text(55, 48, "Actions ↑\nObservations ↓", fontsize=8.8, color=MUTED, va="center")
    footer(fig, "The Rust batch calls Horizon's controlled tick. Studio launches the detached Python worker and reads replay artifacts.")
    save(fig, "system-architecture", title,
         "The Course v1 definition feeds the Rust batch and pinned Horizon simulation. Python sends actions and learns from native observations through PyO3. Parkour Studio authors courses, controls the detached worker and displays its immutable ghost replays.")


def action():
    source = record("src/python.rs").read_text(encoding="utf-8")
    record("src/environment.rs")
    record("docs/DECISIONS.md")
    turns = [float(x) for x in re.search(r"const TURNS: .*?= \[(.*?)\];", source).group(1).split(",")]
    assert len(turns) == 7
    title = "Action v7 sends six controls to each native tick"
    fig = new(title, "Five held controls and a relative yaw choice form one joint action packet", (12, 6))
    ax = canvas(fig)
    ax.add_patch(FancyBboxPatch((0, 5), 49, 89, boxstyle="round,pad=0,rounding_size=2",
                                fc="white", ec=GRID))
    left = (("Longitudinal", "Idle / forward / back"), ("Lateral", "Idle / left / right"),
            ("Jump", "Released / held"), ("Sprint", "Released / held"),
            ("Crouch", "Released / held"), ("Relative yaw", "Seven discrete turn offsets"))
    for i, (name, value) in enumerate(left):
        y = 83 - i * 13.5
        ax.text(2.5, y, name, fontweight="bold", va="center")
        ax.text(19, y, value, color=MUTED, va="center")
        if i < len(left) - 1:
            ax.plot([2.5, 46.5], [y - 6.4, y - 6.4], color=GRID)
    ax.text(74, 87, "Yaw choices from current heading", ha="center", fontweight="bold", fontsize=12)
    inset = fig.add_axes([0.54, 0.20, 0.40, 0.43])
    inset.set(xlim=(-0.59, 0.59), ylim=(-0.02, 1.23))
    inset.set_axis_off()
    for i, turn in enumerate(turns):
        # Expand the angular fan for legibility, with labels giving the actual turn.
        angle = radians(turn * 2)
        point = (sin(angle) * 0.86, cos(angle) * 0.86)
        arrow(inset, (0, 0.04), point, TEAL if turn == 0 else BLUE)
        label_y = 0.96 if i % 2 == 0 else 1.11
        inset.text((i - 3) * 0.167, label_y, f"{turn:+g}°" if turn else "0°",
                   color=TEAL if turn == 0 else INK, ha="center", fontsize=9)
    footer(fig, "Yaw fan enlarged for readability. Sprint releases immediately when off, and jump is level-triggered.")
    save(fig, "action-v7-packet", title,
         "Action v7 exposes longitudinal and lateral choices, three held buttons and a seven-way relative yaw increment. The arrow fan is expanded for legibility and the values come directly from the Rust action decoder.")


def representation():
    for path in ("docs/RL_ENVIRONMENT.md", "src/python/clearance.rs", "src/python/voxel.rs"):
        record(path)
    title = "Clearance probes, runway probes and voxel occupancy"
    fig = new(title, "Route observations read the same full-block geometry in different representations", (13, 7.2))
    ax = canvas(fig)
    card(ax, (0, 62), 30, 34, "Clearance · 44 → 89 → 103", "Base player and local state\n+ three-band body overlaps\n+ target/following support geometry", BLUE)
    card(ax, (35, 62), 30, 34, "Runway · 197", "103-channel route layout\n+ 94 support, lip, headroom and\nstanding-clearance measurements", TEAL)
    card(ax, (70, 62), 30, 34, "Voxel · 1,513", "17 proprioceptive/target values\n+ 8 × 17 × 11 binary occupancy\nHeight × depth × lateral", PURPLE)
    for i in range(5):
        for j in range(3):
            ax.add_patch(Rectangle((3.4 + 4.7 * i, 15 + j * 10), 4.35, 8.7,
                                   ec=BLUE, fc="#d7e7f7" if (i + j) % 3 else "#eef4fa", lw=1))
    ax.text(15, 48, "Three height bands", ha="center", fontsize=9, color=BLUE)
    ax.text(15, 8, "Body-volume overlap", ha="center", fontsize=9, color=MUTED)
    for i, depth in enumerate(np.linspace(38, 62, 10)):
        for j in range(3):
            ax.scatter(depth, 22 + 9 * j, s=27, color=TEAL if 3 <= i <= 6 and j == 1 else "#83b4ac")
    arrow(ax, (39, 51), (62, 51), TEAL)
    ax.text(50, 55, "Target bearing", ha="center", fontsize=9, color=TEAL)
    ax.text(50, 8, "Behind and ahead of the feet", ha="center", fontsize=9, color=MUTED)
    for layer in range(4):
        xx, yy = 73 + layer * 3.4, 14 + layer * 4.6
        for ix in range(5):
            for iy in range(4):
                ax.add_patch(Rectangle((xx + ix * 3.05, yy + iy * 5.1), 2.93, 4.9,
                                       facecolor="#bbb1d5" if (ix + iy + layer) % 4 == 0 else "#ece7f5",
                                       edgecolor="#ad9fc6", lw=0.55))
    ax.text(85, 8, "Schematic stack of height slices", ha="center", fontsize=9, color=MUTED)
    footer(fig, "Schematics are illustrative. Runway and voxel frames point toward the active target and fall back to player yaw.")
    save(fig, "observations-clearance-runway-voxel", title,
         "An engineering schematic of the 44/89/103-channel clearance family, the 197-channel runway extension and the 1,513-value voxel representation. Voxel occupancy uses 8 height slices, 17 depth positions and 11 lateral positions alongside 17 scalars. Illustrated samples show structure without depicting a course replay.")


def training():
    record("docs/DECISIONS.md")
    record("research/scripts/diverse_ppo.py")
    runway = read("artifacts/diverse-plr-scale/stage-b/config.json")["settings"]
    voxel = read("artifacts/diverse-voxel-10k/overnight/config.json")["settings"]
    keys = ("bc_weight", "v3_kl_weight", "live_kl_weight", "staged_start_prob")
    assert all(runway[k] == voxel[k] for k in keys)
    title = "How scaled PLR trains a warm-started PPO actor"
    fig = new(title, "Data flow in the 5M Runway and 27M Voxel campaigns", (13, 7.25))
    ax = canvas(fig)
    card(ax, (0, 69), 28, 27, "Certified training pool", "Witness-verified levels\nand frozen train split", BLUE)
    card(ax, (36, 69), 28, 27, "Prioritized level replay", "Absolute GAE priority\nwith 30% staleness mixture", TEAL)
    card(ax, (72, 69), 28, 27, "Native PPO rollout", "One level per rollout group\nFixed policy-tick budget", PURPLE)
    card(ax, (0, 34), 28, 27, "Behavior cloning (BC)", f"Imitate certified witness controls\nAuxiliary weight {runway['bc_weight']:g}", BLUE)
    card(ax, (36, 34), 28, 27, "Staged starts", f"{runway['staged_start_prob']:.0%} configured practice probability\nReplay a certified native prefix", TEAL)
    card(ax, (72, 34), 28, 27, "Actor / critic update", "On-policy PPO plus auxiliary\nBC and archived-state KL terms", PURPLE)
    card(ax, (0, 0), 28, 27, "Archived V3 rehearsal", f"Anchor logits to warm start with KL\nArchived {runway['v3_kl_weight']:g} · live {runway['live_kl_weight']:g}", ORANGE)
    card(ax, (72, 0), 28, 27, "Frozen evaluation", "Greedy and sampled trials\nStart at the serialized spawn", ORANGE)
    for start, end in [((28.7, 82), (35.3, 82)), ((64.7, 82), (71.3, 82)),
                       ((86, 68), (86, 62)), ((86, 33), (86, 28)),
                       ((63, 60), (72, 71)), ((14, 68), (14, 62)),
                       ((28.7, 46), (71.3, 46)), ((28.7, 14), (71.3, 36))]:
        if start == (28.7, 46):
            # Route behavior-cloning supervision along the gap above the middle card.
            ax.plot([28.7, 32, 32, 69, 69], [46, 46, 64, 64, 52], color=MUTED, lw=1.25)
            arrow(ax, (69, 52), (71.3, 52))
        elif start == (28.7, 14):
            ax.plot([28.7, 67, 67], [14, 14, 39], color=MUTED, lw=1.25)
            arrow(ax, (67, 39), (71.3, 39))
        else:
            arrow(ax, start, end)
    arrow(ax, (76, 96), (60, 96), TEAL, "arc3,rad=0.45")
    ax.text(68, 100, "Rollout feedback", ha="center", fontsize=8.4, color=TEAL)
    footer(fig, "Witness restoration ticks are accounted for separately from the policy tick budget.")
    save(fig, "ppo-plr-bc-staged-kl", title,
         "Prioritized level replay uses mean absolute GAE and a 30% staleness mixture to select certified levels. Staged starts restore a native witness prefix. The policy update combines on-policy PPO with behavior cloning and KL rehearsal on archived V3 train states. Both scaled configurations pass the same stage probability and auxiliary weights shown. Evaluation starts at the serialized spawn.")


def diagrams():
    timeline()
    architecture()
    action()
    representation()
    training()
