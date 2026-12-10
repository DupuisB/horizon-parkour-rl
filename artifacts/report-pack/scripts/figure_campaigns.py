"""Learning traces and checkpoint selection figures."""
from pathlib import PureWindowsPath

from matplotlib.ticker import MaxNLocator

from figure_pack import BLUE, GRID, ORANGE, PALETTE, TEAL
from figure_pack import footer, new, percent_axis, read, rows, save


def staged():
    runs = (
        ("Initial", "staged-course"), ("Forward probe", "staged-course-forward-probe"),
        ("Longer budget", "staged-course-longer"), ("Live prefix", "staged-live-1"),
    )
    title = "Early staged training stalled before full-course completion"
    fig = new(title, "Four archived runs · from-spawn evaluations on the same course · 100 sampled attempts per checkpoint",
              (12, 7))
    course = None
    for i, (name, directory) in enumerate(runs):
        base = f"artifacts/{directory}"
        series = rows(f"{base}/evaluations.jsonl")
        spec = read(f"{base}/course.json")
        read(f"{base}/config.json")
        if course is None:
            course = spec
        assert spec == course
        target_count = len(spec["route"]["targets"]) + 1
        assert all(r["sampled"]["episodes"] == 100 and r["sampled"]["finish_rate"] == 0 for r in series)
        ax = fig.add_axes([0.12 + i % 2 * 0.45, 0.51 - i // 2 * 0.36, 0.37, 0.26])
        xx = [r["native_ticks"] / 1000 for r in series]
        ax.plot(xx, [r["sampled"]["most_landings"] for r in series], "o-", color=TEAL, lw=2, ms=4, label="Best sampled")
        ax.step(xx, [r["depth"] for r in series], "s--", where="post", color=BLUE, lw=1.7, ms=3, label="Curriculum depth")
        ax.axhline(target_count, color=ORANGE, ls=":", label="Full course")
        ax.set(xlim=(-10, 555), ylim=(-0.2, target_count + 0.5), yticks=range(target_count + 1))
        ax.grid(axis="y", color=GRID)
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xlabel("Recorded native ticks (thousands)")
        if i % 2 == 0:
            ax.set_ylabel("Ordered landings / depth")
        if i == 0:
            ax.legend(loc="center right", fontsize=8, frameon=False)
    footer(fig, "Curriculum depth records the requested practice stage. The best sampled attempt records actual from-spawn landings.")
    save(fig, "early-staged-progression", title,
         "Raw fixed-course evaluation traces for four early staged experiments. Each checkpoint used 100 sampled from-spawn attempts. Practice depth could exceed observed from-spawn landings. Across these plotted checkpoints the best sampled attempt reached three ordered landings and none finished the course.")


def run_line(ax, sequence, label, index, domain="trained_ticks", local=False):
    x = [r[domain] / (1e6 if domain == "trained_ticks" else 1) for r in sequence]
    rate = [sum(c["sampled_finishes"] for c in r["courses"]) /
            sum(c["sampled_attempts"] for c in r["courses"]) for r in sequence]
    ax.plot(x, rate, "o-", color=PALETTE[index], lw=1.8, ms=3.5, label=label)
    if local:
        ax.set_xlim(left=0)


def tuning_curves():
    specs = [
        ("V2", "v2-campaign", 62,
         (("main-v3-clone-clearance", "44ch"), ("main-v3-clone-clearance_3d_route", "103ch route")),
         (("main-v3-ppo-clearance", "44ch"), ("main-v3-ppo-clearance_3d_route", "103ch route"))),
        ("V3", "v3-campaign", 42,
         (("full-01-clone-clearance", "44ch"), ("full-01-clone-runway", "197ch runway")),
         (("full-01-ppo-clearance", "44ch"), ("full-01-ppo-runway", "197ch runway"))),
        ("V4", "v4-voxel", 42,
         (("clone-compact", "Compact CNN"), ("clone-deep", "Deep CNN")),
         (("ppo", "Compact PPO"), ("follow-up", "Targeted follow-up"))),
    ]
    title = "V2–V4 policy training on development courses"
    fig = new(title, "Sampled finish rates in selected cloning and PPO experiments · 20 attempts per tuning course",
              (13, 9.9))
    for i, (version, base, num_courses, cloning, ppo) in enumerate(specs):
        for j, (stage, entries) in enumerate((("Cloning", cloning), ("PPO", ppo))):
            ax = fig.add_axes([0.10 + j * 0.46, 0.65 - i * 0.27, 0.38, 0.17])
            cohort = None
            for k, (directory, label) in enumerate(entries):
                sequence = rows(f"artifacts/{base}/{directory}/evaluations.jsonl")
                for r in sequence:
                    current = {c["course_sha256"] for c in r["courses"]}
                    cohort = current if cohort is None else cohort
                    assert current == cohort and len(current) == num_courses, directory
                    assert all(c["sampled_attempts"] == 20 for c in r["courses"]), directory
                run_line(ax, sequence, label, k, domain="counter" if j == 0 else "trained_ticks", local=True)
            ax.set_title(f"{version} {stage} · {num_courses} courses", loc="left", fontweight="bold")
            percent_axis(ax)
            ax.set_xlabel("Cloning epoch" if j == 0 else "Phase-local policy ticks (millions)")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.legend(loc="lower right" if i == 0 else "lower center", frameon=False, fontsize=8)
    footer(fig, "Each row represents its own development campaign. V4 PPO follow-up begins from a checkpoint and resets its tick counter.")
    save(fig, "v2-v3-v4-development-progression", title,
         "Selected recorded V2 route, V3 runway and V4 voxel training experiments. Each curve uses original-spawn sampled finishes divided by the replay budget at each checkpoint. The script checks course digests and attempts within each panel. The V4 follow-up continues training with a new local tick counter. These development runs use different courses or recipes across campaigns.")


def selection():
    paths = [
        ("V2", "v2-campaign/development-shortlist.json"),
        ("V3", "v3-campaign/final-development-ranking.json"),
        ("V4", "v4-voxel/development-ranking.json"),
    ]
    title = "Development audits before checkpoint freeze"
    fig = new(title, "Recorded shortlist scores · each campaign applies its own selection rule and gates", (12, 7.5))
    for i, (version, path) in enumerate(paths):
        ranked = read("artifacts/" + path)["ranked"][:6]
        ax = fig.add_axes([0.30, 0.65 - i * 0.26, 0.61, 0.15])
        labels, scores = [], []
        for row in ranked:
            if version == "V2":
                labels.append(row["candidate"].removeprefix("confirm-").replace("clearance_3d", "3D"))
                scores.append(row["score"])
            else:
                path = PureWindowsPath(row["audit"])
                labels.append(f"{path.parent.name}/{path.name}" if version == "V3" else path.name)
                scores.append(row["score"][2])
        bars = ax.barh(range(len(ranked)), scores, color=[TEAL, *([BLUE] * (len(ranked) - 1))], height=0.58)
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=8)
        ax.set(yticks=range(len(ranked)), yticklabels=labels, xlim=(0, 1))
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{version} development ranking · first {len(ranked)} rows", loc="left", fontweight="bold")
        ax.grid(axis="x", color=GRID)
    footer(fig, "Teal marks the first row in the recorded audit. The rank scores are campaign-specific.")
    save(fig, "development-checkpoint-audits", title,
         "The first six recorded rows from each development ranking, or every row when fewer exist. Colors mark the leading recorded entry. The campaigns applied their own qualification or robustness rules before freeze, and the values do not constitute a common cross-model metric.")


def scale_learning():
    paths = [
        ("5M Runway", "artifacts/diverse-plr-scale/stage-b", BLUE),
        ("27M Voxel", "artifacts/diverse-voxel-10k/overnight", TEAL),
    ]
    series = []
    title = "5M Runway and 27M Voxel learning curves"
    fig = new(title, "Development monitor · 188 original spawns and four sampled attempts per course, per checkpoint",
              (12, 6))
    ax = fig.add_axes([0.13, 0.20, 0.79, 0.57])
    for label, path, color in paths:
        data = rows(f"{path}/learning-curve.jsonl")
        final = read(f"{path}/summary.json")["final"]["trained_ticks"]
        assert data[-1]["trained_ticks"] == final
        x = [r["trained_ticks"] / 1e6 for r in data]
        sampled = [r["dev"]["all"]["sampled"] for r in data]
        assert all(r["attempts"] == 752 for r in sampled)
        ax.plot(x, [r["solve_rate"] for r in sampled], "o-", lw=2, ms=4, color=color, label=f"{label} · solve")
        ax.plot(x, [r["mean_progress"] for r in sampled], "--", lw=1.6, color=color, alpha=0.7,
                label=f"{label} · mean progress")
        if "27M" in label:
            index = max(range(len(sampled)), key=lambda i: sampled[i]["solve_rate"])
            best = sampled[index]["solve_rate"]
            ax.annotate(f"Best dev {best:.2%}\n{x[index]:.2f}M ticks", (x[index], best), xytext=(4, -44),
                        textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": TEAL})
        series.append((label, data, color))
    ax.set(xlabel="Policy ticks (millions)", ylabel="Sampled rate / route progress", xlim=(0, 28))
    percent_axis(ax)
    ax.legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
    footer(fig, "Each line starts at its first recorded monitor evaluation. The runs have different warm starts, encoders and training pools.")
    save(fig, "diverse-learning-curves", title,
         "Sampled solve and mean route progress from each run's four-sample development monitor. The first maximum marks the 27M best-dev checkpoint. The independently rerun 16-sample rates appear in the frozen-spawn benchmark.")

    title = "How PLR spent the training budget"
    fig = new(title, "Cumulative policy-tick share from logged checkpoints · label buckets can overlap", (12, 6))
    buckets = (
        ("v1_general", "V1 general"), ("v2", "V2"), ("hard_gaps", "Hard gaps"),
        ("flat_aligned_neos", "Flat aligned Neos"), ("dense_multi_obstacle", "Dense"), ("sparse_route", "Sparse"),
    )
    for i, (label, _, _) in enumerate(series):
        data = rows(f"{paths[i][1]}/learning-curve.jsonl")
        ax = fig.add_axes([0.10 + i * 0.45, 0.21, 0.37, 0.55])
        for j, (bucket, desc) in enumerate(buckets):
            ax.plot([r["trained_ticks"] / 1e6 for r in data],
                    [r["sampling"][bucket]["sampling_share"] for r in data],
                    "o-" if bucket == "v2" else ("--" if bucket == "hard_gaps" else "-"),
                    color=PALETTE[j], lw=1.8, ms=3, label=desc)
        percent_axis(ax)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel("Policy ticks (millions)")
        if i == 0:
            ax.set_ylabel("Cumulative tick share")
        else:
            ax.legend(loc="center right", bbox_to_anchor=(1, 0.53), ncols=2, fontsize=8, frameon=False)
    footer(fig, "V1 and V2 partition draws. Mechanic buckets overlap. In the 27M logs every V2 course also carries the hard-gaps tag.")
    save(fig, "plr-training-share", title,
         "Cumulative sampled policy-tick share by generator and mechanically tagged groups. Reports are aligned to each run's actual policy ticks with separate horizontal scales. Hard-gaps and V2 curves coincide for the 27M run by definition of its logged tags, and other mechanical labels can overlap.")


def campaigns():
    staged()
    tuning_curves()
    selection()
    scale_learning()
