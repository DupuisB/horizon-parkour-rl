"""Frozen-suite and cross-checkpoint scorecards."""
from collections import Counter, defaultdict

import numpy as np

from figure_pack import BLUE, GRID, PALETTE, TEAL
from figure_pack import footer, heatmap, new, percent_axis, read, rows, save, SOURCES

FAMILIES = (
    "ordinary", "beam_takeoff", "connected_strange", "low_ceiling",
    "wall_wrap", "neo_left", "neo_right",
)
MECHANICS = (
    ("4+0", "4+0"), ("3+1", "3+1"), ("4x1", "4 × 1"), ("2bc-gap3", "2bc · gap 3"),
    ("3bc-gap3", "3bc · gap 3"), ("neo-1-aligned-dyp0", "Single aligned Neo"),
    ("neo-2-aligned-dyp0", "Double aligned Neo"),
    ("dense_multi_obstacle", "Dense multi-obstacle"), ("sparse_route", "Sparse route"),
)
DIVERSE = (
    ("Overnight\n44ch", "report-pack/receipts/matched/clearance", "checkpoint"),
    ("V2 Route\n103ch", "report-pack/receipts/matched/v2", "checkpoint"),
    ("V3 Runway\n197ch", "report-pack/receipts/matched/v3-runway", "checkpoint"),
    ("V3 vocab.\nextended", "diverse-plr/evaluation", "initial"),
    ("PLR V1\nuniform", "diverse-plr/evaluation", "uniform"),
    ("PLR V1\nprioritized", "diverse-plr/evaluation", "plr"),
    ("PLR V2\nuniform", "diverse-plr-v2/evaluation", "uniform"),
    ("PLR V2\nprioritized", "diverse-plr-v2/evaluation", "plr"),
    ("5M\nRunway", "diverse-plr-scale/stage-b-evaluation", "plr"),
    ("V4\nOld Voxel", "diverse-voxel-10k/baseline-voxel-eval", "checkpoint"),
    ("27M\nbest-dev", "diverse-voxel-10k/overnight-best-dev-eval", "plr"),
    ("27M\nfinal", "diverse-voxel-10k/overnight-final-eval", "plr"),
)
SEALED = (
    (
        "V2 final · 18 courses",
        (
            ("Original\n44ch", "v2-campaign/sealed-eval/historical"),
            ("V2 matched\n44ch", "v2-campaign/sealed-eval/matched_baseline"),
            ("V2 Route\n103ch", "v2-campaign/sealed-eval/candidate"),
            ("V3 Runway\n197ch", "v4-voxel/regressions/v2-final/historical"),
            ("V4\nOld Voxel", "v4-voxel/regressions/v2-final/candidate"),
        ),
    ),
    (
        "Sealed V3 · 28 courses",
        (
            ("Original\n44ch", "v3-campaign/sealed-eval/historical"),
            ("V3 matched\n44ch", "v4-voxel/regressions/v3-sealed/matched_baseline"),
            ("V2 Route\n103ch", None),
            ("V3 Runway\n197ch", "v4-voxel/regressions/v3-sealed/historical"),
            ("V4\nOld Voxel", "v4-voxel/regressions/v3-sealed/candidate"),
        ),
    ),
)


def diverse_data():
    evaluations = {}
    cohort = {}
    expected_protocol = None
    for label, directory, arm in DIVERSE:
        if directory not in evaluations:
            base = f"artifacts/{directory}"
            summary = read(f"{base}/summary.json")
            episodes_path = f"{base}/episodes.jsonl"
            episodes = rows(episodes_path)
            assert SOURCES[episodes_path] == summary["episodes_sha256"], directory
            protocol = tuple(summary[key] for key in (
                "freeze_sha256", "v3_suite_sha256", "seed", "samples", "pose",
            ))
            if expected_protocol is None:
                expected_protocol = protocol
            assert protocol == expected_protocol, directory
            evaluations[directory] = summary, episodes
        summary, episodes = evaluations[directory]
        selected = [row for row in episodes if row["arm"] == arm]
        for split in ("dev", "held-out", "v3"):
            selected_split = [row for row in selected if row["split"] == split]
            for key in ("all", "novel_occupancy"):
                subset = [row for row in selected_split if key == "all" or key in row["buckets"]]
                signature = {
                    (row["fingerprint"], attempt["mode"], attempt["index"], attempt["world_seed"])
                    for row in subset for attempt in row["attempts"]
                }
                assert cohort.setdefault((split, key), signature) == signature, (label, split, key)
                for mode in ("greedy", "sampled"):
                    attempts = [a for r in subset for a in r["attempts"] if a["mode"] == mode]
                    metric = summary["results"][split][arm].get(key, {}).get(mode)
                    if metric:
                        assert len(attempts) == metric["attempts"]
                        assert sum(a["status"] == "success" for a in attempts) == metric["solves"]
        yield label, {split: arms[arm] for split, arms in summary["results"].items()}, selected


def diverse_scorecard():
    data = list(diverse_data())
    contrasts = [
        ("dev", "all", "Dev\n188 courses"), ("held-out", "all", "Held-out\n188 courses"),
        ("held-out", "novel_occupancy", "Held-out unseen\n154 courses"),
        ("v3", "all", "Sealed V3\n28 courses"),
    ]
    title = "Cross-model benchmark on frozen spawns"
    fig = new(title, "One greedy and 16 sampled attempts per course · same course, mode, index and world seed", (15, 8.0))
    for i, mode in enumerate(("sampled", "greedy")):
        ax = fig.add_axes([0.23, 0.52 - i * 0.36, 0.71, 0.26])
        ax.set_ylabel(f"{mode.title()} solve rate", labelpad=15, fontweight="bold")
        values, counts = [], []
        for _, suites, _ in data:
            value_row, count_row = [], []
            for split, key, _ in contrasts:
                stat = suites[split][key][mode]
                value_row.append(stat["solve_rate"])
                count_row.append(f"{stat['solves']:,}/{stat['attempts']:,}")
            values.append(value_row)
            counts.append(count_row)
        heatmap(ax, np.transpose(values), [t[2] for t in contrasts], [r[0] for r in data],
                fontsize=8.5, counts=np.transpose(counts).tolist())
    footer(fig, "Unseen occupancy is defined against the original frozen diverse training split. Training recipes, budgets and starts differ.")
    save(fig, "benchmark-frozen-spawns", title,
         "The shared 404-spawn benchmark compares twelve checkpoints or arms, including retrospective Overnight clearance, V2 Route and V3 Runway. V3 vocab. extended is the distinct early PLR warm start. It includes dev, overall held-out, held-out unseen occupancy, and Sealed V3. The unseen subset uses the original diverse training manifest as its reference. The script verifies identical course fingerprints and attempt seeds across arms and checks raw solve counts against each summary.")


def archived_family_data():
    keys = ("seed", "samples", "offsets", "offset_samples", "position_radius",
            "yaw_radius", "hop_ticks", "tick_control", "action_version")
    for suite, actors in SEALED:
        suite_protocol = None
        suite_geometries = None
        suite_rows = []
        for label, directory in actors:
            if directory is None:
                suite_rows.append((label, None, None))
                continue
            path = f"artifacts/{directory}"
            config = read(f"{path}/config.json")
            data = read(f"{path}/summary.json")
            protocol = tuple(config[key] for key in keys)
            geometries = {course["course"]: course["course_sha256"] for course in data["courses"]}
            if suite_protocol is None:
                suite_protocol, suite_geometries = protocol, geometries
            assert protocol == suite_protocol and geometries == suite_geometries, directory
            suite_rows.append((label, data["groups"], config["temperature"]))
        yield suite, suite_rows


def historical_scorecards():
    datasets = list(archived_family_data())
    title = "Clearance, Runway and voxel on archived final suites"
    fig = new(title, "Original-spawn results · separate course banks · 100 sampled attempts plus one greedy per course", (12, 5.9))
    for i, (suite, actors) in enumerate(datasets):
        ax = fig.add_axes([0.22, 0.50 - 0.33 * i, 0.72, 0.20])
        ax.set_ylabel(suite, fontweight="bold")
        values, counts = [], []
        for mode in ("sampled", "greedy"):
            stats = [None if groups is None else groups["all"]["all"]["canonical"][mode]
                     for _, groups, _ in actors]
            values.append([None if stat is None else stat["finish_rate"] for stat in stats])
            counts.append([None if stat is None else f"{stat['finishes']:,}/{stat['attempts']:,}" for stat in stats])
        labels = [label if temp is None else f"{label}\nT {temp:g}" for label, _, temp in actors]
        heatmap(ax, values, ["Sampled", "Greedy"], labels, counts=counts)
    footer(fig, "Within each bank the course bytes and trial settings match. T is the recorded policy sampling temperature. N/A = no receipt.")
    save(fig, "benchmark-archived-suites", title,
         "Original-spawn solve rates for the archived V2 Final and Sealed V3 protocols. The original 44-channel clearance checkpoint, V2 matched 44-channel control, V2 route clearance, V3 runway clearance and V4 Old Voxel are shown where receipts exist. The V2 Route × Sealed V3 cell has no matching receipt. Compare within each course bank and account for the per-checkpoint temperatures.")

    # Read again to bind this figure's independent provenance.
    (suite, actors) = list(archived_family_data())[1]
    actors = [(label, groups) for label, groups, _ in actors if groups is not None]
    title = "Sealed V3 by course family"
    fig = new(title, "Archived 100-sample trial protocol · four courses per family, 400 sampled and four greedy attempts", (12, 6))
    for i, mode in enumerate(("sampled", "greedy")):
        ax = fig.add_axes([0.17 + i * 0.437, 0.15, 0.33, 0.51])
        ax.set_title(f"{mode.title()} finish rate", y=1.17, fontweight="bold")
        stats = [[groups["family"][family]["canonical"][mode] for _, groups in actors] for family in FAMILIES]
        heatmap(ax, [[s["finish_rate"] for s in line] for line in stats],
                [f.replace("_", " ").title() if i == 0 else "" for f in FAMILIES],
                [label for label, _ in actors], fontsize=8.5,
                counts=[[f"{s['finishes']}/{s['attempts']}" for s in line] for line in stats])
    footer(fig, "All four actors evaluated at temperature 1 on the same 28-course bank. Later 16-sample reruns have a separate figure.")
    save(fig, "sealed-v3-seven-families", title,
         "The original 100-sample-per-course Sealed V3 evaluation compares 44-channel historical and matched checkpoints, the 197-channel runway actor and the compact V4 voxel actor. V4 gained on beams and both Neo directions while losing finishes on wall wraps. The sampled and greedy rates are distinct measurements.")


def diverse_heatmaps():
    data = list(diverse_data())
    title = "Held-out mechanics across checkpoints"
    fig = new(title, "Frozen diverse held-out bank · mechanic buckets overlap · denominators per checkpoint at left", (15, 8.9))
    for i, mode in enumerate(("sampled", "greedy")):
        ax = fig.add_axes([0.21, 0.50 - i * 0.38, 0.745, 0.29])
        ax.set_ylabel(f"{mode.title()} solve rate", labelpad=14, fontweight="bold")
        stat = [[suites["held-out"][key][mode] for _, suites, _ in data] for key, _ in MECHANICS]
        assert all(len({s["attempts"] for s in line}) == 1 for line in stat)
        for (key, _), line in zip(MECHANICS, stat):
            for (_, _, episode_rows), metric in zip(data, line):
                outcomes = [
                    a["status"] == "success" for row in episode_rows
                    if row["split"] == "held-out" and key in row["buckets"]
                    for a in row["attempts"] if a["mode"] == mode
                ]
                assert (sum(outcomes), len(outcomes)) == (metric["solves"], metric["attempts"])
        heatmap(ax, [[s["solve_rate"] for s in line] for line in stat],
                [f"{label} · n={line[0]['attempts']}" for (_, label), line in zip(MECHANICS, stat)],
                [label for label, _, _ in data], fontsize=8.5)
    footer(fig, "One greedy and 16 sampled attempts per course. The 27M voxel checkpoints both record 0/128 sampled sparse-route finishes.")
    save(fig, "held-out-mechanic-heatmaps", title,
         "Nine certified mechanic buckets for the matched 188-course held-out suite. Numbers at left are attempts per checkpoint. The higher 27M flat aligned Neo and dense-course rates coexist with zero sparse-route finishes for either voxel checkpoint.")

    data = list(diverse_data())
    bank = read("artifacts/v3-campaign/sealed/suite.json")
    family_by_id = {row["id"]: row["family"] for row in bank["courses"]}
    title = "Sealed V3 retention in the diverse benchmark"
    fig = new(title, "Shared 16-sample protocol · four courses each across seven families", (15, 8))
    for i, mode in enumerate(("sampled", "greedy")):
        ax = fig.add_axes([0.20, 0.50 - i * 0.37, 0.755, 0.27])
        ax.set_ylabel(f"{mode.title()} solve rate", labelpad=14, fontweight="bold")
        aggregate = []
        for _, _, episodes in data:
            stats = defaultdict(list)
            for row in episodes:
                if row["split"] == "v3":
                    stats[family_by_id[row["id"]]].extend(
                        attempt["status"] == "success" for attempt in row["attempts"] if attempt["mode"] == mode
                    )
            assert all(len(stats[f]) == (64 if mode == "sampled" else 4) for f in FAMILIES)
            aggregate.append([sum(stats[f]) / len(stats[f]) for f in FAMILIES])
        heatmap(ax, np.transpose(aggregate), [f.replace("_", " ").title() for f in FAMILIES],
                [label for label, _, _ in data], fontsize=8.5)
    footer(fig, "Each cell uses 64 sampled or four greedy attempts. The archived 100-sample protocol uses different seeds and budgets.")
    save(fig, "sealed-v3-diverse-retention", title,
         "Sealed V3 family solve rates computed directly from serialized-spawn episode rows and frozen family membership. The 16-sample results describe the common diverse-protocol rerun and use a distinct sampling assignment from the archived 100-sample rates.")


def failures():
    title = "Why episodes ended before the finish"
    fig = new(title, "Failure rates use all sampled attempts as their denominators · each panel is a separate cohort", (12, 6.4))
    archive = []
    for label, actor in SEALED[1][1]:
        if actor is None:
            continue
        data = read(f"artifacts/{actor}/summary.json")["groups"]["all"]["all"]["canonical"]["sampled"]
        counts = data["failures"]
        assert sum(counts.values()) + data["finishes"] == data["attempts"]
        archive.append((label.replace("\n", " "), counts, data["attempts"]))
    diverse = []
    for label, _, episodes in diverse_data():
        if label not in {"5M\nRunway", "V4\nOld Voxel", "27M\nbest-dev", "27M\nfinal"}:
            continue
        counter = Counter(a["status"] for row in episodes if row["split"] == "held-out"
                          for a in row["attempts"] if a["mode"] == "sampled")
        total = sum(counter.values())
        counter.pop("success")
        diverse.append((label.replace("\n", " "), counter, total))
    for i, (data, name) in enumerate(((archive, "Sealed V3 · 2,800 per actor"), (diverse, "Diverse held-out · 3,008 per actor"))):
        ax = fig.add_axes([0.17 + 0.46 * i, 0.28, 0.32, 0.45])
        ax.set_title(name, loc="left", fontweight="bold")
        totals = sum((Counter(counts) for _, counts, _ in data), Counter())
        categories = [k for k, _ in totals.most_common(5)]
        if len(totals) > len(categories):
            categories.append("other")
        left = np.zeros(len(data))
        for j, category in enumerate(categories):
            vals = [
                (sum(n for key, n in counts.items() if key not in categories) if category == "other"
                 else counts.get(category, 0)) / attempts for _, counts, attempts in data
            ]
            label = {"fell": "Fell", "truncated": "Deadline"}.get(category, category.replace("_", " ").title())
            ax.barh(range(len(data)), vals, left=left, label=label, color=PALETTE[j], height=0.56)
            left += vals
        for y, v in enumerate(left):
            ax.text(v + 0.012, y, f"{v:.1%}", va="center", fontsize=9)
        ax.set_yticks(range(len(data)), [x[0] for x in data])
        ax.invert_yaxis()
        percent_axis(ax, axis="x", limit=0.82)
        ax.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.16), frameon=False, ncols=2, fontsize=8)
    footer(fig, "The archived suite has landing-failure diagnoses. The diverse runner records terminal status, including fall and deadline.")
    save(fig, "failure-outcomes", title,
         "Original-spawn Sealed V3 failure reasons and diverse held-out terminal statuses, each divided by all sampled attempts within its own evaluation. The archived panel groups infrequent reasons as Other. The diverse panel uses the recorded fell and truncated statuses.")


def plr_pairs():
    title = "Early PLR changed where the training budget went"
    fig = new(title, "Uniform and prioritized replay within each early recipe · 589,824 policy ticks per arm", (12, 6.2))
    ax = fig.add_axes([0.10, 0.22, 0.68, 0.52])
    categories = ("Dev", "Held-out", "Sealed V3", "Frontier")
    for i, directory in enumerate(("diverse-plr", "diverse-plr-v2")):
        summary = read(f"artifacts/{directory}/evaluation/summary.json")
        for j, arm in enumerate(("uniform", "plr")):
            training = read(f"artifacts/{directory}/{arm}/summary.json")
            assert training["final"]["trained_ticks"] == 589824
            values = [summary["results"][split][arm]["all"]["sampled"]["solve_rate"]
                      for split in ("dev", "held-out", "v3")]
            values.append(training["buckets"]["frontier"]["sampling_share"])
            bars = ax.bar(np.arange(len(categories)) + (2 * i + j - 1.5) * 0.20,
                          values, width=0.18, color=(BLUE, TEAL)[j],
                          alpha=(0.50, 1.0)[i], label=f"V{i+1} {'Uniform' if j == 0 else 'PLR'}")
            ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in values], padding=3, fontsize=8)
    ax.set_xticks(range(len(categories)), ["Dev\nsolve", "Held-out\nsolve", "Sealed V3\nsolve", "Frontier\ntick share"])
    ax.set_ylabel("Sampled solve rate or training share")
    ax.axvline(2.5, color=GRID, zorder=1)
    percent_axis(ax, limit=0.85)
    ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1), frameon=False, fontsize=9)
    footer(fig, "Eval uses 16 samples per spawn. Frontier is measured during training and is reported as a share of policy ticks.")
    save(fig, "early-plr-uniform-comparisons", title,
         "Within each fixed-budget early experiment, both arms started from the same V3 actor and share the 16-sample evaluation protocol. V1 PLR raised frontier share more than V2 PLR did. The final grouped bars describe training allocation, while the preceding groups describe sampled evaluation finishes.")


def benchmarks():
    historical_scorecards()
    diverse_scorecard()
    diverse_heatmaps()
    plr_pairs()
    failures()
