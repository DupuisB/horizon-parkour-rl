"""Render exact paired sealed evaluation counts and locate route bottlenecks."""

import argparse
import json
from pathlib import Path

from overnight_report import write_text


ACTORS = ("candidate", "matched_baseline", "historical")
LABELS = ("Candidate", "Matched clearance", "Overnight")
PROTOCOL_FIELDS = ("seed", "samples", "slots", "offsets", "offset_samples", "position_radius", "yaw_radius",
                   "action_version", "tick_control", "physics", "native_sha256", "runner_sha256",
                   "python_sources_sha256", "dependency_versions")


def evaluation_pose_keys(summary):
    return [
        (row["course"], [(pose["pose"], pose["seed"], pose["course_sha256"]) for pose in row["poses"]])
        for row in summary["courses"]
    ]


def read_results(root, *, split="final", samples=100):
    configs, summaries = {}, {}
    for actor in ACTORS:
        config = json.loads((root / actor / "config.json").read_bytes())
        summary = json.loads((root / actor / "summary.json").read_bytes())
        if (config["suite"]["split"] != split or config["suite"]["freeze"]["role"] != actor
                or config["samples"] != samples or config["offsets"] < 1
                or any(config[key] != 0 for key in ("practice_starts", "prefix_ticks", "training_updates"))):
            raise ValueError(f"invalid {split} evaluation provenance: {actor}")
        for course in summary["courses"]:
            if (len(course["poses"]) != config["offsets"] + 1
                    or course["canonical"]["sampled"]["attempts"] != samples or course["canonical"]["greedy"]["attempts"] != 1
                    or course["offset"]["sampled"]["attempts"] != config["offsets"] * config["offset_samples"]
                    or course["offset"]["greedy"]["attempts"] != config["offsets"]):
                raise ValueError(f"attempt counts differ from the evaluation protocol: {actor}/{course['course']}")
        configs[actor] = config
        summaries[actor] = summary
    original = configs[ACTORS[0]]
    identities = [(row["course"], row["course_sha256"]) for row in summaries[ACTORS[0]]["courses"]]
    poses = evaluation_pose_keys(summaries[ACTORS[0]])
    for actor in ACTORS[1:]:
        config = configs[actor]
        if (any(config[field] != original[field] for field in PROTOCOL_FIELDS)
                or config["suite"]["sha256"] != original["suite"]["sha256"]
                or config["suite"]["freeze"]["sha256"] != original["suite"]["freeze"]["sha256"]
                or evaluation_pose_keys(summaries[actor]) != poses
                or [(row["course"], row["course_sha256"]) for row in summaries[actor]["courses"]] != identities):
            raise ValueError(f"{split} suite, freeze, or trial bank differs for {actor}")
    return configs, summaries


def table(headers, rows):
    return ["| " + " | ".join(parts) + " |" for parts in (headers, ["---"] * len(headers), *rows)]


def counts(metrics):
    return " · ".join(f"{metrics[mode]['finishes']}/{metrics[mode]['attempts']}" for mode in ("greedy", "sampled"))


def bottleneck(metrics):
    reached = metrics["sampled"]["survival"]
    jump = max(reached, key=lambda row: (row["entered"] - row["landed"], row["entered"]))
    if jump["entered"] == jump["landed"]:
        return "—"
    return f"J{jump['jump']} {jump['landed']}/{jump['entered']}"


def render(configs, summaries, evaluation_path="sealed-eval"):
    config = configs["candidate"]
    course_count = len(summaries["candidate"]["courses"])
    title = "Sealed evaluation" if config["suite"]["split"] == "final" else config["suite"]["benchmark"]["name"] + " regression"
    lines = [f"## {title}", "",
             f"The shared seed was `{config['seed']}` across {course_count} courses. Each arm ran one greedy and "
             f"{config['samples']} sampled attempts at the original spawn, plus {config['offsets']} seeded offsets per course with one "
             f"greedy and {config['offset_samples']} sampled attempts at each offset. The offset bank used a "
             f"{config['position_radius']}-block radius and ±{config['yaw_radius']}° yaw.", "",
             "Each pair of counts gives greedy first, then sampled. Per-course bottlenecks show the number of landings "
             "over the number of sampled attempts entering the jump with the most losses.", ""]
    for source, title in (("canonical", "Original spawn by family"), ("offset", "Offset spawns by family")):
        lines.extend([f"### {title}", ""])
        rows = []
        for family in (*summaries["candidate"]["groups"]["family"], "All"):
            key, member = ("all", "all") if family == "All" else ("family", family)
            members = [summaries[actor]["groups"][key][member] for actor in ACTORS]
            rows.append([family, str(members[0]["courses"]), *(counts(value[source]) for value in members)])
        lines.extend(table(["Family", "Courses", *LABELS], rows))
        lines.append("")

    lines.extend(["### Original spawn by course", ""])
    rows = []
    for cases in zip(*(summaries[actor]["courses"] for actor in ACTORS), strict=True):
        course = cases[0]
        rows.append([course["course"], course["family"], str(course["stages"]),
                     *(counts(row["canonical"]) for row in cases), *(bottleneck(row["canonical"]) for row in cases)])
    lines.extend(table(["Course", "Family", "Jumps", *LABELS,
                        "Candidate bottleneck", "Matched bottleneck", "Overnight bottleneck"], rows))
    lines.extend(["", "### Offset spawns by course", ""])
    rows = [[cases[0]["course"], *(counts(row["offset"]) for row in cases)]
            for cases in zip(*(summaries[actor]["courses"] for actor in ACTORS), strict=True)]
    lines.extend(table(["Course", *LABELS], rows))
    lines.extend(["", "### Annotated obstacle jumps from original spawn", "",
                  "Counts are sampled landings over attempts that reached each obstacle's approach stage.", ""])
    rows = []
    for family, entry in summaries["candidate"]["challenge_survival"].items():
        measures = [summaries[actor]["challenge_survival"][family]["canonical"]["sampled"] for actor in ACTORS]
        rows.append([family, str(entry["sites"]), *(f"{row['landed']}/{row['entered']}" for row in measures)])
    lines.extend(table(["Obstacle", "Sites", *LABELS], rows))
    lines.extend(["", "### Trial evidence", ""])
    for actor, label in zip(ACTORS, LABELS, strict=True):
        summary = summaries[actor]
        lines.append(f"- {label} ran {summary['native_ticks']:,} evaluation ticks and verified "
                     f"{summary['ghosts_verified']} ghosts. Full per-jump and per-pose counts are in "
                     f"[{actor}/summary.json]({evaluation_path}/{actor}/summary.json).")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True, help="directory with candidate, matched_baseline and historical audits")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("final", "regression"), default="final")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    configs, summaries = read_results(args.eval, split=args.split, samples=args.samples)
    write_text(args.out, render(configs, summaries, args.eval.name))


if __name__ == "__main__":
    main()
