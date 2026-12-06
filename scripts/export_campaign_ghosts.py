"""Package representative Studio ghosts from a sealed candidate evaluation."""

import argparse
import json
from math import ceil, floor
from pathlib import Path

from evaluate_campaign import file_digest
from overnight_report import write_bytes, write_json, write_text


def replay_bounds(course, frames):
    """Match Studio's standalone replay volume for a standing full-block player."""
    low = [min(block["position"][axis] for block in course["blocks"]) for axis in "xyz"]
    high = [max(block["position"][axis] for block in course["blocks"]) for axis in "xyz"]
    for frame in frames:
        x, y, z = frame["position"]
        a = (floor(x - .3), max(-64, floor(y) - 1), floor(z - .3))
        b = (ceil(x + .3) - 1, min(319, ceil(y + 1.8) - 1), ceil(z + .3) - 1)
        low = [min(lhs, rhs) for lhs, rhs in zip(low, a)]
        high = [max(lhs, rhs) for lhs, rhs in zip(high, b)]
    for index, axis in enumerate("xyz"):
        low[index] = min(low[index], course["goal"]["min"][axis] + int(axis == "y"))
        high[index] = max(high[index], course["goal"]["max"][axis] + int(axis == "y"))
    return low, high


def load_ghost(root, config, ghost):
    trace_path = (root / ghost["trace"]).resolve(strict=True)
    course_path = (root / ghost["course"]).resolve(strict=True)
    if not all(path.is_relative_to(root) for path in (trace_path, course_path)):
        raise ValueError("ghost leaves the audit directory")
    if file_digest(trace_path) != ghost["trace_sha256"] or file_digest(course_path) != ghost["course_sha256"]:
        raise ValueError("ghost changed after native verification")
    trace = json.loads(trace_path.read_bytes())
    course = json.loads(course_path.read_bytes())
    if (trace["action_version"] != 7 or trace["checkpoint"] != config["checkpoint"]
            or trace["frames"][0]["position"] != course["spawn"]["position"]
            or trace["frames"][-1]["status"] != ghost["status"]
            or trace["frames"][-1]["tick"] != ghost["verified_ticks"]):
        raise ValueError("ghost provenance, spawn, or terminal record is inconsistent")
    low, high = replay_bounds(course, trace["frames"])
    x, y, z = (b - a + 1 for a, b in zip(low, high))
    if max(x, y, z) > 64 or x * y * z > 16_384:
        return None
    return {"trace_source": trace_path, "course_source": course_path, "bounds": [low, high]}


def choose(root, config, summary):
    candidates = {"learned-ordinary-finish": [], "learned-unusual-finish": [], "learned-remaining-failure": []}
    all_ghosts = []
    for row in summary["courses"]:
        score = row["canonical"]["sampled"]
        for ghost in row["ghosts"]:
            all_ghosts.append((row, ghost))
            if ghost["role"] == "first-finish" and ghost["pose"] == 0:
                kind = "learned-ordinary-finish" if row["family"] == "ordinary" else "learned-unusual-finish"
                key = (row["family"] == "connected_strange", row["stages"], ghost["mode"] == "greedy", score["finishes"])
            elif ghost["role"].startswith("miss-") and ghost["pose"] == 0:
                kind = "learned-remaining-failure"
                stage = ghost["landings"] + 1
                survival = score["survival"][stage - 1]
                key = (True, survival["entered"] - survival["landed"], row["family"] != "ordinary", stage)
            elif ghost["role"] == "offset-miss":
                kind = "learned-remaining-failure"
                key = (False, 0, row["family"] != "ordinary", ghost["landings"] + 1)
            else:
                continue
            candidates[kind].append((key, row, ghost))
    selected = []
    selected_episodes, selected_traces, selected_courses = set(), set(), set()

    def add(name, requested_role, options):
        for row, ghost in options:
            episode = (row["course"], ghost["pose"], ghost["mode"], ghost["index"])
            if episode in selected_episodes or ghost["trace_sha256"] in selected_traces:
                continue
            paths = load_ghost(root, config, ghost)
            if paths is None:
                continue
            selected.append({**ghost, **paths, "name": name, "course_id": row["course"], "family": row["family"],
                             "kind": "learned_policy", "jump_count": row["stages"], "requested_role": requested_role})
            selected_episodes.add(episode)
            selected_traces.add(ghost["trace_sha256"])
            selected_courses.add(row["course"])
            return True
        return False

    missing = []
    for name, options in candidates.items():
        ordered = sorted(options, key=lambda item: item[0], reverse=True)
        if not add(name, name, ((row, ghost) for _, row, ghost in ordered)):
            missing.append(name)
    for index, requested_role in enumerate(missing, 1):
        # Prefer a distinct course and a complete canonical run when filling a missing role.
        ordered = sorted(all_ghosts, key=lambda item: (
            item[0]["course"] not in selected_courses, item[1]["status"] == "success",
            item[1]["pose"] == 0, item[1]["landings"], item[1]["mode"] == "greedy",
        ), reverse=True)
        if not add(f"learned-policy-fallback-{index:02}", requested_role, ordered):
            break
    return selected


def export(audit, out):
    audit = audit.resolve(strict=True)
    config = json.loads((audit / "config.json").read_bytes())
    summary = json.loads((audit / "summary.json").read_bytes())
    if config["suite"]["split"] != "final" or config["suite"]["freeze"]["role"] != "candidate":
        raise ValueError("expected the sealed evaluation of the frozen campaign candidate")
    checkpoint_hash = config["checkpoint_sha256"]
    if file_digest(Path(config["checkpoint"])) != checkpoint_hash:
        raise ValueError("frozen candidate checkpoint has changed")
    selected = choose(audit, config, summary)
    if len(selected) != 3:
        raise ValueError(f"expected three distinct Studio-compatible learned-policy ghosts, found {len(selected)}")
    out.mkdir(parents=True, exist_ok=False)
    entries = []
    for item in selected:
        name = item["name"]
        trace, course = f"{name}.json", f"{name}.course.json"
        write_bytes(out / trace, item.pop("trace_source").read_bytes(), replace=False)
        write_bytes(out / course, item.pop("course_source").read_bytes(), replace=False)
        entries.append({**item, "trace": trace, "course": course})
    write_json(out / "manifest.json", {"checkpoint_sha256": checkpoint_hash, "audit": str(audit), "ghosts": entries})
    notes = ["# Studio ghosts", "", "These Action v7 recordings come from the frozen learned policy. The paired "
             "course files provide the matching block geometry and spawn. Solver witnesses are "
             "published separately with the course suite.", "", "```powershell",
             f".\\scripts\\launch-minecraft.ps1 -ReplayRoot {out.as_posix()}", "```", "",
             "Open or import the matching course geometry in a local Creative save. Load the recording with "
             "`/parkour replay load NAME` and start playback with `/parkour replay play`.", ""]
    for row in entries:
        spawn = "canonical spawn" if row["pose"] == 0 else f"offset spawn {row['pose']}"
        notes.append(f"- `{row['name']}` covers {row['course_id']} ({row['family']}). "
                     f"It reached {row['landings']}/{row['jump_count']} landings from the {spawn} over {row['verified_ticks']} ticks.")
        if row["name"] != row["requested_role"]:
            notes[-1] += (f" It fills `{row['requested_role']}` using the evaluation's `{row['role']}` recording "
                          f"from {row['mode']} attempt {row['index']}.")
    write_text(out / "README.md", "\n".join(notes) + "\n")
    fallbacks = [{key: row[key] for key in ("name", "requested_role", "role", "course_id", "pose", "mode", "index")}
                 for row in entries if row["name"] != row["requested_role"]]
    print(json.dumps({"exported": [row["name"] for row in entries], "fallbacks": fallbacks,
                      "checkpoint_sha256": checkpoint_hash}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.audit, args.out)


if __name__ == "__main__":
    main()
