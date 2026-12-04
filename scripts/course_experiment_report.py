"""Index standalone ghosts and draw checkpoint curves for a course experiment."""

import argparse
from collections import defaultdict
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

from overnight_report import chart, read_rows, table, write_text


STYLE = """
body { margin: 2rem auto; max-width: 1150px; padding: 0 1rem; color: #e2eafa;
       background: #111922; font: 16px system-ui, sans-serif; }
a { color: #8edbff; }
section { margin: 2rem 0; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 380px), 1fr)); gap: 1rem; }
figure { margin: 0; padding: .75rem; background: #1a2634; border-radius: .5rem; }
figcaption { font-size: .85rem; }
svg { display: block; width: 100%; }
text { font-size: 12px; fill: #bac6d9; }
.grid { stroke: #47576a; stroke-width: .75; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; margin: .7rem 0; }
th, td { text-align: left; padding: .45rem; border-bottom: 1px solid #435267; }
code { color: #c2e9fa; }
"""


def html_page(title, content):
    return (f'<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{STYLE}</style>"
            f"<main><h1>{escape(title)}</h1>{content}</main></html>\n")


def link(root, destination, label):
    path = os.path.relpath(destination, root).replace(os.sep, "/")
    return f'<a href="{quote(path)}">{escape(label)}</a>'


def checkpoint_sections(root):
    grouped = defaultdict(list)
    for run in sorted((root / "runs").glob("*")):
        if not (run / "config.json").is_file():
            continue
        settings = json.loads((run / "config.json").read_bytes())
        course = json.loads((run / "course.json").read_bytes())
        rows = list(read_rows(run / "evaluations.jsonl"))
        if rows:
            grouped[course["id"]].append((run, settings, rows))
    for course_id, runs in grouped.items():
        yield f"<section><h2>{escape(course_id)}</h2>"
        for run, settings, rows in runs:
            yield f"<h3>{escape(run.name)}</h3>"
            yield "<p>" + " · ".join(
                link(root, run / name, label) for name, label in (
                    ("config.json", "Effective config"), ("evaluations.jsonl", "Checkpoint journal"),
                    ("evaluation-episodes.jsonl", "Individual attempts"),
                )
            ) + f" · Training seed {settings['seed']} · Demonstrations {len(settings['demonstrations'])}</p>"
            elapsed = rows[-1]["seconds"]
            stages = len(rows[0]["ordered_landing_counts"])
            rate = [("Sampled", [(row["seconds"], 100 * row["sampled_finish_rate"]) for row in rows]),
                    ("Greedy", [(row["seconds"], 100 * row["greedy_finish"]) for row in rows]),
                    ("Target", [(0, 80), (elapsed, 80)])]
            yield '<div class="charts">'
            yield chart("Finish rate", rate, elapsed, y_range=(0, 100), suffix="%")
            ordered = [
                (f"Jump {index + 1}", [(row["seconds"], 100 * row["ordered_landing_rates"][index])
                                      for row in rows]) for index in range(stages)
            ]
            for index in range(0, stages, 5):
                stop = min(index + 5, stages)
                yield chart(f"Ordered landings · jumps {index + 1}–{stop}", ordered[index:stop], elapsed,
                            y_range=(0, 100), suffix="%")
            yield "</div>"
            yield table(
                ("Checkpoint", "Phase", "Update", "Greedy", "Sampled", "Ordered landing counts",
                 "Train ticks", "Eval ticks", "Wall seconds", "Eval seed"),
                ((row["checkpoint"], row["phase"], row["update"], int(row["greedy_finish"]),
                  f"{row['sampled_finishes']}/{row['sampled_attempts']}", row["ordered_landing_counts"],
                  row["native_ticks"], row["evaluation_ticks"], f"{row['seconds']:.1f}", row["eval_seed"])
                 for row in rows),
            )
        yield "</section>"


def ghost_rows(root):
    for replay in sorted((root / "replays").glob("*.json")):
        if replay.name.endswith(".course.json"):
            continue
        snapshot = replay.with_name(replay.stem + ".course.json")
        if not snapshot.is_file():
            raise ValueError(f"missing frozen course for {replay}")
        trace = json.loads(replay.read_bytes())
        course = json.loads(snapshot.read_bytes())
        frames = trace["frames"]
        route = [tuple(target[axis] for axis in "xyz") for target in course["route"]["targets"]]
        passed = 0
        for frame in frames:
            block = frame.get("landed_on")
            if passed < len(route) and block is not None and tuple(block) == route[passed]:
                passed += 1
        status = frames[-1]["status"]
        passed += int(status == "success" and passed == len(route))
        yield (replay.stem, course["id"], status, passed, len(route) + 1, frames[-1]["tick"],
               trace.get("checkpoint") or "—", snapshot, replay)


def ghost_index(root):
    rows = [
        f"<tr><td><code>{escape(name)}</code></td><td>{escape(course)}</td><td>{escape(status)}</td>"
        f"<td>{passed}/{stages}</td><td>{ticks}</td><td>{escape(checkpoint)}</td>"
        f"<td>{link(root, replay, 'Replay')}</td><td>{link(root, snapshot, 'Course')}</td></tr>"
        for name, course, status, passed, stages, ticks, checkpoint, snapshot, replay in ghost_rows(root)
    ]
    return (
        "<p>Use the replay name with <code>/parkour replay load NAME</code>, then "
        "<code>/parkour replay play</code> in the matching Studio course.</p>"
        "<div class=scroll><table><thead><tr><th>Replay name</th><th>Course</th><th>Outcome</th>"
        "<th>Ordered landings</th><th>Ticks</th><th>Checkpoint</th><th>Trajectory</th>"
        "<th>Geometry</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    write_text(root / "learning-curves.html", html_page("Horizon learning curves", "".join(checkpoint_sections(root))))
    write_text(root / "replay-index.html", html_page("Horizon Studio ghost index", ghost_index(root)))


if __name__ == "__main__":
    main()
