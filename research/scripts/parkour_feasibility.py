"""Run repeatable feasibility experiments against Horizon, and replay their witnesses."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from itertools import pairwise
from pathlib import Path

from generate_training_routes import DEFAULT_RESOURCES, ROOT
from horizon_parkour import ACTION_VERSION, Resources, _native
from parkour_native_search import Frame, WORLD_SEED, aligned_wrap_arc, ordered_jumps, replay, roof_hit, search_stage
from parkour_probe_cases import (
    AXES, STONE, Action, Cell, Obstacle, Specimen, course_json, hard_followup, point, publication_followup, rhythm_followup,
    specimens, xyz,
)


PIN = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
TABLE = ROOT / "research/data/parkour_feasibility_v1.json"
HARD_TABLE = ROOT / "research/data/parkour_feasibility_v2.json"
CLASSIFICATIONS = ("proven_easy", "proven_tight", "unproven")
_resources = None


def line_hits(a: Cell, b: Cell, cells: tuple[Cell, ...]) -> bool:
    """Test the straight, standing-height centerline with a 0.3-block lateral margin."""
    start = (a[0] + 0.5, a[1] + 1.0, a[2] + 0.5)
    delta = tuple(q - p for p, q in zip(a, b, strict=True))
    for x, y, z in cells:
        low, high = 0.0, 1.0
        for p, d, lower, upper in zip(start, delta, (x - 0.3, y - 1.8, z - 0.3),
                                      (x + 1.3, y + 1, z + 1.3), strict=True):
            if d:
                t0, t1 = sorted(((lower - p) / d, (upper - p) / d))
                low, high = max(low, t0), min(high, t1)
            elif not lower < p < upper:
                break
        else:
            if low < high:
                return True
    return False


def obstacle_event(obstacle: Obstacle, takeoff: Cell, landing: Cell, frames: list[Frame],
                   *, removed: list[Frame] | None = None) -> int | None:
    """Identify a native contact or a geometrically constrained traversal."""
    cells = obstacle.cells
    if obstacle.kind.startswith(("2bc", "3bc")):
        return next((i for i, frame in enumerate(frames) if roof_hit(frame, cells)), None)
    if obstacle.kind.startswith("neo-") or obstacle.kind == "blind-landing":
        if not line_hits(takeoff, landing, cells):
            return None
        # Exact overlap along the obstacle depth, vertical overlap at the wall, and sideways clearance.
        # Fixtures point mainly along z. The gameplay oracle handles arbitrary orientations separately.
        dx, dz = landing[0] - takeoff[0], landing[2] - takeoff[2]
        longitudinal, lateral = (2, 0) if abs(dz) >= abs(dx) else (0, 2)
        far = max(p[longitudinal] for p in cells) if (dz if longitudinal == 2 else dx) > 0 else min(
            p[longitudinal] for p in cells)
        relevant = [p for p in cells if p[longitudinal] == far]
        for i, frame in enumerate(frames):
            p = frame.position
            if any(far < p[longitudinal] < far + 1 and p[1] < c[1] + 1 and p[1] + 1.8 > c[1]
                   and (p[lateral] <= c[lateral] - 0.3 + 1e-6 or p[lateral] >= c[lateral] + 1.3 - 1e-6)
                   for c in relevant):
                return i
        return None
    if obstacle.kind == "corridor":
        return next((i for i, f in enumerate(frames) if any(
            (x + 2, y, z) in cells and x + 1.29 <= f.position[0] <= x + 1.71
            and z < f.position[2] < z + 1 and y < f.position[1] + 1.8 < y + 2 for x, y, z in cells
        )), None)
    if obstacle.kind.startswith("doorway"):
        return next((i for i, f in enumerate(frames) if any(
            x <= f.position[0] - 0.3 and f.position[0] + 0.3 <= x + 1 and z < f.position[2] < z + 1
            and y + 1 - 1e-6 <= f.position[1] <= y + 1.2 + 1e-6
            and (x - 1, y + 1, z) in cells and (x + 1, y + 1, z) in cells and (x, y + 3, z) in cells
            for x, y, z in cells
        )), None)
    if removed is not None:
        return next((i for i, (present, absent) in enumerate(zip(frames, removed))
                     if any(abs(a - b) > 1e-6 for a, b in zip(present.position, absent.position, strict=True))), None)
    return None


def demonstrate(case: Specimen, course: dict, actions: list[Action], resources) -> dict | None:
    frames = replay(course, actions, resources)
    jumps = ordered_jumps(frames, case.pads, walkoff=case.walkoff)
    if jumps is None or len(frames) != len(actions) + 1:
        return None
    events = []
    aligned_arcs = []
    start = 0
    for (launch, end), source, target, obstacles in zip(jumps, case.pads, case.pads[1:], case.obstacles):
        for obstacle in obstacles:
            removed = None
            if obstacle.kind in ("backstop-wall", "back-walled-pad", "flanking-wall", "tucked-ledge"):
                opened = {**course, "blocks": [b for b in course["blocks"] if xyz(b["position"]) not in obstacle.cells]}
                removed = replay(opened, actions, resources)[start:end + 1]
            event = obstacle_event(obstacle, source[-1], target[0], frames[start:end + 1], removed=removed)
            if event is None and obstacle.kind == "backstop-wall":
                # The ordinary episode ends on landing. Probe the continued landing momentum with
                # a distant sentinel so the wall can stop an otherwise lost recovery.
                sentinel = point((target[0][0] + 12, target[0][1], target[0][2] + 12))
                goal = {"min": sentinel, "max": sentinel}
                continuation = actions[:end] + [[1, 0, 0, 1, 0, 3]] * 8
                present, absent = (replay({**variant, "goal": goal, "blocks": [*variant["blocks"],
                                            {"position": sentinel, "id": STONE}]}, continuation, resources)
                                   for variant in (course, opened))
                event = obstacle_event(obstacle, source[-1], target[0], present[start:], removed=absent[start:])
                if event is not None and not any(f.grounded for f in present[end + 1:]):
                    event = None
            if event is None and obstacle.kind == "flanking-wall":
                for key in (1, 2):
                    disturbance = actions[:start] + [[0, key, 0, 0, 0, 3]] * 8
                    present, absent = (replay(variant, disturbance, resources)[start:] for variant in (course, opened))
                    event = obstacle_event(obstacle, source[-1], target[0], present, removed=absent)
                    if event is not None:
                        break
            if event is None:
                return None
            events.append({"kind": obstacle.kind, "tick": event + start})
            if "-aligned-dy" in obstacle.kind:
                arc = aligned_wrap_arc(obstacle, source[-1], target[0], frames, actions, start, launch, end)
                if arc is None:
                    return None
                aligned_arcs.append(arc)
        start = end
    return {
        "actions": actions, "jumps": jumps, "obstacle_events": events,
        **({"aligned_arcs": aligned_arcs} if aligned_arcs else {}),
        "launch_speed": [round(sum(v * v for v in (frames[t].velocity[0], frames[t].velocity[2])) ** 0.5, 5)
                         for t, _ in jumps],
        "landing_speed": [round(sum(v * v for v in (frames[t].velocity[0], frames[t].velocity[2])) ** 0.5, 5)
                          for _, t in jumps],
    }


def probe(case: Specimen, resources, *, fast: bool) -> dict:
    course = course_json(case)
    prefixes: list[list[Action]] = [[]]
    reach = []
    for index, (source, target) in enumerate(pairwise(case.pads)):
        next_prefixes = []
        for prefix in prefixes[:4 if fast else 8]:
            solutions = search_stage(course, source, target[0], prefix, resources,
                                     fast=fast, obstacles=case.obstacles[index], walkoff=case.walkoff,
                                     hard=case.name.startswith("hard-"))
            next_prefixes.extend(prefix + actions for actions in solutions)
            if len(next_prefixes) >= 24:
                break
        prefixes = next_prefixes[:24]
        reach.append(len(prefixes))
        if not prefixes:
            break
    witnessed = []
    if prefixes and len(reach) == len(case.pads) - 1:
        checked = set()
        for actions in prefixes:
            key = tuple(tuple(action) for action in actions)
            if key in checked:
                continue
            checked.add(key)
            proof = demonstrate(case, course, actions, resources)
            if proof is not None:
                witnessed.append(proof)
                if len(witnessed) == 4:
                    break
    classification = CLASSIFICATIONS[0 if len(witnessed) >= 4 else 1 if witnessed else 2]
    return {"case": case.name, "axis": case.axis, "bucket": case.bucket, "classification": classification,
            "stage_candidates": reach, "distinct_witnesses_capped_at_4": len(witnessed),
            **({"witness": witnessed[0]} if witnessed else {})}


def init_worker(path: Path) -> None:
    global _resources
    _resources = Resources(str(path))


def probe_job(job: tuple[Specimen, bool]) -> dict:
    case, fast = job
    return probe(case, _resources, fast=fast)


def write_table(path: Path, data: dict) -> None:
    # One compact row per cell keeps diffs and terminal output small.
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({k: v for k, v in data.items() if k != "cells"}, indent=2)
    rows = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in data["cells"])
    path.write_text(header[:-2] + ',\n  "cells": [\n' + rows + "\n  ]\n}\n", encoding="utf-8")


def summarize(rows: list[dict]) -> None:
    print(f"{'axis':18} {'easy':>5} {'tight':>5} {'unproven':>8}")
    for axis in AXES:
        counts = Counter(r["classification"] for r in rows if r["axis"] == axis)
        print(f"{axis:18} {counts[CLASSIFICATIONS[0]]:5} {counts[CLASSIFICATIONS[1]]:5} {counts[CLASSIFICATIONS[2]]:8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", action="append", help="case name substring, repeatable")
    followups = parser.add_mutually_exclusive_group()
    followups.add_argument("--rhythm-followup", action="store_true", help="measure tiered rhythm replacements")
    followups.add_argument("--publication-followup", action="store_true", help="measure review-driven replacement layouts")
    followups.add_argument("--hard-followup", action="store_true", help="measure hard jumps and aligned Neos")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true", help="replay every recorded witness instead of searching")
    args = parser.parse_args()
    args.out = args.out or (HARD_TABLE if args.hard_followup else TABLE)
    if args.workers < 1:
        parser.error("workers must be positive")
    if ACTION_VERSION != 7:
        raise RuntimeError("feasibility table requires Action v7")
    followup = (hard_followup if args.hard_followup else rhythm_followup if args.rhythm_followup else
                publication_followup if args.publication_followup else specimens)
    pool = followup()
    cases = {c.name: c for c in pool if not args.case or any(s in c.name for s in args.case)}
    if not cases:
        parser.error("no matching specimens")
    if args.replay:
        rows = json.loads(args.out.read_text(encoding="utf-8"))["cells"]
        resources = Resources(str(args.resources))
        checked = 0
        for row in rows:
            case = cases.get(row["case"])
            if case is not None and "witness" in row:
                proof = demonstrate(case, course_json(case), row["witness"]["actions"], resources)
                if proof is None or json.loads(json.dumps(proof)) != row["witness"]:
                    raise ValueError(f"witness changed: {case.name}")
                checked += 1
        print(f"Replayed {checked} Horizon witnesses.")
        return
    jobs = [(case, args.fast) for case in cases.values()]
    if args.workers == 1:
        init_worker(args.resources)
        rows = [probe_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.resources,)) as pool:
            rows = list(pool.map(probe_job, jobs))
    if ((args.out.resolve() == TABLE.resolve() and followup is not specimens)
            or (args.out.resolve() in (TABLE.resolve(), HARD_TABLE.resolve()) and (args.fast or args.case))
            or (args.out.resolve() == HARD_TABLE.resolve() and followup is not hard_followup)):
        parser.error("set --out to an experiment path for a partial sweep")
    native_path = Path(_native.__file__)
    data = {"format_version": 1, "horizon_commit": PIN, "native_sha256": sha256(native_path.read_bytes()).hexdigest(),
            "resource_manifest_sha256": sha256((args.resources / "horizon-resources.json").read_bytes()).hexdigest(),
            "action_version": ACTION_VERSION, "yaw_degrees": [-15, -6, -2, 0, 2, 6, 15], "world_seed": WORLD_SEED,
            "search": "fast" if args.fast else "full", "cells": rows}
    write_table(args.out, data)
    summarize(rows)


if __name__ == "__main__":
    main()
