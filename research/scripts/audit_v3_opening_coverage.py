"""Measure opening wall and low-ceiling coverage from training witnesses."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import atan2, degrees, hypot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/v3-campaign"
BANKS = {
    "primary": OUT / "train/manifest.jsonl",
    "augmented": OUT / "augment/train/manifest.jsonl",
    "standalone": OUT / "standalone-obstacles/manifest.jsonl",
    "post_arrival_walls": OUT / "post-arrival-walls/manifest.jsonl",
    "long_runway_neo": OUT / "long-runway-neo/manifest.jsonl",
}
FEATURES = ("wall_wrap", "low_ceiling")
HALF_WIDTH = .30000001192092896
HEIGHT = 1.7999999523162842


def dot(x, z, axis):
    return x * axis[0] + z * axis[1]


def cell(position):
    return [position[axis] for axis in "xyz"]


def clearance(blocks, feet, side, forward):
    """Distances from the standing collision box to lateral faces and overhead undersides."""
    x, y, z = feet
    clear = [None, None, None]
    for bx, by, bz in blocks:
        dx, dz = bx + .5 - x, bz + .5 - z
        lateral, ahead = dot(dx, dz, side), dot(dx, dz, forward)
        if abs(ahead) >= .5 + HALF_WIDTH:
            continue
        if by < y + HEIGHT and by + 1 > y + 1e-8:
            index = 0 if lateral < 0 else 1
            distance = max(0., abs(lateral) - .5 - HALF_WIDTH)
        elif abs(lateral) < .5 + HALF_WIDTH and by >= y + HEIGHT:
            index = 2
            distance = by - y - HEIGHT
        else:
            continue
        if distance <= 1.5 and (clear[index] is None or distance < clear[index]):
            clear[index] = distance
    return clear


def measure(row, course, trace):
    challenge = row.get("challenge") or {}
    sequence = sorted(challenge.get("sequence", [challenge]), key=lambda item: item.get("jump", 0))
    opening = next((item for item in sequence if item.get("jump") == 1), None)
    if opening is None or opening["family"] not in FEATURES:
        return None
    side, forward = opening["side_axis"], opening["forward_axis"]
    frames = trace["frames"]
    jump = row["verified_jumps"][0]
    launch, landing = jump["takeoff_tick"], jump["landing_tick"]
    tx, _, tz = jump["takeoff"]
    lx, _, lz = jump["landing"]
    dx, dz = lx - tx, lz - tz
    vx, _, vz = frames[landing]["velocity"]
    launch_x, _, launch_z = frames[launch]["velocity"]
    raw = [cell(block["position"]) for block in course["blocks"]]
    second = next((item["family"] for item in sequence if item.get("jump") == 2), "ordinary")
    return {
        "id": row["id"], "source_template": row["source_template"], "family": opening["family"],
        "second_jump_family": second, "jump_count": row["jump_count"], "takeoff_tick": launch,
        "spawn_clearance": clearance(raw, frames[0]["position"], side, forward),
        "takeoff_clearance": clearance(raw, frames[launch - 1]["position"], side, forward),
        "first_landing_geometry_degrees": degrees(atan2(dot(dx, dz, side), dot(dx, dz, forward))),
        "first_landing_velocity_degrees": degrees(atan2(dot(vx, vz, side), dot(vx, vz, forward))),
        "first_landing_lateral_velocity": dot(vx, vz, side),
        "native_launch_forward_velocity": dot(launch_x, launch_z, forward),
        "native_launch_speed": hypot(launch_x, launch_z),
    }


def summarize(rows):
    def stats(key):
        values = sorted(row[key] for row in rows)
        return [round(values[round((len(values) - 1) * p)], 4) for p in (0, .1, .5, .9, 1)] if values else []

    def close(key, sides, threshold):
        return sum(sum(value is not None and value <= threshold for value in row[key][:2]) >= sides for row in rows)

    return {
        "courses": len(rows), "source_templates": len({row["source_template"] for row in rows}),
        "second_jump_families": dict(Counter(row["second_jump_family"] for row in rows)),
        "jump_counts": dict(sorted(Counter(row["jump_count"] for row in rows).items())),
        "spawn_one_side_within_.3": close("spawn_clearance", 1, .3),
        "spawn_both_sides_within_.3": close("spawn_clearance", 2, .3),
        "takeoff_one_side_within_.3": close("takeoff_clearance", 1, .3),
        "takeoff_both_sides_within_.3": close("takeoff_clearance", 2, .3),
        "spawn_overhead_within_.25": sum(row["spawn_clearance"][2] is not None and row["spawn_clearance"][2] <= .25
                                          for row in rows),
        "takeoff_overhead_within_.25": sum(row["takeoff_clearance"][2] is not None and row["takeoff_clearance"][2] <= .25
                                            for row in rows),
        "quantiles": {key: stats(key) for key in ("takeoff_tick", "first_landing_geometry_degrees",
                                                 "first_landing_velocity_degrees", "first_landing_lateral_velocity",
                                                 "native_launch_forward_velocity", "native_launch_speed")},
    }


def audit(banks):
    data, digests = {}, {}
    for name, manifest in banks.items():
        groups = defaultdict(list)
        with manifest.open("rb") as stream:
            digests[name] = file_digest(stream, "sha256").hexdigest()
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] != "train":
                    raise ValueError(f"opening coverage requires training records: {manifest}")
                feature = row.get("challenge") or {}
                if not any(item.get("jump") == 1 and item.get("family") in FEATURES
                           for item in feature.get("sequence", [feature])):
                    continue
                course = json.loads((ROOT / row["course_file"]).read_bytes())
                trace = json.loads((ROOT / row["replay_file"]).read_bytes())
                record = measure(row, course, trace)
                groups[record["family"]].append(record)
        data[name] = {family: summarize(groups[family]) for family in FEATURES}
    return {"quantile_levels": [0, .1, .5, .9, 1], "manifest_sha256": digests, "banks": data}


def main():
    output = OUT / "course-logs/opening-coverage.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = audit(BANKS)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for bank, families in summary["banks"].items():
        for family, row in families.items():
            print(bank, family, json.dumps(row))


if __name__ == "__main__":
    main()
