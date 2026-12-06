"""Audit obstacle order and native entries in verified connected training courses."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import atan2, degrees
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v3-campaign"
BANKS = {"primary": OUT / "train/manifest.jsonl", "augmented": OUT / "augment/train/manifest.jsonl"}
FAMILY = "connected_strange"


def family_of(feature):
    family = feature["family"]
    return "neo" if family.startswith("neo_") else family


def features_for(row):
    challenge = row.get("challenge") or {}
    return sorted(challenge.get("sequence", [challenge]), key=lambda entry: entry["jump"])


def projection(x, z, axis):
    return x * axis[0] + z * axis[1]


def entry_measurement(row, feature, frames):
    previous = row["verified_jumps"][feature["jump"] - 2]
    departure, landing = previous["takeoff"], previous["landing"]
    dx, dy, dz = (end - start for start, end in zip(departure, landing, strict=True))
    vx, _, vz = frames[previous["landing_tick"]]["velocity"]
    side, forward = feature["side_axis"], feature["forward_axis"]
    lateral, longitudinal = projection(dx, dz, side), projection(dx, dz, forward)
    vl, vf = projection(vx, vz, side), projection(vx, vz, forward)
    return {"angle": degrees(atan2(abs(lateral), longitudinal)), "height": dy,
            "velocity_angle": degrees(atan2(abs(vl), vf)), "lateral_velocity": vl}


def summary(rows):
    orders, pairs, spacing, feature_counts, lengths = (Counter() for _ in range(5))
    by_feature = defaultdict(list)
    full_mixes = 0
    sources = set()
    for row in rows:
        sources.add(row["source_template"])
        lengths[row["jump_count"]] += 1
        sequence = features_for(row)
        kinds = tuple(map(family_of, sequence))
        orders[" → ".join(kinds)] += 1
        full_mixes += {"wall_wrap", "neo", "low_ceiling"}.issubset(kinds)
        frames = json.loads((ROOT / row["replay_file"]).read_bytes())["frames"]
        previous = None
        for entry in sequence:
            kind = family_of(entry)
            feature_counts[kind] += 1
            if entry["jump"] > 1:
                by_feature[kind].append(entry_measurement(row, entry, frames))
            if previous is not None:
                gap = entry["jump"] - previous["jump"]
                pairs[f"{family_of(previous)} → {kind}"] += 1
                spacing[gap] += 1
            previous = entry

    def entry_stats(values):
        return {
            "post_landing_entries": len(values), "elevation_counts": dict(Counter(row["height"] for row in values)),
            "geometric_angle_at_least_40": sum(row["angle"] >= 40 for row in values),
            "geometric_angle_at_least_80": sum(row["angle"] >= 80 for row in values),
            "native_velocity_angle_at_least_40": sum(row["velocity_angle"] >= 40 for row in values),
            "lateral_velocity_range": [min(row["lateral_velocity"] for row in values),
                                       max(row["lateral_velocity"] for row in values)],
        }

    return {"courses": len(rows), "source_templates": len(sources), "wall_neo_roof_mixes": full_mixes,
            "sequence_classes": dict(orders), "consecutive_pairs": dict(pairs), "challenge_jump_spacing": dict(spacing),
            "feature_counts": dict(feature_counts), "route_lengths": dict(sorted(lengths.items())),
            "post_landing_entries": {key: entry_stats(items) for key, items in by_feature.items()}}


def main():
    digests, stats = {}, {}
    for label, manifest in BANKS.items():
        with manifest.open("rb") as handle:
            digests[label] = file_digest(handle, "sha256").hexdigest()
        with manifest.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if any(row["split"] != "train" for row in rows):
            raise ValueError(f"expected a training-only catalog: {manifest}")
        stats[label] = summary([row for row in rows if row["family"] == FAMILY])
        print(label, json.dumps(stats[label], ensure_ascii=True), flush=True)
    output = OUT / "course-logs/connected-coverage.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"manifest_sha256": digests, "banks": stats}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
