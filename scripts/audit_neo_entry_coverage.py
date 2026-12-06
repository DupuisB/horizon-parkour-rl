"""Reproduce the training-only audit that motivated the long-runway Neo pilot."""

from collections import Counter
from hashlib import file_digest
import json
from math import atan2, degrees, hypot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "artifacts/v2-campaign"
V3 = ROOT / "artifacts/v3-campaign"
BANKS = {
    "v2_primary": V2 / "train/manifest.jsonl",
    "v2_alternatives": V2 / "train-alternatives/manifest.jsonl",
    "v3_primary": V3 / "train/manifest.jsonl",
    "v3_augment": V3 / "augment/train/manifest.jsonl",
    "standalone_drills": V3 / "standalone-obstacles/manifest.jsonl",
    "corrective_pilot": V3 / "diagnostics/v3-pilot-approaches/manifest.jsonl",
    "corrective_expansion": V3 / "diagnostics/v3-expansion-01/manifest.jsonl",
    "self_imitation": V3 / "diagnostics/self-imitation-ppo256/manifest.jsonl",
    "arrival_recovery": V3 / "diagnostics/arrival-recovery-ppo192/manifest.jsonl",
}
QUANTILES = (0, .1, .5, .9, 1)


def project(vector, axis):
    return vector[0] * axis[0] + vector[2] * axis[1]


def collect(path):
    if not path.is_file():
        return []
    samples, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") not in ("train", "training"):
                raise ValueError(f"expected a training witness: {path}")
            primary = row.get("challenge") or {}
            neos = [c for c in primary.get("sequence", [primary]) if c.get("family", "").startswith("neo_")]
            identity = row.get("replay_sha256")
            if not neos or identity in seen or not row.get("verified_jumps"):
                continue
            seen.add(identity)
            frames = json.loads((ROOT / row["replay_file"]).read_bytes())["frames"]
            for c in neos:
                jump = c["jump"]
                takeoff = row["verified_jumps"][jump - 1]["takeoff_tick"]
                start = row["verified_jumps"][jump - 2]["landing_tick"] if jump > 1 else 0
                arrival, launch = frames[start], frames[takeoff]
                axis, side = c["forward_axis"], c["side_axis"]
                yaw = degrees(atan2(-axis[0], axis[1]))
                member_yaw = ((arrival["yaw"] - yaw + 180) % 360 - 180) * -c["side"]
                pad = c["takeoff_pad"]
                runway = project([end - begin for begin, end in zip(pad[0], pad[-1], strict=True)], axis)
                vx, _, vz = launch["velocity"]
                samples.append({
                    "family": c["family"], "source": row["source_template"], "jump": jump,
                    "runway_blocks": runway, "arrival_yaw": member_yaw,
                    "arrival_lateral": project(arrival["velocity"], side),
                    "arrival_forward": project(arrival["velocity"], axis),
                    "launch_forward": project(launch["velocity"], axis), "launch_speed": hypot(vx, vz),
                    "approach_ticks": takeoff - start,
                })
    return samples


def describe(rows):
    def span(key):
        values = sorted(row[key] for row in rows)
        return [round(values[round((len(values) - 1) * p)], 3) for p in QUANTILES] if values else []

    def band(value, threshold, negative, positive, center):
        return negative if value <= -threshold else positive if value >= threshold else center

    joint = Counter()
    for row in rows:
        yaw = band(row["arrival_yaw"], 45, "opposed", "facing_flank", "aligned")
        lateral = band(row["arrival_lateral"], .14, "opposed_fast", "flank_fast", "low_lateral")
        joint[f"{yaw} / {lateral}"] += 1
    return {
        "annotated_arrivals": len(rows), "source_groups": len({row["source"] for row in rows}),
        "sides": dict(Counter(row["family"] for row in rows)),
        "runway_blocks": dict(Counter(row["runway_blocks"] for row in rows)), "joint_bins": dict(joint),
        "runway_2plus_and_lateral_014plus": sum(row["runway_blocks"] >= 2 and abs(row["arrival_lateral"]) >= .14
                                              for row in rows),
        **{key: span(key) for key in ("arrival_yaw", "arrival_lateral", "arrival_forward", "approach_ticks",
                                      "launch_forward", "launch_speed")},
    }


def main():
    coverage, digests = {}, {}
    for name, path in BANKS.items():
        digests[name] = None
        if path.is_file():
            with path.open("rb") as stream:
                digests[name] = file_digest(stream, "sha256").hexdigest()
        rows = collect(path)
        coverage[name] = {"spawn": describe([row for row in rows if row["jump"] == 1]),
                          "post_landing": describe([row for row in rows if row["jump"] > 1])}
    output = V3 / "course-logs/neo-entry-coverage.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"quantiles": QUANTILES, "manifests": {k: str(v.relative_to(ROOT)) for k, v in BANKS.items()},
               "manifest_sha256": digests, "coverage": coverage}
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
