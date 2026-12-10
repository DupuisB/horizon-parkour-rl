"""Select documented episode pairs, reproduce them, and export Studio ghosts."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sys
from types import SimpleNamespace

from horizon_parkour.ppo import configure_runtime
from horizon_parkour.research.joint_policy import JointPolicy

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
ARTIFACTS = ROOT / "artifacts"
sys.path[:0] = [str(ROOT / name) for name in ("research/scripts", "scripts")]

from campaign_training import resources_for  # noqa: E402
from diverse_ppo import benchmark_identities, checked_freeze, DEFAULT_FREEZE, full_route_batch  # noqa: E402
from evaluate_campaign import derived_seed, verify_ghost  # noqa: E402
from export_campaign_ghosts import replay_bounds  # noqa: E402
from staged_training import evaluate, publish_ghost  # noqa: E402

SOURCE_HEAD = "89b4bddc256cbe0c85ed57d136b182c077c98035"
DATASET = ARTIFACTS / "diverse-plr/dataset"
SEALED = ARTIFACTS / "v3-campaign/sealed/suite.json"
VOXEL = "diverse-voxel-10k/"


@dataclass(frozen=True)
class Actor:
    name: str
    layout: str
    checkpoint: str
    evaluation: str


ACTORS = {
    "clearance": Actor("Clearance", "clearance", "night/frozen/policy.pt", "report-pack/receipts/matched/clearance"),
    "v2": Actor("V2 Route", "clearance_3d_route", "v2-campaign/frozen/candidate.pt",
                "report-pack/receipts/matched/v2"),
    "v3": Actor("V3 Runway", "clearance_3d_runway", "v3-campaign/frozen/candidate.pt",
                "report-pack/receipts/matched/v3-runway"),
    "old": Actor("Old Voxel", "voxel", "v4-voxel/frozen/voxel.pt", VOXEL + "baseline-voxel-eval"),
    "runway": Actor("5M Runway", "clearance_3d_runway", "diverse-plr-scale/stage-b/final/actor.pt",
                    "diverse-plr-scale/stage-b-evaluation"),
    "best": Actor("27M Voxel · best-dev", "voxel", VOXEL + "overnight/best-dev/actor.pt",
                  VOXEL + "overnight-best-dev-eval"),
    "final": Actor("27M Voxel · final", "voxel", VOXEL + "overnight/final/actor.pt",
                   VOXEL + "overnight-final-eval"),
}


@dataclass(frozen=True)
class Case:
    slug: str
    title: str
    split: str
    bucket: str
    stages: int
    takeaway: str
    actors: tuple[str, str] = ("old", "final")
    outcome: str = "right"


CASES = (
    Case("ordinary", "An ordinary eight-jump route", "v3", "ordinary", 8,
         "Both actors finish. Compare the direction changes and time spent on each landing.", outcome="both"),
    Case("early-ordinary", "Clearance and V2 on ordinary jumps", "v3", "ordinary", 11,
         "A retrospective comparison of the two early frozen actors on the same eleven-stage route.",
         actors=("clearance", "v2")),
    Case("v2-to-v3", "V2 and V3 on a connected course", "v3", "connected_strange", 8,
         "The two earlier generations move through multiple annotated obstacles on the same serialized course.",
         actors=("v2", "v3")),
    Case("runway-regression", "Runway to Runway on Sealed V3", "v3", "low_ceiling", 10,
         "A selected case where the earlier Runway actor finishes and the continued actor does not.",
         actors=("v3", "runway"), outcome="left"),
    Case("v3-to-v4", "V3 Runway and V4 Voxel around a wall", "v3", "wall_wrap", 9,
         "The original Voxel actor and the preceding Runway actor approach the same wall course.",
         actors=("v3", "old")),
    Case("4-plus-0", "A four-block level gap", "held-out", "4+0", 1,
         "A level sprint jump leaves little margin at takeoff."),
    Case("3-plus-1", "A three-block gap with a one-block rise", "held-out", "3+1", 1,
         "The landing is one block higher, so a shorter gap can still be demanding."),
    Case("4-by-1", "A four-by-one diagonal gap", "held-out", "4x1", 1,
         "The sideways offset makes the top-down approach and landing alignment visible."),
    Case("2bc", "A three-block gap under a two-block ceiling", "held-out", "2bc-gap3", 1,
         "Watch the low headroom during the approach and the first few airborne ticks."),
    Case("3bc", "A three-block gap under a three-block ceiling", "held-out", "3bc-gap3", 1,
         "An extra block of headroom changes when the policy can start the jump."),
    Case("flat-single-neo", "A flat single Neo", "held-out", "neo-1-aligned-dyp0", 1,
         "The trace shows the lateral detour around the wall and the return to the landing line.",
         actors=("runway", "final")),
    Case("flat-double-neo", "A flat double Neo", "held-out", "neo-2-aligned-dyp0", 1,
         "The longer wall makes the return path and sideways momentum easier to see.",
         actors=("runway", "final")),
    Case("v3-wall-wrap", "Sealed V3 wall wrap", "v3", "wall_wrap", 8,
         "A wall approach can determine the next landing long before the jump begins.",
         actors=("runway", "final")),
    Case("v3-beam-takeoff", "Sealed V3 beam takeoff", "v3", "beam_takeoff", 12,
         "On this selected run the newer actor fails, giving a counterexample to uniform improvement.",
         actors=("runway", "final"), outcome="left"),
    Case("v3-beam-rhythm", "Two finishes on a Sealed V3 beam route", "v3", "beam_takeoff", 10,
         "Both policies clear the narrow takeoff. The speed and heading traces show how they get there.",
         actors=("runway", "final"), outcome="both"),
    Case("v3-connected-strange", "Sealed V3 connected strange route", "v3", "connected_strange", 12,
         "A contrasting outcome on one compound course illustrates how local errors accumulate.",
         actors=("runway", "final")),
    Case("dense-8", "Dense course with eight required landings", "held-out", "dense_multi_obstacle", 8,
         "The route chains different obstacles, so a finish requires repeatable entries and landings."),
    Case("dense-9", "Dense course with nine required landings", "held-out", "dense_multi_obstacle", 9,
         "Each successful landing sets up the approach to the next mechanic."),
    Case("dense-11", "Dense course with eleven required landings", "held-out", "dense_multi_obstacle", 11,
         "A near-end comparison makes accumulated differences in heading and pace visible."),
    Case("dense-12", "Dense course with twelve required landings", "held-out", "dense_multi_obstacle", 12,
         "A longer chain exposes whether a policy can reuse a jump after a different preceding landing."),
    Case("sparse-route", "Sparse route with eight required landings", "held-out", "sparse_route", 8,
         "The gray walkable geometry includes pads omitted from the ordered target list.",
         actors=("runway", "final"), outcome="left"),
    Case("sparse-route-2", "Sparse route with nine required landings", "held-out", "sparse_route", 9,
         "A second matched course illustrates the sparse-route tradeoff.",
         actors=("runway", "final"), outcome="left"),
    Case("checkpoint-recovery", "A dev-selected checkpoint and a later recovery", "v3", "neo_right", 9,
         "A later checkpoint completes this particular approach after the selected checkpoint falls.",
         actors=("best", "final")),
    Case("remaining-failure", "A remaining failure on a sparse route", "held-out", "sparse_route", 7,
         "Both Voxel checkpoints fail this example. Their stop points help locate the next problem.",
         actors=("best", "final"), outcome="neither"),
)


def read(path):
    return json.loads(path.read_bytes())


def checksum(source):
    return sha256(source).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_receipts(actor):
    folder = ARTIFACTS / actor.evaluation
    summary = read(folder / "summary.json")
    audit = read(folder / "audit.json")
    raw = (folder / "episodes.jsonl").read_bytes()
    if checksum(raw) != summary["episodes_sha256"]:
        raise ValueError(f"Episode log changed: {folder}")
    checkpoint = ARTIFACTS / actor.checkpoint
    actual = checksum(checkpoint.read_bytes())
    if "checkpoint" in audit:
        expected = audit["checkpoint"]["actor_sha256"]
    elif audit["plr"].get("evaluated_checkpoint") == "best-dev":
        expected = audit["plr"]["best_dev"]["actor_sha256"]
    else:
        expected = audit["plr"]["final_actor_sha256"]
    if actual != expected:
        raise ValueError(f"Checkpoint changed: {checkpoint}")
    rows = [json.loads(line) for line in raw.splitlines()]
    return summary, {(row["split"], row["id"]): row for row in rows}, actual


def attempt_map(row):
    return {(attempt["mode"], attempt["index"]): attempt for attempt in row["attempts"]}


def choose(case, legacy, later):
    candidates = []
    for key, right in sorted(later.items()):
        if key[0] != case.split or case.bucket not in right["buckets"]:
            continue
        if right["attempts"][0]["stages"] != case.stages:
            continue
        left = legacy[key]
        if any(left[k] != right[k] for k in ("fingerprint", "occupancy_sha256", "buckets")):
            raise ValueError(f"Unmatched episode or geometry: {key}")
        for kind, attempt in sorted(attempt_map(left).items()):
            other = attempt_map(right)[kind]
            result = (attempt["status"] == "success", other["status"] == "success")
            target = {"both": (True, True), "right": (False, True), "left": (True, False),
                      "neither": (False, False)}[case.outcome]
            if result == target:
                # Prefer greedy, then a deeper failure, then a smaller sampled index.
                order = (kind[0] != "greedy", -min(attempt["landings"], other["landings"]),
                         kind[1], key[1])
                candidates.append((order, key, kind, attempt, other))
    if not candidates:
        raise ValueError(f"{case.slug}: target outcome {case.outcome} is absent from the receipts")
    return min(candidates)[1:]


def reproduce(model, actor, raw, summary, row, kind, expected, resources):
    seed = derived_seed(summary["seed"], row["fingerprint"], 0)
    selected = {}

    def capture(attempt, frames):
        if (attempt["mode"], attempt["index"]) == kind:
            selected.update(attempt=attempt, frames=frames)

    with closing(full_route_batch(raw, summary["slots"], resources, actor.layout, record=True)) as batch:
        evaluate(model, batch, summary["samples"], seed, on_episode=capture)
        if batch.practice_starts or batch.prefix_ticks or batch.archive is not None:
            raise ValueError("Expected an evaluation from the serialized spawn")
        attempt = selected["attempt"]
        for field in ("mode", "index", "world_seed", "status", "ticks", "landings"):
            if attempt[field] != expected[field]:
                raise ValueError(f"{actor.name}/{row['id']}/{kind} changed its {field}: "
                                 f"{attempt[field]} vs {expected[field]}")
        distance = expected["closest_to_next"]
        actual_distance = attempt["closest_to_next"]
        if ((distance is None) != (actual_distance is None)
                or (distance is not None and abs(distance - actual_distance) > 1e-10)):
            raise ValueError(f"Closest approach changed: {actor.name}/{row['id']}/{kind}")
        selected["native_ticks"] = batch.native_ticks
    return selected


def build(output, chosen):
    configure_runtime()
    frozen, freeze_sha = checked_freeze(DATASET, DEFAULT_FREEZE)
    suites = benchmark_identities(DATASET, frozen, SEALED)
    courses = {(split, row["id"]): (row, raw) for split, rows in suites.items() for row, raw in rows}
    needed = {actor for case in chosen for actor in case.actors}
    receipts = {key: load_receipts(ACTORS[key]) for key in sorted(needed)}
    protocol_fields = ("seed", "samples", "slots", "freeze_sha256", "v3_suite_sha256", "pose")
    protocol = {key: next(iter(receipts.values()))[0][key] for key in protocol_fields}
    if any({k: summary[k] for k in protocol_fields} != protocol for summary, _, _ in receipts.values()):
        raise ValueError("Actor evaluations use different protocols")
    if (freeze_sha != protocol["freeze_sha256"]
            or checksum(SEALED.read_bytes()) != protocol["v3_suite_sha256"]):
        raise ValueError("Course bytes are not the ones referenced by the episode logs")
    models = {key: JointPolicy.load(ARTIFACTS / ACTORS[key].checkpoint) for key in sorted(needed)}
    replays = output / "studio-replays"
    replays.mkdir(parents=True, exist_ok=True)
    pairs = []
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        for case in chosen:
            old, new = case.actors
            key, kind, *expected = choose(case, receipts[old][1], receipts[new][1])
            row, raw = courses[key]
            course = json.loads(raw)
            file = (DATASET / key[0] / row["course"] if key[0] != "v3"
                    else SEALED.with_name(f"{row['id']}.course.json"))
            entry = {"id": case.slug, "title": case.title, "takeaway": case.takeaway,
                     "course": row["id"], "split": key[0], "bucket": case.bucket, "stages": case.stages,
                     "course_source": relative(file), "course_sha256": checksum(raw),
                     "attempt_mode": kind[0], "attempt_index_zero_based": kind[1], "actors": []}
            for side, key_actor, target in zip(("left", "right"), case.actors, expected, strict=True):
                actor = ACTORS[key_actor]
                summary, _, actor_sha = receipts[key_actor]
                selected = reproduce(models[key_actor], actor, raw, summary, row, kind, target, resources)
                name = f"{case.slug}-{side}"
                accounting = SimpleNamespace(native_ticks=selected["native_ticks"], stage_count=case.stages)
                checkpoint = relative(ARTIFACTS / actor.checkpoint)
                publish_ghost(replays, name, raw, course, selected["attempt"], selected["frames"],
                              checkpoint, accounting, trained_ticks=0)
                trace_file = replays / f"{name}.json"
                trace = read(trace_file)
                low, high = replay_bounds(course, trace["frames"])
                size = [b - a + 1 for a, b in zip(low, high, strict=True)]
                if max(size) > 64 or prod(size) > 16_384:
                    raise ValueError(f"Replay exceeds the Studio volume: {name} ({size})")
                with closing(full_route_batch(raw, 1, resources, actor.layout, record=True)) as batch:
                    verified = verify_ghost(batch, trace)
                entry["actors"].append({
                    "name": actor.name, "layout": actor.layout, "checkpoint": checkpoint,
                    "checkpoint_sha256": actor_sha, "episode_log": relative(ARTIFACTS / actor.evaluation / "episodes.jsonl"),
                    "episode_log_sha256": summary["episodes_sha256"], "status": target["status"],
                    "world_seed": target["world_seed"], "ticks": verified, "landings": target["landings"],
                    "trace": f"studio-replays/{name}.json", "trace_sha256": checksum(trace_file.read_bytes()),
                    "course_file": f"studio-replays/{name}.course.json",
                    "studio_bounds": [low, high],
                    "studio_volume_blocks": size,
                })
            pairs.append(entry)
            print(case.slug, row["id"], *[f"{actor['status']} {actor['landings']}/{case.stages}" for actor in entry["actors"]],
                  kind, flush=True)
    write(replays / "manifest.json", {"source_head": SOURCE_HEAD, "physics": physics, "protocol": protocol,
                                    "selection": "Curated by outcome for illustration, with matched serialized spawns and attempt indices.",
                                    "pairs": pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PACK)
    parser.add_argument("--plan", action="store_true", help="list illustrative pair choices without running Horizon")
    parser.add_argument("--only", nargs="+", choices=[case.slug for case in CASES])
    args = parser.parse_args()
    chosen = [case for case in CASES if args.only is None or case.slug in args.only]
    if args.plan:
        all_rows = {key: load_receipts(actor)[1] for key, actor in ACTORS.items()}
        for case in chosen:
            key, kind, left, right = choose(case, *(all_rows[key] for key in case.actors))
            print(case.slug, key[1], kind, left["status"], left["landings"], right["status"], right["landings"])
    else:
        build(args.output.resolve(), chosen)


if __name__ == "__main__":
    main()
