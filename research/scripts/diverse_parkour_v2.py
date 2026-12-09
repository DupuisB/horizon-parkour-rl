"""Generate, independently replay and export the hard-parkour Course v1 batch."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from diverse_parkour import course_bytes, load_manifest, receipt_data, write_json
from diverse_parkour_generator import Bank, Recipe, delta, fits, palettes, restore_plan, rotate_actions, transform
from diverse_v2_oracle import V2Receipt, certify, publication_shortcuts, quota_counts, require_quotas, studio_bounds
from generate_training_routes import DEFAULT_RESOURCES, ROOT
from horizon_parkour import ACTION_VERSION, Resources
from parkour_course_oracle import Rejected, native_jumps
from parkour_feasibility import HARD_TABLE, PIN
from parkour_native_search import replay, search_stage
from parkour_probe_cases import Action, Obstacle, Specimen, course_json, hard_followup


DEFAULT_ROOT = ROOT / "artifacts/diverse-generator/batch-v2"
OPEN_FOUR = "hard-4x0-dyp0-r4"
RISE_THREE = "hard-3x0-dyp1-r2"
TUNNEL_TWO = "hard-2bc-tunnel-z4-dy-2"
TUNNEL_THREE = "hard-3bc-tunnel-z4-dyp0"
DOUBLE_NEO = "neo-2-aligned-dyp0-r2"


@dataclass(frozen=True)
class Slot:
    label: str
    opening: str
    jumps: int = 1
    sparse: int = 0
    interior_neo: bool = False
    exit_runway: int = 0


SHOWCASE = (
    Slot("4-plus-0", OPEN_FOUR),
    Slot("3-plus-1", RISE_THREE),
    Slot("4-by-1", "hard-4x1-dyp0-corner1"),
    Slot("2bc-gap-three", TUNNEL_TWO),
    Slot("3bc-gap-three", TUNNEL_THREE),
    Slot("flat-single-neo", "neo-1-aligned-dyp0-r2"),
    Slot("flat-double-neo", DOUBLE_NEO),
    Slot("aligned-triple-neo-drop-2", "neo-3-aligned-dy-2-r3-corner1"),
    Slot("dense-8", OPEN_FOUR, 8),
    Slot("dense-12-neo", OPEN_FOUR, 12, interior_neo=True),
    Slot("sparse-one-8", OPEN_FOUR, 8, sparse=1),
    Slot("sparse-two-10", OPEN_FOUR, 10, sparse=2),
)

DRILL_VARIANTS = {
    0: ("hard-4x0-dyp0-r3", "hard-3x2-dyp0-r2", "hard-4x2-dy-1-r4"),
    1: ("hard-3x0-dyp1-r3", "hard-3x0-dyp1-r4", RISE_THREE),
    2: ("hard-4x1-dyp0-corner2", "hard-4x1-dyp0-corner1"),
    5: ("neo-1-aligned-dyp0-r3", "neo-1-aligned-dyp0-r3-edge", "neo-1-aligned-dyp0-r4"),
}


def batch_slots(count: int) -> list[Slot]:
    slots = []
    for i in range(count):
        slot = SHOWCASE[i % len(SHOWCASE)]
        if i >= len(SHOWCASE) and slot.jumps > 1:
            jumps = 6 + (i // len(SHOWCASE) * 4 + i % len(SHOWCASE)) % 7
            slot = replace(slot, jumps=max(jumps, 8) if slot.sparse or slot.interior_neo else jumps)
        elif i >= len(SHOWCASE) and (variants := DRILL_VARIANTS.get(i % len(SHOWCASE))):
            name = variants[(i // len(SHOWCASE) - 1) % len(variants)]
            slot = replace(slot, label=name, opening=name)
        slots.append(slot)
    return slots


def recipes() -> dict[str, Recipe]:
    bank = Bank().recipes
    plans = {plan.name: plan for plan in hard_followup()}
    table = json.loads(HARD_TABLE.read_text(encoding="utf-8"))
    if table["action_version"] != ACTION_VERSION or table["horizon_commit"] != PIN or table["search"] != "full":
        raise ValueError("the hard-jump table must use the full Action v7 search on pinned Horizon")
    bank.update({row["case"]: Recipe(plans[row["case"]], row["witness"]["actions"])
                 for row in table["cells"] if "witness" in row})
    recipe = bank[TUNNEL_TWO]
    roof = Obstacle("2bc-tunnel", tuple((x, 66, z) for z in range(-2, 5) for x in (-1, 0, 1)))
    bank[TUNNEL_TWO] = replace(recipe, plan=replace(recipe.plan, obstacles=((roof,),)))
    return bank


def segment_options(slot: Slot, stage: int) -> tuple[str, ...]:
    if slot.sparse and 1 <= stage <= slot.sparse + 1:
        return ("rise",) if stage <= slot.sparse else (RISE_THREE,)
    middle = slot.jumps // 2
    if slot.interior_neo and stage == middle:
        return (DOUBLE_NEO,)
    if stage == middle + int(slot.interior_neo):
        if not slot.sparse and not slot.interior_neo:
            return (TUNNEL_TWO, TUNNEL_THREE, "corridor")
        return (TUNNEL_THREE, "corridor")
    if stage == slot.jumps - 1:
        return (RISE_THREE, OPEN_FOUR)
    if not slot.sparse and stage == slot.jumps - 2:
        return ("corridor", "open")
    return ("open",)


def extend_layout(plan: Specimen, name: str, bank: dict[str, Recipe], rng: Random, trial: int,
                  *, exit_runway: int = 0) -> Specimen | None:
    origin = plan.pads[-1][0]
    if name in ("rise", "open"):
        if name == "rise":
            dx, dz = rng.choice(((1, 2), (-1, 2), (1, 3), (-1, 3), (0, 3)))
        else:
            dx, dz = rng.choice(((0, 3), (1, 3), (-1, 3), (1, 4), (-1, 4), (2, 3), (-2, 3)))
        # The dropping tunnel can deliver a fast, deep landing. Give that exit room to recover.
        tunnel_exit = name == "open" and any(o.kind == "2bc-tunnel" for o in plan.obstacles[-1])
        runway = max(int(tunnel_exit), exit_runway)
        pad = tuple((origin[0], origin[1], origin[2] + length) for length in range(runway + 1))
        target = (pad[-1][0] + dx, pad[-1][1] + int(name == "rise"), pad[-1][2] + dz)
        obstacles = ()
    else:
        template = bank[name].plan
        # Keep each runway facing the course, with reflected detail and alternate measured lengths.
        if trial and name in (RISE_THREE, OPEN_FOUR):
            axis = "3x0-dyp1" if name == RISE_THREE else "4x0-dyp0"
            template = bank.get(f"hard-{axis}-r{(trial % 3) + 2}", bank[name]).plan
        tile = transform(template, 0, bool(rng.getrandbits(1)), delta(template.pads[0][0], origin))
        pad, landing = tile.pads
        target = landing[0]
        obstacles = tile.obstacles[0]
    if not fits(plan, pad, target, obstacles):
        return None
    return replace(plan, pads=(*plan.pads[:-1], pad, (target,)), obstacles=(*plan.obstacles, obstacles))


def extend_witness(plan: Specimen, prefix: list[Action], bank: dict[str, Recipe], rng: Random, slot: Slot,
                   resources, *, fast: bool) -> tuple[Specimen, list[Action]]:
    stage = len(plan.pads) - 1
    attempted = set()
    for name in segment_options(slot, stage):
        for trial in range(6):
            expanded = extend_layout(plan, name, bank, rng, trial, exit_runway=slot.exit_runway if stage == 1 else 0)
            if expanded is None or expanded in attempted:
                continue
            attempted.add(expanded)
            course = course_json(expanded)
            group = expanded.obstacles[-1]
            hard = name.startswith("hard-")
            modes = (True, False) if not fast or name == DOUBLE_NEO else (True,)
            for mode in modes:
                candidates = search_stage(course, expanded.pads[-2], expanded.pads[-1][0], prefix, resources,
                                          fast=mode, obstacles=group, hard=hard)
                for suffix in candidates:
                    actions = prefix + suffix
                    try:
                        native_jumps(replay(course, actions, resources), expanded.pads, len(actions))
                    except Rejected:
                        continue
                    return expanded, actions
    raise Rejected("search", f"jump {stage + 1} exhausted {segment_options(slot, stage)}")


def candidate(slot: Slot, seed: int, index: int, attempt: int, bank: dict[str, Recipe], resources, *, fast: bool):
    rng = Random(f"diverse-v2:{seed}:{index}:{attempt}")
    recipe = bank[slot.opening]
    plan = recipe.plan
    actions = recipe.actions
    for _ in range(1, slot.jumps):
        plan, actions = extend_witness(plan, actions, bank, rng, slot, resources, fast=fast)
    turn, mirror = rng.randrange(4), bool(rng.getrandbits(1))
    plan = transform(plan, turn, mirror, (rng.randint(-12, 12), rng.randint(-3, 3), rng.randint(-12, 12)))
    plan = replace(plan, name=f"diverse-v2-{seed:x}-{index:03d}-{slot.label}")
    actions = rotate_actions(actions, mirror)
    course = palettes(plan, rng)
    omitted = tuple(range(2, 2 + slot.sparse))
    if omitted:
        course["route"]["targets"] = [target for i, target in enumerate(course["route"]["targets"], 1) if i not in omitted]
    receipt = certify(course, plan, actions, resources, omitted=omitted)
    publication_shortcuts(course, plan, actions, receipt, resources)
    return plan, course, actions, omitted, receipt


def serialise(receipt: V2Receipt) -> dict:
    return {"native": receipt_data(receipt.native), "mechanics": [list(stage) for stage in receipt.mechanics],
            "sparse_route": [asdict(cut) for cut in receipt.sparse_route], "bounds": list(receipt.bounds)}


_bank = None
_resources = None


def initialise(path: Path, load_recipes: bool) -> None:
    global _bank, _resources
    _bank = recipes() if load_recipes else None
    _resources = Resources(str(path))


def generate_slot(job: tuple[Slot, int, int, bool], *, start_attempt=0) -> tuple[dict | None, bytes | None, V2Receipt | None, list[dict]]:
    slot, seed, index, fast = job
    if _bank is None or _resources is None:
        raise RuntimeError("generation worker is not initialised")
    failures = []
    for attempt in range(start_attempt, 3 if fast else 7):
        try:
            plan, course, actions, omitted, receipt = candidate(slot, seed, index, attempt, _bank, _resources, fast=fast)
        except Rejected as error:
            failures.append({"slot": index, "attempt": attempt, "label": slot.label, "code": error.code, "detail": str(error)})
            continue
        raw = course_bytes(course)
        row = {"course": f"courses/{course['id']}.json", "sha256": sha256(raw).hexdigest(), "slot": index,
               "preview": index < len(SHOWCASE), "attempt": attempt, "plan": asdict(plan), "actions": actions,
               "omitted": omitted, "receipt": serialise(receipt)}
        return row, raw, receipt, failures
    return None, None, None, failures


def verify_row(row: dict, raw: bytes, resources) -> V2Receipt:
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"course digest changed: {row['course']}")
    course, plan = json.loads(raw), restore_plan(row["plan"])
    receipt = certify(course, plan, row["actions"], resources, omitted=tuple(row["omitted"]))
    publication_shortcuts(course, plan, row["actions"], receipt, resources)
    if serialise(receipt) != row["receipt"]:
        raise ValueError(f"native receipt changed: {row['course']}")
    return receipt


def verify_job(job: tuple[Path, dict]) -> V2Receipt:
    root, row = job
    return verify_row(row, (root / row["course"]).read_bytes(), _resources)


def statistics(receipts: list[V2Receipt], requested: int) -> dict:
    dense = [r for r in receipts if len(r.mechanics) >= 6]
    distribution = Counter(sum(bool(stage) for stage in r.mechanics) for r in dense)
    sparse = Counter(len(r.sparse_route) for r in receipts if r.sparse_route)
    return {"requested": requested, "published": len(receipts), "long_courses": len(dense),
            "long_density": dict(sorted(distribution.items())), "sparse_route": dict(sorted(sparse.items())),
            "cuts_verified": sum(len(r.sparse_route) for r in receipts), "quota_counts": dict(sorted(quota_counts(receipts).items())),
            "jumps": sum(len(r.native.jumps) for r in receipts),
            "native_shortcut_trials": sum(r.native.shortcut_trials for r in receipts)}


def print_summary(stats: dict) -> None:
    print(f"Certified {stats['published']}/{stats['requested']} courses, {stats['jumps']} native jumps.")
    print(f"Long courses {stats['long_courses']}; hard/obstacle segment distribution {stats['long_density']}.")
    print(f"Sparse courses by omitted pads {stats['sparse_route']}; {stats['cuts_verified']} verified elevation cuts.")


def record_batch(root: Path, count: int, results, *, seed: int, fast: bool) -> None:
    receipts = []
    failures = []
    (root / "courses").mkdir()
    with (root / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as manifest:
        for row, raw, receipt, rejected in results:
            failures.extend(rejected)
            if row is None:
                continue
            (root / row["course"]).write_bytes(raw)
            manifest.write(json.dumps(row, separators=(",", ":")) + "\n")
            receipts.append(receipt)
    stats = statistics(receipts, count)
    write_json(root / "summary.json", {**stats, "seed": seed, "fast": fast, "action_version": ACTION_VERSION,
                                       "horizon_commit": PIN, "failures": failures})
    print_summary(stats)
    if len(receipts) != count:
        raise Rejected("batch", "quota slots exhausted; see summary.json")
    if not fast:
        require_quotas(receipts)


def export_preview(root: Path, output: Path) -> None:
    rows = [row for row in load_manifest(root) if row["preview"]]
    if len(rows) != len(SHOWCASE):
        raise ValueError("the preview requires the full showcase")
    files = []
    for row in rows:
        source = root / row["course"]
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != row["sha256"] or list(studio_bounds(json.loads(raw))) != row["receipt"]["bounds"]:
            raise ValueError(f"showcase bytes changed: {source}")
        files.append((source.name, raw))
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files:
        (output / name).write_bytes(raw)
    print(f"Exported {len(files)} digest-checked, Studio-sized Course v1 JSON files.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify", "preview"))
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--preview-root", type=Path, default=ROOT / "research/previews/diverse_v2")
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--seed", type=int, default=70119)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--count", type=int)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if ACTION_VERSION != 7 or args.workers < 1 or args.seed < 0:
        parser.error("Action v7, positive workers and a nonnegative seed are required")
    if args.command == "preview":
        export_preview(args.out, args.preview_root)
        return
    with ProcessPoolExecutor(args.workers, initializer=initialise,
                             initargs=(args.resources, args.command == "generate")) as workers:
        if args.command == "verify":
            rows = load_manifest(args.out)
            summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            receipts = list(workers.map(verify_job, ((args.out, row) for row in rows)))
            stats = statistics(receipts, summary["requested"])
            if json.loads(json.dumps(stats)) != {key: summary[key] for key in stats} or len(receipts) != summary["requested"]:
                raise ValueError("replayed batch does not match the publication summary")
            if not summary["fast"]:
                require_quotas(receipts)
            print_summary(stats)
            return
        count = args.count if args.count is not None else (len(SHOWCASE) if args.fast else 48)
        if not (1 <= count <= len(SHOWCASE) if args.fast else count >= 24 and count % len(SHOWCASE) == 0):
            parser.error(f"fast batches use 1–{len(SHOWCASE)} slots; full batches use at least 24 in multiples of {len(SHOWCASE)}")
        args.out.mkdir(parents=True, exist_ok=False)
        jobs = ((slot, args.seed, index, args.fast) for index, slot in enumerate(batch_slots(count)))
        record_batch(args.out, count, workers.map(generate_slot, jobs), seed=args.seed, fast=args.fast)


if __name__ == "__main__":
    main()
