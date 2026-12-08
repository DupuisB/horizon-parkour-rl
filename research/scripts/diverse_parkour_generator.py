"""Compose measured full-block jump geometries and certify continuous Action v7 courses."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import hypot
from random import Random

from parkour_course_oracle import Receipt, Rejected, assess
from parkour_feasibility import PIN, TABLE
from parkour_native_search import search_stage
from parkour_probe_cases import (
    COBBLESTONE, STONE, Action, Cell, Obstacle, Specimen, course_json, heading, publication_followup, rhythm_followup, specimens,
)


@dataclass(frozen=True)
class Recipe:
    plan: Specimen
    actions: list[Action]


@dataclass(frozen=True)
class Slot:
    label: str
    recipe: str
    jumps: int
    preview: bool = False


@dataclass(frozen=True)
class Published:
    plan: Specimen
    actions: list[Action]
    receipt: Receipt


# The preview uses both scales, with a deliberate witness for each required mechanic.
PREVIEW = (
    ("2bc", "2bc-takeoff-z2-dy-1", 1), ("2bc", "2bc-beam-z2-dyp0", 1), ("2bc", "2bc-tunnel-z2-dyp0", 1),
    ("3bc", "3bc-takeoff-z2-dyp0", 1), ("3bc", "3bc-beam-z3-dyp0", 1), ("3bc", "3bc-tunnel-z3-dyp0", 1),
    ("landing-ceilings", "2bc-landing-z2-dyp1", 1), ("landing-ceilings", "3bc-landing-z2-dyp0", 1),
    ("straight-neos", "neo-1-straight", 1), ("straight-neos", "neo-1-reverse", 1),
    ("diagonal-neos", "neo-1-diagonal", 1), ("diagonal-neos", "neo-2-diagonal", 7),
    ("double-neos", "neo-2-diagonal", 1), ("double-neos", "neo-2-drop", 1),
    ("triple-neos", "neo-3-drop-offset", 1), ("triple-neos", "neo-3-drop-offset", 6),
    ("drop-neos", "neo-1-drop", 1), ("drop-neos", "neo-2-drop-offset", 1),
    ("corridors", "corridor", 1), ("corridors", "corridor", 8),
    ("doorways", "doorway-straight", 1), ("doorways", "doorway-diagonal", 1),
    ("walls", "flanking-wall", 1), ("walls", "backstop-wall", 1), ("walls", "back-walled-pad", 1),
    ("walls", "blind-landing-screen", 1), ("turns", "slight-turn", 2), ("turns", "tiered-smart-turn-x2-z1", 2),
    ("switchbacks", "tiered-switchback-x0", 2), ("switchbacks", "tiered-switchback-x2", 9),
    ("one-block-chains", "straight-chain", 2), ("one-block-chains", "tiered-diagonal-chain-x2-z2", 2),
    ("one-block-chains", "zigzag-chain", 2), ("fast-to-stop", "fast-to-stop-rise-x2-z5", 2),
    ("stacked", "2bc-beam-corridor", 1), ("stacked", "neo-1-3bc", 1), ("stacked", "neo-1-walled", 1),
    ("stacked", "2bc-beam-corridor", 10), ("momentum", "momentum-bm", 1), ("momentum", "momentum-mm", 1),
    ("momentum", "momentum-hh", 1), ("pads", "pad-2x2-gap2", 1), ("pads", "pad-l-turn-gap2", 1),
    ("elevation", "gap-1x0-dy-2-1x3", 6),
)


class Bank:
    def __init__(self):
        plans = {case.name: case for case in (*specimens(), *rhythm_followup(), *publication_followup())}
        self.recipes = {}
        for path in (TABLE, TABLE.with_name("parkour_feasibility_rhythm_v1.json"),
                     TABLE.with_name("parkour_feasibility_publication_v1.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["action_version"] != 7 or data["search"] != "full" or data["horizon_commit"] != PIN:
                raise ValueError(f"{path.name} must use the full Action v7 search and pinned Horizon")
            self.recipes.update({row["case"]: Recipe(plans[row["case"]], row["witness"]["actions"])
                                 for row in data["cells"] if "witness" in row and not plans[row["case"]].walkoff})
        self.open_steps = sorted({delta(a[-1], b[0]) for recipe in self.recipes.values()
                                  if recipe.plan.axis == "gap_elevation" for a, b in zip(recipe.plan.pads, recipe.plan.pads[1:])
                                  if 3.0 <= hypot(b[0][0] - a[-1][0], b[0][2] - a[-1][2]) <= 4.5})
        self.gap_recipes: dict[str, str] = {}
        for name, recipe in sorted(self.recipes.items()):
            if recipe.plan.axis == "gap_elevation":
                self.gap_recipes.setdefault(recipe.plan.bucket, name)
        self.interior = tuple(self.recipes[name] for name in ("3bc-beam-z2-dyp0", "2bc-beam-corridor",
                                                              "2bc-takeoff-z2-dy-1", "corridor"))

    def slots(self, count: int, seed: int, *, fast: bool) -> list[Slot]:
        if fast:
            smoke = (0, 8, 12, 17, 19, 21, 28, 30, 33, 37, 42, 43)
            return [Slot(*PREVIEW[i], preview=True) for i in smoke[:count]]
        planned = [Slot(*row, preview=True) for row in PREVIEW[:count]]
        # Balance by axis and then by mechanism. A large feasibility table cannot monopolize the draw.
        by_axis: dict[str, dict[str, list[str]]] = {}
        replacements = {"smart-turn": "tiered-smart-turn-x2-z1", "diagonal-chain": "tiered-diagonal-chain-x2-z2",
                        "fast-to-stop": "fast-to-stop-rise-x2-z5", "blind-landing": "blind-landing-screen"}
        excluded = {"switchback", "switchback-180", "mixed-with-clutter", *replacements.values(),
                    *(p.name for p in publication_followup())}
        for name, recipe in self.recipes.items():
            if name not in excluded:
                by_axis.setdefault(recipe.plan.axis, {}).setdefault(recipe.plan.bucket, []).append(name)
        rng = Random(seed)
        axes = sorted(by_axis)
        gap_quota = tuple(self.gap_recipes[key] for key in sorted(self.gap_recipes))
        first_gap_slot = len(planned)
        for index in range(len(planned), count):
            axis = axes[index % len(axes)]
            buckets = by_axis[axis]
            bucket = rng.choice(sorted(buckets))
            name = replacements.get(original := rng.choice(sorted(buckets[bucket])), original)
            if index - first_gap_slot < len(gap_quota):
                axis, name = "gap_elevation", gap_quota[index - first_gap_slot]
            source = self.recipes[name].plan
            # These short, deep drops leave too little separation for the next leg of the compound course.
            standalone_drop = source.axis == "gap_elevation" and source.bucket in {"0x0-dy-3", "1x0-dy-3"}
            size = len(source.pads) - 1 if index % 5 == 0 or standalone_drop else 6 + index % 7
            planned.append(Slot(axis.replace("_", "-"), name, size))
        return planned


def delta(a: Cell, b: Cell) -> Cell:
    return b[0] - a[0], b[1] - a[1], b[2] - a[2]


def add(a: Cell, b: Cell) -> Cell:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def rotate(x: float, z: float, turn: int, mirror: bool) -> tuple[float, float]:
    if mirror:
        x = -x
    return ((x, z), (-z, x), (-x, -z), (z, -x))[turn]


def transform(plan: Specimen, turn: int, mirror: bool, offset: Cell = (0, 0, 0)) -> Specimen:
    def move(p: Cell) -> Cell:
        x, z = rotate(p[0], p[2], turn, mirror)
        return add((int(x), p[1], int(z)), offset)

    return replace(plan, pads=tuple(tuple(map(move, pad)) for pad in plan.pads),
                   obstacles=tuple(tuple(Obstacle(o.kind, tuple(map(move, o.cells)), -o.side if mirror else o.side)
                                         for o in group) for group in plan.obstacles),
                   yaw=(((-plan.yaw if mirror else plan.yaw) + turn * 90) + 180) % 360 - 180,
                   offset=rotate(*plan.offset, turn, mirror), clutter=tuple(map(move, plan.clutter)))


def rotate_actions(actions: list[Action], mirror: bool) -> list[Action]:
    if not mirror:
        return actions
    return [[forward, (3 - strafe) if strafe else 0, jump, sprint, crouch, 6 - yaw]
            for forward, strafe, jump, sprint, crouch, yaw in actions]


def palettes(plan: Specimen, rng: Random) -> dict:
    course = course_json(plan)
    palette = [rng.choice((STONE, COBBLESTONE)) for _ in course["blocks"]]
    if len(set(palette)) == 1:
        palette[-1] = STONE if palette[-1] == COBBLESTONE else COBBLESTONE
    for block, material in zip(course["blocks"], palette, strict=True):
        block["id"] = material
    return course


def decorate(plan: Specimen, rng: Random) -> Specimen:
    low = min(p[1] for pad in plan.pads for p in pad)
    occupied = {p for group in plan.obstacles for obstacle in group for p in obstacle.cells}
    anchors = [pad[0] for pad in plan.pads]
    debris = set()
    for x, _, z in rng.sample(anchors, min(len(anchors), rng.randint(1, 3))):
        p = x + rng.choice((-4, -3, 3, 4)), low - rng.randint(4, 6), z + rng.randint(-3, 3)
        if p not in occupied:
            debris.add(p)
    return replace(plan, clutter=tuple(sorted(debris)))


def fits(plan: Specimen, pad: tuple[Cell, ...], target: Cell, obstacles: tuple[Obstacle, ...]) -> bool:
    supports = {p for old in plan.pads[:-1] for p in old}
    blockers = {p for group in plan.obstacles for o in group for p in o.cells}
    new_supports = {*pad, target}
    new_blockers = {p for obstacle in obstacles for p in obstacle.cells}
    if (supports | blockers) & (new_supports | new_blockers) or new_supports & new_blockers:
        return False
    for x, y, z in supports | new_supports:
        if any((x, y + rise, z) in supports | new_supports | blockers | new_blockers for rise in (1, 2)):
            return False
    # Give later targets a buffer from nonconsecutive pads, in every direction and at every height.
    return not any(target[1] - y <= 1 and hypot(target[0] - x, target[2] - z) <= 6.15 + 0.65 * max(0, y - target[1])
                   for x, y, z in supports)


def angle_difference(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def layout_next(plan: Specimen, bank: Bank, rng: Random, *, interior: bool) -> Specimen | None:
    origin = plan.pads[-1][0]
    facing = heading(plan.pads[-2][-1], origin)
    features: tuple[Obstacle, ...] = ()
    if interior:
        module = rng.choice(bank.interior).plan
        turns = [turn for turn in range(4) if angle_difference(90 * turn, facing) <= 65]
        if not turns:
            return None
        tile = transform(module, rng.choice(turns), bool(rng.getrandbits(1)))
        tile = transform(tile, 0, False, delta(tile.pads[0][0], origin))
        pad, finish = tile.pads
        features = tile.obstacles[0]
        target = finish[0]
    else:
        # Sample a continuous heading first, then choose a measured integer displacement near that heading.
        desired = facing + rng.uniform(-75, 75)
        local = rng.choice(bank.open_steps)
        directions = {transform_delta(local, turn, flip) for turn in range(4) for flip in (False, True)}
        step = min(directions, key=lambda p: (angle_difference(desired, heading((0, 0, 0), p)), p))
        x, _, z = step
        fx, fz = ((1 if x > 0 else -1), 0) if abs(x) > abs(z) else (0, (1 if z > 0 else -1))
        forward = (fx, 0, fz)
        side = (fz, 0, -fx)
        pad = rng.choice(((origin,), (origin,), (origin, add(origin, forward)),
                          (origin, add(origin, forward), add(add(origin, forward), forward)),
                          (origin, add(origin, side), add(add(origin, side), forward), add(origin, forward))))
        target = add(pad[-1], step)
    if not fits(plan, pad, target, features):
        return None
    return replace(plan, pads=(*plan.pads[:-1], pad, (target,)), obstacles=(*plan.obstacles, features))


def transform_delta(local: Cell, turn: int, mirror: bool) -> Cell:
    x, z = rotate(local[0], local[2], turn, mirror)
    return int(x), local[1], int(z)


def candidate(slot: Slot, seed: int, ordinal: int, attempt: int, bank: Bank, resources, *, fast: bool
              ) -> tuple[Published, dict]:
    token = sha256(f"diverse-v1:{seed}:{ordinal}:{attempt}".encode()).digest()
    rng = Random(int.from_bytes(token[:8], "big"))
    recipe = bank.recipes[slot.recipe]
    turn = rng.randrange(4)
    mirror = bool(rng.getrandbits(1))
    plan = transform(recipe.plan, turn, mirror, (rng.randint(-16, 16), rng.randint(-4, 4), rng.randint(-16, 16)))
    plan = replace(plan, name=f"diverse-{seed:x}-{ordinal:03d}-{slot.recipe}", mixed=False, clutter=())
    actions = rotate_actions(recipe.actions, mirror)
    required_interior = slot.preview and slot.jumps >= 6 and slot.label in {"diagonal-neos", "corridors", "stacked"}
    interior_placed = False
    for stage in range(len(plan.pads) - 1, slot.jumps):
        interior_window = not interior_placed and (
            (required_interior and 2 <= stage < slot.jumps) or (ordinal % 3 == 0 and stage == slot.jumps // 2)
        )
        for trial in range(9):
            interior = interior_window and (trial < 4 or (required_interior and stage == slot.jumps - 1))
            expanded = layout_next(plan, bank, rng, interior=interior)
            if expanded is None:
                continue
            course = course_json(expanded)
            found = search_stage(course, expanded.pads[-2], expanded.pads[-1][0], actions, resources,
                                 fast=True, obstacles=expanded.obstacles[-1])
            if not found and not fast and trial < 2:
                found = search_stage(course, expanded.pads[-2], expanded.pads[-1][0], actions, resources,
                                     fast=False, obstacles=expanded.obstacles[-1])
            if found:
                plan, actions = expanded, actions + found[0]
                interior_placed |= bool(expanded.obstacles[-1])
                break
        else:
            raise Rejected("search", f"no native continuation for jump {stage + 1}")
    if slot.preview or rng.random() < 0.7:
        plan = decorate(plan, rng)
    course = palettes(plan, rng)
    receipt = assess(course, plan, actions, resources)
    return Published(plan, actions, receipt), course


def restore_plan(data: dict) -> Specimen:
    return Specimen(data["name"], data["axis"], data["bucket"],
                    tuple(tuple(tuple(p) for p in pad) for pad in data["pads"]),
                    tuple(tuple(Obstacle(o["kind"], tuple(tuple(p) for p in o["cells"]), o["side"]) for o in group)
                          for group in data["obstacles"]),
                    data["yaw"], tuple(data["offset"]), data["mixed"], tuple(tuple(p) for p in data["clutter"]),
                    data["walkoff"])
