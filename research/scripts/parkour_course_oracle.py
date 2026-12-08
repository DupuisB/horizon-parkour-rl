"""Publication gates for diverse courses. The evaluator derives claims from geometry and native replay."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from math import acos, degrees, floor, hypot

from parkour_native_search import Frame, make_batch, replay, search_direct
from parkour_probe_cases import AXES, STONE, Action, Cell, Obstacle, Specimen, point, xyz


REQUIRED = {
    "gap_elevation": {*(f"dy:{dy}" for dy in range(-3, 2)), "axial-4", "diagonal"},
    "pad_momentum": {"1x1", "1x2", "1x3", "2x2", "l-turn", "back-walled-pad", "bm", "mm", "hh"},
    "ceiling": {f"{height}bc-{placement}" for height in (2, 3)
                for placement in ("takeoff", "beam", "landing", "tunnel")},
    "neo": {"neo-1-straight", "neo-1-diagonal", "neo-1-reverse", "neo-1-drop", "neo-2-diagonal",
            "neo-3-drop", "neo-1-3bc", "neo-1-walled"},
    "walls_openings": {"corridor", "doorway-straight", "doorway-diagonal", "flanking-wall", "backstop-wall",
                       "blind-landing"},
    "turn_rhythm": {"straight", "slight", "smart", "switchback", "straight-chain", "diagonal-chain",
                    "zigzag-chain", "fast-to-stop"},
    "clutter_palette": {"mixed-palette", "safe-clutter"},
}


class Rejected(ValueError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class Receipt:
    jumps: tuple[tuple[int, int], ...]
    constrained: int
    shortcut_trials: int
    buckets: dict[str, set[str]]


def course_schema(course: dict, resources) -> None:
    # NativeBatch loads through Rust Course::from_json and checks the standing hitbox.
    try:
        with closing(make_batch(course, 1, resources)) as batch:
            batch.reset(seed=42)
    except (KeyError, TypeError, ValueError) as error:
        raise Rejected("schema", str(error)) from error


def layout(course: dict, plan: Specimen, *, omitted: tuple[int, ...] = ()) -> None:
    pads = plan.pads
    if len(plan.obstacles) != len(pads) - 1 or any(not pad or len({p[1] for p in pad}) != 1 for pad in pads):
        raise Rejected("layout", "each stage needs a nonempty, level support pad")
    spawn = course["spawn"]["position"]
    routes = tuple(xyz(p) for p in course.get("route", {}).get("targets", ()))
    goal = course["goal"]
    if (floor(spawn[0]), floor(spawn[1]) - 1, floor(spawn[2])) != pads[0][0] or (
        routes != tuple(pad[0] for i, pad in enumerate(pads[1:-1], 1) if i not in omitted)
        or xyz(goal["min"]) != pads[-1][0]
        or xyz(goal["max"]) != pads[-1][0]
    ):
        raise Rejected("layout", "spawn, ordered targets, and single-block goal must agree with support geometry")
    roles = [p for pad in pads for p in pad]
    roles.extend(p for group in plan.obstacles for obstacle in group for p in obstacle.cells)
    roles.extend(plan.clutter)
    occupied = {xyz(b["position"]) for b in course["blocks"]}
    if len(roles) != len(set(roles)) or set(roles) != occupied:
        raise Rejected("layout", "support, obstacle, and clutter roles must partition the placed blocks")
    for group in plan.obstacles:
        if len(group) > 2 or any(not o.cells for o in group):
            raise Rejected("layout", "an obstacle stack requires one or two nonempty modifiers")
    for pad in pads:
        if any((x, y + h, z) in occupied for x, y, z in pad for h in (1, 2)):
            raise Rejected("layout", "support pad has blocked standing space")
        pending = set(pad[1:])
        reachable = [pad[0]]
        for x, y, z in reachable:
            neighbors = pending & {(x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1)}
            pending.difference_update(neighbors)
            reachable.extend(sorted(neighbors))
        if pending:
            raise Rejected("layout", "a pad's runway cells must be edge-connected")
    if any(y > min(p[1] for pad in pads for p in pad) - 4 for _, y, _ in plan.clutter):
        raise Rejected("clutter", "distractor top can connect to the route's support levels")


def native_jumps(frames: list[Frame], pads: tuple[tuple[Cell, ...], ...], ticks: int) -> tuple[tuple[int, int], ...]:
    if len(frames) != ticks + 1 or frames[-1].status != "success":
        raise Rejected("replay", "native episode did not finish on the last supplied tick")
    starts = [i for i, f in enumerate(frames) if f.jumped]
    contacts = [(i, f.landed) for i, f in enumerate(frames) if f.landed is not None]
    if tuple(p for _, p in contacts) != tuple(pad[0] for pad in pads[1:]) or len(starts) != len(contacts):
        raise Rejected("replay", "native contacts must land each ordered target once, with one launch per stage")
    previous = 0
    jumps = []
    for stage, (launch, (finish, _)) in enumerate(zip(starts, contacts, strict=True)):
        x, y, z = pads[stage][-1]
        if not previous < launch < finish or not frames[launch - 1].grounded or not any(
            f.grounded and abs(f.position[1] - y - 1) < 1e-6
            and max(x - f.position[0], f.position[0] - x - 1) < 0.3
            and max(z - f.position[2], f.position[2] - z - 1) < 0.3
            for f in frames[max(previous, launch - 3):launch]
        ):
            raise Rejected("replay", f"jump {stage + 1} did not leave its designated lip")
        jumps.append((launch, finish))
        previous = finish
    return tuple(jumps)


def in_footprint(p: tuple[float, float, float], block: Cell) -> bool:
    return block[0] - 0.3 < p[0] < block[0] + 1.3 and block[2] - 0.3 < p[2] < block[2] + 1.3


def wall_plane(cells: tuple[Cell, ...]) -> tuple[int, int]:
    # Choose the thin horizontal axis as the direction through the wall.
    depth = min((0, 2), key=lambda axis: max(p[axis] for p in cells) - min(p[axis] for p in cells))
    return depth, 2 - depth


def doorway(cells: tuple[Cell, ...], occupied: set[Cell], frames: list[Frame]) -> bool:
    depth, cross = wall_plane(cells)
    for sill in cells:
        def offset(horizontal: int, height: int) -> Cell:
            p = list(sill)
            p[cross] += horizontal
            p[1] += height
            return p[0], p[1], p[2]

        border = {offset(0, 3), *(offset(side, y) for side in (-1, 1) for y in (1, 2))}
        if not border.issubset(cells) or {offset(0, 1), offset(0, 2)} & occupied:
            continue
        inside = [f for f in frames if sill[depth] < f.position[depth] < sill[depth] + 1]
        if inside and any(sill[cross] + 0.3 - 1e-6 <= f.position[cross] <= sill[cross] + 0.7 + 1e-6
                          and sill[1] + 1 - 1e-6 <= f.position[1] <= sill[1] + 1.2 + 1e-6 for f in inside):
            before = frames[0].position[depth] - sill[depth]
            after = frames[-1].position[depth] - sill[depth]
            if min(before, after) < 0 and max(before, after) > 1:
                return True
    return False


def corridor(cells: tuple[Cell, ...], occupied: set[Cell], frames: list[Frame]) -> bool:
    blocks = set(cells)
    for cross in (0, 2):
        depth = 2 - cross
        constrained_rows = set()
        for wall in cells:
            opposite = list(wall)
            opposite[cross] += 2
            middle = opposite.copy()
            middle[cross] -= 1
            if tuple(opposite) not in blocks or tuple(middle) in occupied:
                continue
            if any(wall[depth] < f.position[depth] < wall[depth] + 1
                   and wall[cross] + 1.3 - 1e-6 <= f.position[cross] <= wall[cross] + 1.7 + 1e-6
                   and f.position[1] < wall[1] + 1 and f.position[1] + 1.8 > wall[1] for f in frames):
                constrained_rows.add(wall[depth])
        if len(constrained_rows) >= 2:
            return True
    return False


def force_wrap(obstacle: Obstacle, a: Cell, b: Cell, frames: list[Frame]) -> bool:
    # Sample the straight, interpolated body volumes at 1/64-block intervals or finer.
    samples = max(abs(a[i] - b[i]) for i in range(3)) * 64 + 1
    between = [(a[0] + 0.5 + (b[0] - a[0]) * k / samples, a[1] + 1 + (b[1] - a[1]) * k / samples,
                a[2] + 0.5 + (b[2] - a[2]) * k / samples) for k in range(samples + 1)]
    blockers = [p for p in obstacle.cells if any(in_footprint(f, p) and f[1] < p[1] + 1 and f[1] + 1.8 > p[1]
                                                for f in between)]
    if not blockers:
        return False
    depth = 2 if abs(b[2] - a[2]) >= abs(b[0] - a[0]) else 0
    cross = 2 - depth
    # A multi-block Neo must extend longitudinally, and the replay must pass every blocking row.
    if obstacle.kind.startswith("neo-"):
        length = int(obstacle.kind.split("-")[1])
        if len({p[depth] for p in obstacle.cells}) != length:
            return False
        variant = obstacle.kind.split("-", 2)[2]
        if (variant == "diagonal" and a[cross] == b[cross]) or (variant == "straight" and a[cross] != b[cross]):
            return False
        if (variant == "drop" and b[1] - a[1] > -2) or (variant == "reverse" and abs(b[depth] - a[depth]) != length + 1):
            return False
    for row in {p[depth] for p in obstacle.cells}:
        if not any(row < f.position[depth] < row + 1 and any(
            p[depth] == row and f.position[1] < p[1] + 1 and f.position[1] + 1.8 > p[1]
            and (f.position[cross] <= p[cross] - 0.3 + 1e-6 or f.position[cross] >= p[cross] + 1.3 - 1e-6)
            for p in obstacle.cells
        ) for f in frames):
            return False
    return True


def obstacle_matters(course: dict, obstacle: Obstacle, a: Cell, b: Cell, frames: list[Frame], actions: list[Action],
                     start: int, end: int, resources) -> bool:
    occupied = {xyz(block["position"]) for block in course["blocks"]}
    flight = frames[start:end + 1]
    kind = obstacle.kind
    if kind.startswith(("2bc", "3bc")):
        clearance, placement = int(kind[0]), kind[4:]
        reference = b if placement == "landing" else a
        if any(p[1] != reference[1] + clearance + 1 for p in obstacle.cells):
            return False
        if placement in ("takeoff", "landing") and reference not in {
            (x, reference[1], z) for x, _, z in obstacle.cells
        }:
            return False
        depth = 2 if abs(b[2] - a[2]) >= abs(b[0] - a[0]) else 0
        lower, upper = sorted((a[depth], b[depth]))
        rows = {p[depth] for p in obstacle.cells}
        if placement == "beam" and not all(lower < row < upper for row in rows):
            return False
        if placement == "tunnel" and not set(range(lower, upper + 1)) <= rows:
            return False
        return any(abs(f.velocity[1] + 0.0784) < 2e-6 and any(
            abs(f.position[1] + 1.8 - p[1]) < 2e-6 and in_footprint(f.position, p) for p in obstacle.cells
        ) for f in flight)
    if kind.startswith("neo-") or kind == "blind-landing":
        return force_wrap(obstacle, a, b, flight)
    if kind == "corridor":
        return corridor(obstacle.cells, occupied, flight)
    if kind.startswith("doorway-"):
        diagonal = a[0] != b[0] and a[2] != b[2]
        return diagonal == (kind == "doorway-diagonal") and doorway(obstacle.cells, occupied, flight)
    if kind in ("back-walled-pad", "backstop-wall", "flanking-wall"):
        removed = {**course, "blocks": [block for block in course["blocks"] if xyz(block["position"]) not in obstacle.cells]}
        return wall_counterfactual(course, removed, kind, b, actions, start, end, resources)
    return False


def wall_counterfactual(course: dict, removed: dict, kind: str, target: Cell, actions: list[Action],
                        start: int, end: int, resources) -> bool:
    if kind == "backstop-wall":
        sentinel = point((target[0] + 12, target[1], target[2] + 12))
        new_goal = {"min": sentinel, "max": sentinel}
        definitions = [{**c, "goal": new_goal, "blocks": [*c["blocks"], {"position": sentinel, "id": STONE}]}
                       for c in (course, removed)]
        controls = [actions[:end] + [[1, 0, 0, 1, 0, 3]] * 8]
    else:
        definitions = [course, removed]
        controls = [actions[:end]]
        if kind == "flanking-wall":
            controls.extend(actions[:start] + [[0, lateral, 0, 0, 0, 3]] * 8 for lateral in (1, 2))
    for control in controls:
        intact, open_wall = (replay(c, control, resources) for c in definitions)
        if intact[:start + 1] != open_wall[:start + 1]:
            continue
        if any(hypot(f.position[0] - g.position[0], f.position[2] - g.position[2]) > 1e-6
               for f, g in zip(intact[start + 1:], open_wall[start + 1:])):
            return True
    return False


def shortcut_screen(course: dict, plan: Specimen, actions: list[Action], jumps: tuple[tuple[int, int], ...], resources) -> int:
    trials = 0
    for i, pad in enumerate(plan.pads[:-2]):
        prefix = actions[:jumps[i - 1][1]] if i else []
        # Any exposed cell on a later runway can be used to skip ahead, including edge-only contact.
        for target in (p for later in plan.pads[i + 2:] for p in later):
            dy = target[1] - pad[0][1]
            # Horizontal center distance is deliberately generous for drops and corner-to-corner contact.
            possible = [p for p in pad if hypot(target[0] - p[0], target[2] - p[2]) <= 6.15 + 0.65 * max(0, -dy)]
            if dy > 1 or not possible:
                continue
            if dy < 0 and any(max(abs(p[0] - target[0]), abs(p[2] - target[2])) <= 1 for p in possible):
                raise Rejected("shortcut", f"lower pad {target} lies under or beside a nonconsecutive support")
            trial = {k: v for k, v in course.items() if k != "route"}
            trial["goal"] = {"min": point(target), "max": point(target)}
            nearest = min(possible, key=lambda p: hypot(target[0] - p[0], target[2] - p[2]))
            for approach in dict.fromkeys((pad, (nearest,), (pad[0],), (pad[-1],))):
                trials += 1
                if search_direct(trial, approach, target, prefix, resources, fast=False, limit=1):
                    raise Rejected("shortcut", f"Horizon reached {target} directly from pad {i + 1}")
                if dy < 0:
                    trials += 1
                    if search_direct(trial, approach, target, prefix, resources, fast=False, walkoff=True, limit=1):
                        raise Rejected("shortcut", f"Horizon walked off pad {i + 1} onto {target}")
    return trials


def pad_shape(pad: tuple[Cell, ...]) -> str:
    if len(pad) == 1:
        return "1x1"
    xs, zs = {p[0] for p in pad}, {p[2] for p in pad}
    if min(len(xs), len(zs)) == 1:
        return f"1x{len(pad)}"
    if len(pad) == 3 and len(xs) == len(zs) == 2:
        return "l-turn"
    if len(pad) == 4 and len(xs) == len(zs) == 2:
        return "2x2"
    return "wide-runway"


def speed(frame: Frame) -> float:
    return hypot(frame.velocity[0], frame.velocity[2])


def measure_buckets(course: dict, plan: Specimen, frames: list[Frame], actions: list[Action],
                    jumps: tuple[tuple[int, int], ...]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {axis: set() for axis in AXES}
    headings = []
    for a, b in pairwise(plan.pads):
        dx, dy, dz = (b[0][i] - a[-1][i] for i in range(3))
        major, minor = sorted((max(0, abs(dx) - 1), max(0, abs(dz) - 1)), reverse=True)
        result["gap_elevation"].update((f"dy:{dy}", f"gap:{major}x{minor}"))
        if dx and dz:
            result["gap_elevation"].add("diagonal")
        if major == 4 and not (dx and dz):
            result["gap_elevation"].add("axial-4")
        result["pad_momentum"].add(pad_shape(a))
        headings.append((dx, dz))
    for stage, ((ax, az), (bx, bz)) in enumerate(pairwise(headings)):
        denominator = hypot(ax, az) * hypot(bx, bz)
        if not denominator:
            continue
        angle = degrees(acos(min(1.0, max(-1.0, (ax * bx + az * bz) / denominator))))
        for category, lower, upper in (("straight", 0, 20), ("slight", 20, 50.00001), ("smart", 60, 135),
                                       ("switchback", 135, 180.00001)):
            if lower <= angle < upper:
                result["turn_rhythm"].add(category)
        land, next_launch = jumps[stage][1], jumps[stage + 1][0]
        if all(len(pad) == 1 for pad in plan.pads[stage:stage + 3]) and speed(frames[land]) >= 0.10 \
                and speed(frames[next_launch]) >= 0.16 and actions[next_launch - 1][3] == 1:
            if ax * bx < 0 or az * bz < 0:
                result["turn_rhythm"].add("zigzag-chain")
            elif ax and az and bx and bz and angle < 20:
                result["turn_rhythm"].add("diagonal-chain")
            elif angle < 20:
                result["turn_rhythm"].add("straight-chain")
        if len(plan.pads[stage + 1]) == 1 and hypot(ax, az) >= 5 and angle >= 60 and speed(frames[land]) >= 0.21 \
                and min(speed(f) for f in frames[land:next_launch]) <= 0.09:
            result["turn_rhythm"].add("fast-to-stop")
    for group in plan.obstacles:
        for obstacle in group:
            kind = obstacle.kind
            axis = "ceiling" if kind.startswith(("2bc", "3bc")) else "neo" if kind.startswith("neo-") else "walls_openings"
            result[axis].add(kind)
            if kind == "back-walled-pad":
                result["pad_momentum"].add(kind)
    if len(plan.pads[0]) == 1:
        x, _, z = plan.pads[0][0]
        sx, _, sz = course["spawn"]["position"]
        if any(o.kind == "2bc-takeoff" for o in plan.obstacles[0]):
            result["pad_momentum"].add("hh")
        elif 0.24 <= hypot(sx - x - 0.5, sz - z - 0.5) <= 0.4:
            result["pad_momentum"].add("bm")
        elif hypot(sx - x - 0.5, sz - z - 0.5) <= 0.05:
            result["pad_momentum"].add("mm")
    if len({p["id"] for p in course["blocks"]}) == 2:
        result["clutter_palette"].add("mixed-palette")
    if plan.clutter:
        result["clutter_palette"].add("safe-clutter")
    return result


def assess(course: dict, plan: Specimen, actions: list[Action], resources, *, omitted: tuple[int, ...] = ()) -> Receipt:
    course_schema(course, resources)
    layout(course, plan, omitted=omitted)
    frames = replay(course, actions, resources)
    jumps = native_jumps(frames, plan.pads, len(actions))
    constrained = 0
    start = 0
    for i, (_, end) in enumerate(jumps):
        group = plan.obstacles[i]
        for obstacle in group:
            suffix = obstacle.kind.rsplit("-", 1)[-1]
            if obstacle.kind.startswith("neo-") and suffix in ("2bc", "3bc", "walled"):
                companion = "flanking-wall" if suffix == "walled" else suffix
                if not any(o.kind.startswith(companion) for o in group):
                    raise Rejected("must-matter", f"jump {i + 1} lacks {companion} for {obstacle.kind}")
            if not obstacle_matters(course, obstacle, plan.pads[i][-1], plan.pads[i + 1][0], frames,
                                    actions, start, end, resources):
                raise Rejected("must-matter", f"jump {i + 1} did not demonstrate {obstacle.kind}")
            constrained += 1
        start = end
    shortcut_trials = shortcut_screen(course, plan, actions, jumps, resources)
    return Receipt(jumps, constrained, shortcut_trials, measure_buckets(course, plan, frames, actions, jumps))


def coverage(receipts: list[Receipt]) -> dict[str, Counter]:
    return {axis: Counter(bucket for row in receipts for bucket in row.buckets[axis]) for axis in AXES}


def require_coverage(receipts: list[Receipt]) -> dict[str, Counter]:
    counts = coverage(receipts)
    missing = {axis: sorted(REQUIRED[axis] - counts[axis].keys()) for axis in AXES if not REQUIRED[axis] <= counts[axis].keys()}
    if missing:
        raise Rejected("coverage", str(missing))
    drills = sum(len(row.jumps) in (1, 2) for row in receipts)
    courses = sum(6 <= len(row.jumps) <= 12 for row in receipts)
    with_obstacles = sum(row.constrained > 0 for row in receipts)
    if min(drills, courses) * 4 < len(receipts) or with_obstacles * 3 < len(receipts):
        raise Rejected("coverage", "both scales need at least 25% of the batch and obstacles at least 33%")
    return counts
