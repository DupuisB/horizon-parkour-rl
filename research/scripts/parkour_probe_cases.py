"""Fixed experimental specimens for full-cube Horizon feasibility measurements."""

from dataclasses import dataclass, replace
from math import atan2, degrees

from generate_training_routes import ALL_GAP_SPECS


Cell = tuple[int, int, int]
Action = list[int]
STONE = "minecraft:stone"
COBBLESTONE = "minecraft:cobblestone"
AXES = ("gap_elevation", "pad_momentum", "ceiling", "neo", "walls_openings", "turn_rhythm", "clutter_palette")


@dataclass(frozen=True)
class Obstacle:
    kind: str
    cells: tuple[Cell, ...]
    side: int = 1


@dataclass(frozen=True)
class Specimen:
    name: str
    axis: str
    bucket: str
    pads: tuple[tuple[Cell, ...], ...]
    obstacles: tuple[tuple[Obstacle, ...], ...]
    yaw: float = 0.0
    offset: tuple[float, float] = (0.0, 0.0)
    mixed: bool = False
    clutter: tuple[Cell, ...] = ()
    walkoff: bool = False


def point(cell: Cell) -> dict[str, int]:
    return dict(zip(("x", "y", "z"), cell, strict=True))


def xyz(point: dict[str, int]) -> Cell:
    return point["x"], point["y"], point["z"]


def heading(a: Cell, b: Cell) -> float:
    return (degrees(atan2(a[0] - b[0], b[2] - a[2])) + 180) % 360 - 180


def course_json(specimen: Specimen) -> dict:
    """Place the lab specimen in an otherwise empty Course v1 world."""
    occupied = {p for pad in specimen.pads for p in pad}
    occupied.update(p for stage in specimen.obstacles for obstacle in stage for p in obstacle.cells)
    occupied.update(specimen.clutter)
    x, y, z = specimen.pads[0][0]
    finish = point(specimen.pads[-1][0])
    return {
        "format_version": 1,
        "id": specimen.name,
        "blocks": [{"position": point(p), "id": COBBLESTONE if specimen.mixed and i % 2 else STONE}
                   for i, p in enumerate(sorted(occupied))],
        "spawn": {"position": [x + 0.5 + specimen.offset[0], y + 1.0, z + 0.5 + specimen.offset[1]],
                  "yaw": specimen.yaw, "pitch": 0.0},
        "goal": {"min": finish, "max": finish},
        **({"route": {"version": 1, "targets": [point(pad[0]) for pad in specimen.pads[1:-1]]}}
           if len(specimen.pads) > 2 else {}),
    }


def gap_case(major: int, minor: int, dy: int, shape: str = "1x3") -> Specimen:
    # A zero minor gap admits axial alignment and the one-cell offset in the design table.
    dx = minor + 1 if minor else 0
    takeoff = (0, 63, 0)
    landing = (dx, 63 + dy, major + 1)
    gap = f"{major}x{minor}-dy{dy:+d}".replace("+", "p")
    shapes = {
        "1x1": (takeoff,),
        "1x2": ((0, 63, -1), takeoff),
        "1x3": ((0, 63, -2), (0, 63, -1), takeoff),
        "2x2": ((0, 63, -1), takeoff, (-1, 63, -1), (-1, 63, 0)),
        "l-turn": ((-1, 63, -1), (0, 63, -1), takeoff),
    }
    pad = shapes[shape]
    if shape == "2x2":
        pad = (pad[0], *pad[2:], pad[1])
    return Specimen(f"gap-{gap}-{shape}", "gap_elevation", gap, (pad, (landing,)), ((),),
                    heading(pad[0], pad[1]) if len(pad) > 1 and shape != "2x2" else heading(takeoff, landing))


def aligned_gap(major: int, minor: int, dy: int) -> Specimen:
    base = gap_case(major, minor, dy)
    x, y, z = base.pads[-1][0]
    pad = tuple((px, 63, pz) for px in range(-x, 1) for pz in range(-z, 1))
    return Specimen(base.name.replace("1x3", "aligned"), base.axis, base.bucket, (pad, ((x, y, z),)), ((),),
                    heading(pad[-1], (x, y, z)))


def roof(clearance: int, placement: str, dz: int, dy: int) -> Specimen:
    landing = (0, 63 + dy, dz)
    rows = {"takeoff": (0,), "beam": (1,), "landing": (dz,), "tunnel": tuple(range(dz + 1))}[placement]
    cells = tuple((0, (63 + dy if placement == "landing" else 63) + clearance + 1, z) for z in rows)
    bucket = f"{clearance}bc-{placement}"
    return Specimen(f"{bucket}-z{dz}-dy{dy:+d}".replace("+", "p"), "ceiling", bucket,
                    (((0, 63, -1), (0, 63, 0)), (landing,)), ((Obstacle(bucket, cells),),))


def neo(length: int, variant: str) -> Specimen:
    dy = {"drop": -3, "straight": -1, "diagonal": -1, "reverse": 0,
          "s-curve": -1, "2bc": -1, "3bc": -1, "walled": -1}[variant]
    dx = {"diagonal": 1, "walled": 0}.get(variant, 0)
    dz = length + (1 if variant == "reverse" else 2)
    if variant == "s-curve":
        dz += 1
    footprint = {(0, z) for z in range(1, length + 1)}
    if variant == "s-curve":
        footprint.update({(0, length + 1), (1, length + 1), (-1, 1)})
    cells = tuple((x, y, z) for x, z in sorted(footprint) for y in range(63 + min(0, dy), 67))
    bucket = f"neo-{length}-{variant}"
    features = [Obstacle(bucket, cells)]
    if variant in ("2bc", "3bc"):
        clearance = int(variant[0])
        features.append(Obstacle(f"{variant}-beam", ((1, 64 + clearance, 1),)))
    if variant == "walled":
        features.append(Obstacle("flanking-wall", tuple((2, y, z) for y in (64, 65) for z in (0, 1, 2))))
    pad = ((0, 63, -1), (0, 63, 0))
    return Specimen(bucket, "neo", bucket, (pad, ((dx, 63 + dy, dz),)), (tuple(features),))


def walls(bucket: str) -> Specimen:
    pad = ((0, 63, -1), (0, 63, 0))
    dz = 3 if bucket != "backstop-wall" else 2
    dx = 1 if bucket in ("doorway-diagonal", "blind-landing") else 0
    if bucket == "back-walled-pad":
        cells = tuple((0, y, -1) for y in (64, 65, 66))
        pad = ((0, 63, 0),)
        dz = 2
    elif bucket == "backstop-wall":
        cells = tuple((x, y, dz + 1) for x in (-1, 0, 1) for y in (64, 65, 66))
    elif bucket.startswith("doorway"):
        cells = tuple((x, y, 1) for x in range(-2, 3) for y in range(63, 68)
                      if x != 0 or y not in (64, 65))
        dz = 3 if dx else 2
    elif bucket == "blind-landing":
        cells = tuple((0, y, 1) for y in range(62, 67))
    else:
        sides = (-1, 1) if bucket == "corridor" else (-1,)
        cells = tuple((x, y, z) for x in sides for y in (64, 65, 66) for z in range(-1, dz + 1))
    dy = -1 if bucket in ("flanking-wall", "blind-landing", "doorway-diagonal") else 0
    return Specimen(bucket, "walls_openings", bucket, (pad, ((dx, 63 + dy, dz),)),
                    ((Obstacle(bucket, cells),),))


def rhythm(bucket: str) -> Specimen:
    first, middle = (0, 63, 0), (0, 63, 3)
    second = {
        "straight-chain": (0, 63, 6), "diagonal-chain": (4, 63, 4), "zigzag-chain": (2, 63, 5),
        "slight-turn": (-2, 63, 6), "smart-turn": (-3, 63, 2), "switchback": (-2, 62, 0),
        "switchback-180": (0, 60, -1), "fast-to-stop": (-2, 63, 5),
        "opposite-neos": (0, 62, 8),
    }[bucket]
    obstacles: tuple[tuple[Obstacle, ...], ...] = ((), ())
    if bucket == "diagonal-chain":
        middle = (2, 63, 2)
        second = (4, 63, 4)
    if bucket in ("zigzag-chain", "smart-turn"):
        middle = (-1, 63, 3)
    if bucket == "fast-to-stop":
        middle = (0, 63, 5)
    pad = (first,) if bucket.endswith("chain") or bucket == "switchback-180" else (
        (0, 63, -3), (0, 63, -2), (0, 63, -1), first)
    if bucket == "fast-to-stop":
        pad = pad[1:]
    if bucket == "opposite-neos":
        middle, second = (0, 62, 4), (0, 61, 8)
        obstacles = ((Obstacle("neo-1-straight", tuple((0, y, 1) for y in range(62, 67))),),
                     (Obstacle("neo-1-straight", tuple((0, y, 5) for y in range(61, 66)), -1),))
    return Specimen(bucket, "turn_rhythm", bucket, (pad, (middle,), (second,)), obstacles,
                    heading(first, middle) if len(pad) == 1 else 0.0)


def specimens() -> list[Specimen]:
    cases = [gap_case(*gap) for gap in ALL_GAP_SPECS]
    cases.extend(aligned_gap(*gap) for gap in ALL_GAP_SPECS if gap[1] >= 2 and gap[0] >= 3)
    cases.extend(gap_case(major, minor, dy) for dy in (-3, -2)
                 for major, minor in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (3, 2), (4, 3)))
    # A shelf occupies the direct drop column. The fall must clear its front face first.
    cases.append(Specimen("tucked-drop", "gap_elevation", "tucked-drop",
                          (((0, 63, 0), (0, 63, 1)), ((0, 60, 1),)),
                          ((Obstacle("tucked-ledge", ((0, 63, 1),)),),), walkoff=True))
    for shape in ("1x1", "1x2", "1x3", "2x2", "l-turn"):
        for major in (1, 2, 3, 4):
            case = gap_case(major, 0, 0, shape)
            cases.append(Specimen(f"pad-{shape}-gap{major}", "pad_momentum", shape, case.pads, case.obstacles,
                                  case.yaw))
    tight = gap_case(3, 0, 0, "1x1")
    for name, offset, yaw in (("bm", -0.29, 0.0), ("mm", 0.0, 0.0), ("hh", -0.21, 0.0)):
        features = ((Obstacle("2bc-takeoff", ((0, 66, 0),)),),) if name == "hh" else ((),)
        pads = (tight.pads[0], ((0, 62, 2),)) if name == "hh" else tight.pads
        cases.append(Specimen(f"momentum-{name}", "pad_momentum", name, pads, features, yaw, (0, offset)))
    cases.extend(roof(c, p, z, dy) for c in (2, 3) for p in ("takeoff", "beam", "landing", "tunnel")
                 for z, dy in ((2, 0), (3, 0), (2, 1), (2, -1)))
    cases.extend(neo(n, variant) for n in (1, 2, 3)
                 for variant in ("straight", "diagonal", "reverse", "s-curve", "drop", "2bc", "3bc", "walled"))
    for n in (2, 3):
        specimen = neo(n, "drop")
        cases.append(Specimen(f"neo-{n}-drop-offset", "neo", specimen.bucket,
                              (specimen.pads[0], ((1, 60, n + 1),)), specimen.obstacles))
    cases.extend(walls(name) for name in ("back-walled-pad", "backstop-wall", "flanking-wall", "corridor",
                                         "doorway-straight", "doorway-diagonal", "blind-landing"))
    tunnel = roof(2, "beam", 2, 0)
    corridor = walls("corridor").obstacles[0][0]
    cases.append(Specimen("2bc-beam-corridor", "ceiling", "2bc-beam", tunnel.pads,
                          ((tunnel.obstacles[0][0], corridor),)))
    cases.extend(rhythm(name) for name in ("straight-chain", "diagonal-chain", "zigzag-chain", "slight-turn",
                                          "smart-turn", "switchback", "switchback-180", "fast-to-stop", "opposite-neos"))
    for x in (0, 1, 2):
        cases.append(Specimen(f"tiered-switchback-x{x}", "turn_rhythm", "switchback",
                              (((0, 63, 0),), ((0, 64, 2),), ((x, 65, -1),)), ((), ())))
    clutter = ((-3, 65, 1), (3, 62, 2), (1, 59, 2))
    cases.append(Specimen("mixed-with-clutter", "clutter_palette", "mixed-with-clutter", tight.pads, ((),),
                          mixed=True, clutter=clutter))
    return cases


def hard_followup() -> list[Specimen]:
    """Deliberate sprint setups for the hard gaps and aligned wraps."""
    cases = []
    for major, minor, dy in ((4, 0, 0), (4, 1, 0), (3, 0, 1), (3, 2, 0), (4, 2, -1)):
        base = gap_case(major, minor, dy)
        x, _, z = base.pads[-1][0]
        for runway in (2, 3, 4):
            # Give diagonal approaches enough lateral space to build momentum toward the target.
            cells = tuple((px, 63, pz) for pz in range(1 - runway, 1)
                          for px in range(-round(x * (runway - 1) / z), 1))
            cases.append(replace(base, name=f"hard-{base.bucket}-r{runway}", pads=(cells, base.pads[-1]),
                                 yaw=heading(cells[0], base.pads[-1][0]), offset=(0.0, -0.26)))
        if minor == 1:
            pad = tuple((0, 63, z) for z in range(-3, 1))
            for index, offset in enumerate((-0.38, -0.24, -0.12, 0.0)):
                cases.append(replace(base, name=f"hard-{base.bucket}-corner{index}", pads=(pad, base.pads[-1]),
                                     yaw=-13, offset=(offset, -0.19)))
    for clearance in (2, 3):
        for placement in ("takeoff", "beam", "tunnel"):
            for dy in (0, -1, -2, -3) if clearance == 2 else (0,):
                base = roof(clearance, placement, 4, dy)
                cells = tuple((0, 63, z) for z in range(-3, 1))
                cases.append(replace(base, name=f"hard-{base.name}", pads=(cells, base.pads[-1]), offset=(0, -0.26)))
    for length, dy in ((1, 0), (2, 0), (3, 0), (3, -1), (3, -2)):
        for runway in (2, 3, 4):
            name = f"neo-{length}-aligned-dy{dy:+d}".replace("+", "p")
            pad = tuple((0, 63, z) for z in range(1 - runway, 1))
            wall = tuple((0, y, z) for z in range(1, length + 1) for y in range(63 + min(0, dy), 67))
            for lateral in ((0.24, 0.45) if runway == 3 else (0.24,)):
                suffix = "-edge" if lateral > 0.4 else ""
                cases.append(Specimen(f"{name}-r{runway}{suffix}", "neo", name, (pad, ((0, 63 + dy, length + 1),)),
                                      ((Obstacle(name, wall),),), offset=(lateral, -0.26)))
            if length == 3 and runway == 3:
                for index, offset in enumerate(((0.38, -0.10), (0.45, 0.07), (0.45, -0.41))):
                    cases.append(replace(cases[-1], name=f"{name}-r{runway}-corner{index}", offset=offset))
    return cases


def rhythm_followup() -> list[Specimen]:
    """Two consecutive rises prevent a one-jump shortcut by elevation."""
    cases = []
    opening = (0, 63, 0)
    arrival = (0, 64, 2)
    for x, z in ((2, 1), (2, 2), (2, 3)):
        cases.append(Specimen(f"tiered-smart-turn-x{x}-z{z}", "turn_rhythm", "smart-turn",
                              ((opening,), (arrival,), ((x, 65, z),)), ((), ())))
    for x, z in ((1, 2), (2, 2), (2, 3)):
        middle = x, 64, z
        finish = 2 * x, 65, 2 * z
        cases.append(Specimen(f"tiered-diagonal-chain-x{x}-z{z}", "turn_rhythm", "diagonal-chain",
                              ((opening,), (middle,), (finish,)), ((), ()), heading(opening, middle)))
    return cases


def publication_followup() -> list[Specimen]:
    base = rhythm("fast-to-stop")
    cases = [Specimen(f"fast-to-stop-rise-x{x}-z{z}", "turn_rhythm", "fast-to-stop",
                      (*base.pads[:2], ((-x, 64, z),)), base.obstacles)
             for x, z in ((1, 5), (2, 5), (2, 4), (3, 5), (2, 6))]
    blind = walls("blind-landing")
    screen = tuple((x, y, 1) for x in (-2, -1, 0) for y in range(62, 68))
    cases.append(Specimen("blind-landing-screen", blind.axis, blind.bucket, blind.pads,
                          ((Obstacle("blind-landing", screen),),)))
    return cases
