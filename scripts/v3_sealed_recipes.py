"""Reserved route recipes. Only the release command instantiates these courses."""

from dataclasses import dataclass

from generate_training_routes import wrap_deg
from v2_campaign_obstacles import COBBLESTONE, STONE, cell, point, rotate


@dataclass(frozen=True)
class Recipe:
    name: str
    length: int
    stages: tuple = ()


NEO_RECIPES = (
    ("neo-wing-entry", 6, 0), ("neo-tongue-entry", 8, 2),
    ("neo-staggered-post", 9, 3), ("neo-crowned-return", 11, 5),
)

RECIPES = {
    "ordinary": (
        Recipe("stepped-zigzag", 6), Recipe("descending-switches", 8),
        Recipe("rising-offsets", 11), Recipe("asymmetric-sweep", 14),
    ),
    "beam_takeoff": (
        Recipe("beam-roofed-neck", 6, ((0, "beam_takeoff"),)),
        Recipe("beam-forked-runup", 8, ((2, "beam_takeoff"),)),
        Recipe("beam-side-canopy", 10, ((3, "beam_takeoff"),)),
        Recipe("beam-offset-runway", 12, ((6, "beam_takeoff"),)),
    ),
    **{family: tuple(Recipe(name, length, ((stage, family),)) for name, length, stage in NEO_RECIPES)
       for family in ("neo_left", "neo_right")},
    "wall_wrap": (
        Recipe("wall-opening-pincer", 6, ((0, "wall_wrap"),)),
        Recipe("wall-opening-blind-fin", 8, ((0, "wall_wrap"),)),
        Recipe("wall-return-fin", 9, ((2, "wall_wrap"),)),
        Recipe("wall-winged-crosscut", 11, ((4, "wall_wrap"),)),
    ),
    "low_ceiling": (
        Recipe("roof-common-wall", 6, ((0, "low_ceiling"), (3, "low_ceiling"))),
        Recipe("roof-alternating-eaves", 8, ((1, "low_ceiling"), (5, "low_ceiling"))),
        Recipe("roof-stepped-lintel", 9, ((0, "low_ceiling"), (2, "low_ceiling"))),
        Recipe("roof-staggered-bays", 10, ((2, "low_ceiling"), (6, "low_ceiling"))),
    ),
    "connected_strange": (
        Recipe("connected-shallow-dogleg", 6, ((0, "connected_strange"), (1, "low_ceiling"))),
        Recipe("connected-roof-fin-shelf", 8, ((1, "low_ceiling"), (2, "wall_wrap"), (3, "connected_strange"))),
        Recipe("connected-shelf-beam-spiral", 10, ((2, "connected_strange"), (3, "beam_takeoff"),
                                                 (5, "connected_strange"))),
        Recipe("connected-fin-shelf-lintel", 12, ((3, "wall_wrap"), (4, "connected_strange"),
                                                  (5, "low_ceiling"))),
    ),
}


def ordinary_stage(stage, variant, near_neo, sign, rng):
    pattern = ((-1, 0, 2, 0), (2, 0, -2, -1), (-1, 2, 1, -2), (1, -2, 0, 2))[variant]
    phase = stage % len(pattern)
    pad = [(0, 0)]
    if stage % 3 != 0 and rng.random() < .52:
        pad.append((0, 1))
    if variant % 2 and len(pad) > 1 and rng.random() < .35:
        pad.append((sign, 1))
    dx = pattern[phase] * sign
    # Vary both the approach trajectory and steering needed at each landing.
    if rng.random() < .34:
        dx = int(rng.choice((-1, 0, 1)))
    dy = int(rng.choice((-1, 0, 0, 1)))
    dz = int(rng.choice((2, 3)))
    if dy > 0 and abs(dx) > 1:
        dz = 2
    if near_neo and rng.random() < .6:
        dx, dy = 0, 0
    return pad, (dx, dy, dz), set(), ()


def obstacle_stage(feature, variant, side, rng):
    pad = [(0, 0), (0, 1)]
    obstacle = set()
    branches = ()
    if feature == "low_ceiling":
        # The lintel starts over the runway and must clip a native jump.
        reach = int(rng.choice((2, 3)))
        obstacle.update((0, 3, step) for step in range(1, 4 + int(variant == 2)))
        eave = ((side, 1), (-side, 2), (side, 3), (-side, 1))[variant]
        obstacle.add((eave[0], 3, eave[1]))
        if variant % 2 == 0:
            obstacle.add((eave[0], 3, eave[1] + 1))
        delta = (0, -1, reach)
    elif feature == "wall_wrap":
        footprint = ((0, 3), (-side, 3), (-side, 2))
        obstacle.update((x, y, z) for x, z in footprint for y in range(4))
        cap_x, cap_z = ((-2 * side, 2), (-side, 1), (-2 * side, 3), (-side, 4))[variant]
        # A near-wall step changes the approach before the target-facing wrap.
        obstacle.update((cap_x, y, cap_z) for y in (2, 3))
        delta = (side, -1, 4)
    elif feature.startswith("neo_"):
        obstacle.update((0, y, 2) for y in range(int(variant >= 2), 4))
        wings = ((-side, 2, 2), (-side, 3, 1), (-side, 3, 2), (0, 4, 2))
        obstacle.add(wings[variant])
        if variant == 3:
            obstacle.add((-side, 4, 2))
        if variant in (0, 2):
            # Give incoming trajectories an asymmetric approach at the end of the prior jump.
            branches = ((-side, 0),)
        delta = (0, -1, int(rng.choice((3, 4))))
    elif feature == "beam_takeoff":
        pad = [(0, 0), (0, 1), (0, 2), (0, 3)]
        if variant == 0:
            branches = ((-side, 0),)
            obstacle.update(((0, 3, 0), (0, 3, 1)))
        elif variant == 1:
            branches = ((-side, 0), (side, 0))
            obstacle.add((0, 3, 1))
        elif variant == 2:
            obstacle.update(((0, 3, 1), (-side, 3, 1), (-side, 3, 2)))
        else:
            pad.append((0, 4))
            obstacle.update(((0, 3, 0), (0, 3, 1), (0, 3, 2)))
        delta = (int(rng.choice((0, 0, side))), int(rng.choice((0, -1))), 4)
    else:
        if variant % 2:
            pad.extend(((side, 1), (side, 2), (2 * side, 2)))
        else:
            pad.extend(((side, 1), (side, 2), (side, 3)))
        if variant >= 2:
            obstacle.add((0, 3, 1))
        delta = (0, int(rng.choice((0, 1))), 2)
    return pad, delta, obstacle, branches


def construct(family, index, rng, source_prefix):
    """Create one reserved source geometry and its native challenge annotations."""
    recipe = RECIPES[family][index]
    features = dict(recipe.stages)
    direction = 1 if family == "neo_left" else -1 if family == "neo_right" else int(rng.choice((-1, 1)))
    lift = int(rng.integers(59, 78))
    rotation = int(rng.integers(4))
    x, y, z = 0, 0, 0
    pads, challenges = [], []
    supports, obstacles = set(), set()
    for stage in range(recipe.length):
        feature = features.get(stage)
        side = direction if feature and feature.startswith("neo_") else direction * (-1 if stage % 2 else 1)
        if feature:
            shape, delta, obstacle, branches = obstacle_stage(feature, index, side, rng)
        else:
            shape, delta, obstacle, branches = ordinary_stage(
                stage, index, features.get(stage + 1, "").startswith("neo_"), direction, rng,
            )
        pad = [(x + offset_x, y, z + offset_z) for offset_x, offset_z in shape]
        supports.update((x + offset_x, y, z + offset_z) for offset_x, offset_z in branches)
        obstacle = {(x + ox, y + oy, z + oz) for ox, oy, oz in obstacle}
        takeoff = pad[-1]
        x, y, z = (position + offset for position, offset in zip(takeoff, delta))
        pads.append(pad)
        supports.update(pad)
        obstacles.update(obstacle)
        if feature:
            challenges.append({"jump": stage + 1, "family": feature, "side": side,
                               "takeoff_pad": pad, "takeoff": takeoff, "landing": (x, y, z),
                               "obstacle": sorted(obstacle)})
    pads.append([(x, y, z)])
    supports.add((x, y, z))
    forbidden = {(sx, sy + height, sz) for sx, sy, sz in supports for height in (0, 1, 2)}
    if forbidden & obstacles:
        return None

    def world(position):
        x, y, z = position
        x, z = rotate(x, z, rotation)
        return x, y + lift, z

    spawn_x, spawn_y, spawn_z = world(pads[0][0])
    off_x = 0.15 * direction if features.get(0, "").startswith("neo_") else float(rng.choice((-.18, 0., .18)))
    off_x, off_z = rotate(off_x, float(rng.choice((-.18, 0., .18))), rotation)
    goal = point(world(pads[-1][0]))
    course = {"format_version": 1, "id": f"v3-sealed-{family.replace('_', '-')}-{index + 1:02d}-j{recipe.length}",
              "spawn": {"position": [spawn_x + .5 + off_x, spawn_y + 1., spawn_z + .5 + off_z],
                        "yaw": wrap_deg(90. * rotation + float(rng.choice((-24, -12, 0, 12, 24)))), "pitch": 0.},
              "blocks": sorted(({"position": point(world(block)), "id": COBBLESTONE if block in obstacles else STONE}
                                for block in supports | obstacles), key=lambda block: cell(block["position"])),
              "goal": {"min": goal, "max": goal},
              "route": {"version": 1, "targets": [point(world(pad[0])) for pad in pads[1:-1]]}}
    for entry in challenges:
        entry["side_axis"] = list(rotate(entry["side"], 0, rotation))
        entry["forward_axis"] = list(rotate(0, 1, rotation))
        for key in ("takeoff_pad", "obstacle"):
            entry[key] = [list(world(block)) for block in entry[key]]
        for key in ("takeoff", "landing"):
            entry[key] = list(world(entry[key]))
    challenge = None
    if challenges:
        challenge = next(entry for entry in challenges if entry["family"] == family).copy()
        if len(challenges) > 1:
            challenge["sequence"] = challenges
    return course, [[world(block) for block in pad] for pad in pads], source_prefix + recipe.name, recipe.length, challenge
