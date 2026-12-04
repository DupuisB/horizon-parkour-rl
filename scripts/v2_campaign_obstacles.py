"""Construct obstacle routes and search their collision-sensitive native transitions."""

from contextlib import closing
from itertools import product
from math import floor, hypot

import numpy as np

from generate_training_routes import (
    FALLBACK_GRID, PRIMARY_GRID, best_heading, has_support, run_stage_batch,
    target_yaw_deg, wrap_deg,
)
from horizon_parkour import ParkourBatch, STATE_WIDTH
from overnight_report import json_text


FAMILIES = ("low_ceiling", "wall_wrap", "neo_left", "neo_right", "beam_takeoff", "connected_strange")
TEMPLATE_SLOT = dict(zip(FAMILIES, (0, 1, 2, 2, 3, 4)))
TEMPLATES = {
    "train": ("single-row-overhang", "transverse-fin", "single-post", "straight-beam", "landing-elbow"),
    "dev": ("wide-offset-overhang", "staggered-fin", "post-and-wing", "dogleg-beam", "landing-switch"),
    "final": ("tapered-overhang", "tapered-fin", "hanging-pillar", "landing-to-spur", "landing-crossbar"),
}
LENGTHS = (4, 5, 6, 8, 10, 12)
STONE = "minecraft:stone"
COBBLESTONE = "minecraft:cobblestone"


def point(position):
    return dict(zip("xyz", position))


def cell(position):
    return tuple(position[axis] for axis in "xyz")


def rotate(x, z, quarter_turns):
    return ((x, z), (-z, x), (-x, -z), (z, -x))[quarter_turns]


def construct(split, family, index, rng, *, namespace=None):
    source = TEMPLATES[split][TEMPLATE_SLOT[family]]
    length = LENGTHS[index % len(LENGTHS)]
    challenge_step = index % min(4, length - 1)
    alternate = (split == "train" and index >= 12) or (split == "dev" and index >= 3)
    stages = {challenge_step: family}
    if family == "connected_strange" and (alternate or (split == "final" and index == 1)):
        start = index % min(length - 3, 3)
        order = ("low_ceiling", "connected_strange", "wall_wrap") if split != "dev" else (
            "wall_wrap", "low_ceiling", "connected_strange",
        )
        stages = {start + offset: feature for offset, feature in enumerate(order)}
        source = {"train": "roof-elbow-fin", "dev": "fin-roof-switch", "final": "tapered-ceiling-crossbar-fin"}[split]
    elif alternate:
        source += "-return-runway"
    lift = int(rng.integers(58, 79))
    rotation = int(rng.integers(4))
    side = 1 if family == "neo_left" else -1 if family == "neo_right" else int(rng.choice((-1, 1)))
    x, y, z = 0, 0, 0
    pads = []
    supports = set()
    obstacle = set()
    challenges = []

    for stage in range(length):
        feature = stages.get(stage)
        leads_to_narrow = stages.get(stage + 1, "").startswith("neo_")
        shape = [(0, 0)]
        local_obstacle = set()
        if feature:
            if feature == "low_ceiling":
                shape = [(0, 0), (0, 1)]
                dx, dy, dz = 0, -1, int(rng.choice((2, 3)))
                # A standing hitbox fits. The jump, which starts before the roof, reaches it.
                ceiling = [(x, y + 3, z + step) for step in range(1, 4)]
                if split in ("dev", "final"):
                    ceiling.extend([(x + side, y + 3, z + 2), (x + side, y + 3, z + 3)])
                if split == "final":
                    ceiling.append((x, y + 3, z + 4))
                local_obstacle.update(ceiling)
            elif feature == "wall_wrap":
                shape = [(0, 0), (0, 1)]
                dx, dy, dz = side, -1, 4
                footprint = [(x, z + 3), (x - side, z + 3)]
                if split in ("dev", "final"):
                    footprint.append((x - side, z + 2))
                if split == "final":
                    footprint.append((x - 2 * side, z + 3))
                local_obstacle.update((bx, by, bz) for bx, bz in footprint for by in range(y, y + 4))
            elif feature.startswith("neo_"):
                shape = [(0, 0), (0, 1)]
                dx, dy, dz = 0, -1, int(rng.choice((3, 4)))
                height = range(y, y + 4)
                footprint = [(x, z + 2)]
                if split == "dev":
                    footprint.append((x - side, z + 2))
                if split == "final":
                    local_obstacle.add((x - side, y + 3, z + 2))
                    height = range(y + 1, y + 4)
                local_obstacle.update((bx, by, bz) for bx, bz in footprint for by in height)
            elif feature == "beam_takeoff":
                shape = [(0, step) for step in range(int(rng.choice((3, 4))))]
                if split in ("dev", "final"):
                    shape = [(0, 0), (side, 0), *[(side, step) for step in range(1, 4)]]
                if split == "final":
                    shape.insert(0, (-side, 0))
                dx, dy, dz = 0, int(rng.choice((0, -1))), int(rng.choice((4, 5)))
            else:
                shape = [(0, 0), (0, 1), (side, 1), (side, 2)]
                if split == "dev":
                    shape.extend(((2 * side, 2), (2 * side, 3)))
                if split == "final":
                    shape = [(0, 0), (0, 1), (side, 1), (2 * side, 1), (2 * side, 2)]
                dx, dy, dz = 0, int(rng.choice((0, 1))), int(rng.choice((2, 3)))
        else:
            if not leads_to_narrow and rng.random() < 0.48:
                shape.append((0, 1))
            if not leads_to_narrow and rng.random() < 0.14:
                shape.append((0, 2))
            dx = int(rng.choice((-2, -1, 0, 0, 1, 2)))
            dy = int(rng.choice((-1, 0, 0, 0, 1)))
            dz = int(rng.choice((2, 3)))
            if leads_to_narrow:
                dx, dy = 0, 0
            if alternate and stage == challenge_step + 1 and not leads_to_narrow:
                shape = [(0, 0), (-side, 0), (-side, 1), (-side, 2)]
                dx, dy = -side, 0

        pad = [(x + ox, y, z + oz) for ox, oz in shape]
        pads.append(pad)
        supports.update(pad)
        bx, _, bz = pad[-1]
        x, y, z = bx + dx, y + dy, bz + dz
        if feature:
            obstacle.update(local_obstacle)
            challenges.append({
                "jump": stage + 1, "family": feature, "takeoff_pad": pad,
                "takeoff": pad[-1], "landing": (x, y, z), "side": side,
                "obstacle": sorted(local_obstacle),
            })

    pads.append([(x, y, z)])
    supports.add((x, y, z))
    if supports & obstacle:
        return None
    for support_x, support_y, support_z in supports:
        if any((support_x, support_y + h, support_z) in obstacle for h in (1, 2)):
            return None

    def world(position):
        px, py, pz = position
        wx, wz = rotate(px, pz, rotation)
        return wx, py + lift, wz

    spawn_x, _, spawn_z = world(pads[0][0])
    off_x, off_z = rotate(float(rng.choice((-0.16, 0, 0.16))),
                          float(rng.choice((-0.14, 0, 0.14))), rotation)
    spawn_yaw = wrap_deg(90.0 * rotation + float(rng.choice((-12.0, 0.0, 12.0))))
    if challenge_step == 0 and family.startswith("neo_"):
        sx, sz = rotate(0.15 * side, 0, rotation)
        off_x, off_z = sx, sz
    course = {
        "format_version": 1,
        "id": f"v2-{namespace or split}-{family.replace('_', '-')}-{index + 1:03d}-j{length}",
        "blocks": sorted((
            {"position": point(world(block)), "id": COBBLESTONE if block in obstacle else STONE}
            for block in supports | obstacle
        ), key=lambda block: cell(block["position"])),
        "spawn": {"position": [spawn_x + 0.5 + off_x, lift + 1.0, spawn_z + 0.5 + off_z],
                  "yaw": spawn_yaw, "pitch": 0.0},
        "goal": {key: point(world(pads[-1][0])) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(world(pad[0])) for pad in pads[1:-1]]},
    }
    for challenge in challenges:
        challenge["side_axis"] = list(rotate(side, 0, rotation))
        challenge["forward_axis"] = list(rotate(0, 1, rotation))
        for name in ("takeoff_pad", "obstacle"):
            challenge[name] = [list(world(block)) for block in challenge[name]]
        for name in ("takeoff", "landing"):
            challenge[name] = list(world(challenge[name]))
    challenge = next(challenge for challenge in challenges if challenge["family"] == family).copy()
    if len(challenges) > 1:
        challenge["sequence"] = challenges
    return course, [[world(block) for block in pad] for pad in pads], source, length, challenge


def construct_reserved_ordinary(split, index, rng, *, namespace=None):
    """Sample ordinary routes from the ordered development and final grammars."""
    lengths = (5, 7, 9, 11, 12, 13)
    length = lengths[index % len(lengths)]
    climb = index % 2 == 0
    if split == "dev":
        source = "ordinary-alternating-terraces" if climb else "ordinary-interior-slalom"
    else:
        source = "ordinary-broken-ridge" if climb else "ordinary-sweeping-ramp"
    x, y, z = 0, int(rng.integers(59, 76)), 0
    rotation = int(rng.integers(4))
    sign = int(rng.choice((-1, 1)))
    pads = []
    terrace_offset = int(rng.integers(4)) if split == "dev" and index >= 6 else 0
    for stage in range(length):
        pad = [(x, y, z)]
        if (climb and stage % 3 == 1) or (not climb and rng.random() < 0.37):
            pad.append((x, y, z + 1))
        if not climb and stage % 4 == 2:
            pad.append((x + sign, y, pad[-1][2]))
        pads.append(pad)
        x, y, z = pad[-1]
        if split == "dev":
            phase = (stage + terrace_offset) % 4
            x += sign * ((-2, 0, 2, 0)[phase] if climb else (-2, 1, 2, -1)[phase])
            y += (1, 0, -1, 0)[phase] if climb else int(rng.choice((-1, 0, 1)))
            z += (2, 3)[phase % 2] if climb else int(rng.choice((2, 3)))
        else:
            x += (sign * (2 if stage % 2 else -1) if climb else sign * int(rng.choice((0, 1, 2))))
            y += int(rng.choice((0, 0, 1))) * (1 if climb else -1)
            z += int(rng.choice((2, 3)))
    pads.append([(x, y, z)])

    world_pads = []
    for pad in pads:
        world_pad = []
        for px, py, pz in pad:
            wx, wz = rotate(px, pz, rotation)
            world_pad.append((wx, py, wz))
        world_pads.append(world_pad)
    sx, sy, sz = world_pads[0][0]
    spawn_yaw = wrap_deg(90.0 * rotation + float(rng.choice((-33, -12, 15, 42))))
    ordinal = index + (27 if split == "dev" else 1)
    course = {
        "format_version": 1, "id": f"v2-{namespace or split}-ordinary-{ordinal:03d}-j{length}",
        "spawn": {"position": [sx + 0.5, sy + 1.0, sz + 0.5], "yaw": spawn_yaw, "pitch": 0.0},
        "blocks": [{"position": point(block), "id": STONE if i % 3 else COBBLESTONE}
                   for i, pad in enumerate(world_pads) for block in pad],
        "goal": {key: point(world_pads[-1][0]) for key in ("min", "max")},
        "route": {"version": 1, "targets": [point(pad[0]) for pad in world_pads[1:-1]]},
    }
    course["blocks"].sort(key=lambda block: cell(block["position"]))
    return course, world_pads, source, length, None


def from_course(course):
    blocks = {cell(block["position"]) for block in course["blocks"]}
    fall_y = min(block[1] for block in blocks) - 4.0
    return json_text(course), blocks, fall_y


def turn_steps(course_text, blocks, fall_y, prefix, challenge, resources, *, limit=6):
    """Search curved jumps with a nearby air waypoint around the wall's exposed end."""
    end_x, end_y, end_z = challenge["landing"]
    end_x, end_z = end_x + 0.5, end_z + 0.5
    take_x, take_y, take_z = challenge["takeoff"]
    take_x, take_z = take_x + 0.5, take_z + 0.5
    side_x, side_z = challenge["side_axis"]
    forward_x, forward_z = challenge["forward_axis"]
    pad = {tuple(block) for block in challenge["takeoff_pad"]}
    configs = list(product((0, 2, 4), (1, 3, 5, 7), (0.7, 1.0, 1.25), (0.3, 0.8, 1.3), (3, 5, 7)))
    size = len(configs)
    neutral = np.array([0, 0, 0, 0, 0, 3], dtype=np.int64)
    with closing(ParkourBatch(
        [course_text] * size, resources=resources, max_ticks=600, fall_below_y=fall_y,
        track_position=True, track_movement=True,
    )) as batch:
        obs, info = batch.reset(seeds=[42] * size)
        active = info["status"] == "running"
        for act in prefix:
            obs, _, term, trunc, info = batch.step(np.tile(act, (size, 1)), active=active)
            active &= ~(term | trunc)

        actions = [[] for _ in configs]
        jumped_at = np.full(size, -1)
        ran = np.zeros(size, dtype=int)
        landed = []
        for tick in range(42):
            if not active.any():
                break
            proposed = np.tile(neutral, (size, 1))
            for slot in np.flatnonzero(active):
                brake, run, lateral, ahead, bend = configs[slot]
                x, _, z = info["position"][slot]
                yaw = float(info["yaw"][slot])
                wx = take_x + side_x * lateral + forward_x * ahead
                wz = take_z + side_z * lateral + forward_z * ahead
                flight = jumped_at[slot] >= 0
                if flight:
                    if tick - jumped_at[slot] >= bend:
                        wx, wz = end_x, end_z
                    heading = best_heading(yaw, target_yaw_deg(x, z, wx, wz))
                    proposed[slot] = [1, 0, 0, 1, 0, heading]
                else:
                    forward_offset = (x - take_x) * forward_x + (z - take_z) * forward_z
                    on_last = has_support(x, z, {(int(floor(take_x)), take_y, int(floor(take_z)))}, take_y)
                    if not on_last and forward_offset < -0.45:
                        wx, wz = take_x, take_z
                    desired = target_yaw_deg(x, z, wx, wz)
                    heading = best_heading(yaw, desired)
                    if tick < brake or abs(wrap_deg(desired - yaw)) > 13 or not obs[slot, 3]:
                        proposed[slot] = [0, 0, 0, 0, int(tick < brake), heading]
                    elif on_last and info["jump_ready"][slot] and (
                        ran[slot] >= run or not has_support(
                            x + info["velocity"][slot][0] * 1.9,
                            z + info["velocity"][slot][2] * 1.9, pad, take_y,
                        )
                    ):
                        proposed[slot] = [1, 0, 1, 1, 0, heading]
                    else:
                        proposed[slot] = [1, 0, 0, 1, 0, heading]
                        ran[slot] += int(on_last)
                actions[slot].append(proposed[slot].tolist())

            obs, _, term, trunc, info = batch.step(proposed, active=active)
            for slot in np.flatnonzero(active):
                if info["jumped"][slot]:
                    jumped_at[slot] = tick
                contact = info["landed_on"][slot]
                if contact == tuple(challenge["landing"]) and jumped_at[slot] >= 0:
                    px, _, pz = info["position"][slot]
                    landed.append((hypot(px - end_x, pz - end_z), actions[slot]))
                    active[slot] = False
                elif jumped_at[slot] >= 0 and (contact is not None or obs[slot, 3]):
                    active[slot] = False
            active &= ~(term | trunc)
        chosen = sorted(landed, key=lambda row: (row[0], len(row[1])))
        return [actions for _, actions in chosen[:limit]]


def neo_steps(course_text, fall_y, prefix, challenge, resources, *, limit=6):
    """Use lateral key reversals to wrap a post and return to the original lane."""
    tx, _, tz = challenge["takeoff"]
    lx, _, lz = challenge["landing"]
    sx, sz = challenge["side_axis"]
    fx, fz = challenge["forward_axis"]
    forward_yaw = target_yaw_deg(0, 0, fx, fz)
    out_key = 1 if challenge["side"] > 0 else 2
    in_key = 3 - out_key
    configs = np.array(list(product(
        (0, 3), (-0.75, -0.53, -0.33, -0.13, 0.08), (0.30, 0.46, 0.62, 0.74),
        (0, 2, 4), (0.0, 14.0, 28.0), (0, 1),
    )))
    size = len(configs)
    brake, begin, edge, delay, bend, launch_out = configs.T
    with closing(ParkourBatch(
        [course_text] * size, resources=resources, max_ticks=600, fall_below_y=fall_y,
        track_position=True, track_movement=True,
    )) as batch:
        obs, info = batch.reset(seeds=[42] * size)
        active = info["status"] == "running"
        for act in prefix:
            obs, _, term, trunc, info = batch.step(np.tile(act, (size, 1)), active=active)
            active &= ~(term | trunc)

        history = []
        jumped_at = np.full(size, -1)
        landed = []
        for tick in range(45):
            if not active.any():
                break
            x, _, z = info["position"].T
            progress = (x - tx - 0.5) * fx + (z - tz - 0.5) * fz
            lateral = (x - tx - 0.5) * sx + (z - tz - 0.5) * sz
            flight = jumped_at >= 0
            return_inward = flight & (tick - jumped_at >= delay)
            desired = forward_yaw + challenge["side"] * np.where(return_inward, bend, 0.0)
            difference = (desired - info["yaw"] + 180.0) % 360.0 - 180.0
            heading = np.argmin(np.abs(difference[:, None] - np.array([-15, -6, -2, 0, 2, 6, 15])), axis=1)
            ready = (tick >= brake) & (np.abs(difference) <= 12)
            edging_out = progress >= begin
            jumping = ready & ~flight & edging_out & (lateral >= edge) & info["jump_ready"]
            # Stop steering further into the center once the player's feet overlap the landing lane.
            air_key = np.where(return_inward, np.where(lateral > 0.1, in_key, 0), out_key)
            ground_key = np.where(edging_out & (~jumping | (launch_out == 1)), out_key, 0)
            longitudinal = flight | ready
            proposed = np.column_stack((longitudinal, np.where(flight, air_key, ground_key * ready),
                                        jumping, longitudinal, ~flight & (tick < brake), heading))
            history.append(proposed)
            obs, _, term, trunc, info = batch.step(proposed, active=active)
            mark = active & info["jumped"]
            jumped_at[mark] = tick
            for slot in np.flatnonzero(active & (jumped_at >= 0)):
                contact = info["landed_on"][slot]
                if contact == tuple(challenge["landing"]):
                    px, _, pz = info["position"][slot]
                    landed.append((hypot(px - lx - 0.5, pz - lz - 0.5), tick, slot))
                    active[slot] = False
                elif contact is not None or obs[slot, 3]:
                    active[slot] = False
            active &= ~(term | trunc)
        return [[action[slot].tolist() for action in history[:tick + 1]]
                for _, tick, slot in sorted(landed)[:limit]]


def search_stage(raw, blocks, cutoff, prefix, pad, target, is_goal, center, feature, resources, *, limit=None):
    family = feature["family"] if feature else None
    if family in ("neo_left", "neo_right"):
        return neo_steps(raw, cutoff, prefix, feature, resources, limit=limit or 6)
    if family == "wall_wrap":
        return turn_steps(raw, blocks, cutoff, prefix, feature, resources, limit=limit or 6)
    for grid in (PRIMARY_GRID, FALLBACK_GRID):
        found = run_stage_batch(raw, blocks, prefix, pad, target, is_goal, center, cutoff, grid, resources,
                                min_jump_velocity=-np.inf if family == "low_ceiling" else 0.30)
        if found:
            ranked = sorted(found, key=lambda row: (row[0], row[1]))
            return [row[2] for row in ranked[:limit or 4]]
    return []


def solve(course, waypoints, challenge, resources, *, prefix=None, start_stage=1):
    """Replay each prefix in native state before constructing the next jump."""
    raw, blocks, fall_y = from_course(course)
    targets = [cell(target) for target in course["route"]["targets"]]
    goal = cell(course["goal"]["min"])
    center = (goal[0] + 0.5, goal[1], goal[2] + 0.5)
    features = {} if challenge is None else {entry["jump"]: entry for entry in challenge.get("sequence", [challenge])}
    all_targets = [*targets, goal]
    prefixes = [[] if prefix is None else prefix]
    for stage, target in enumerate(all_targets[start_stage - 1:], start_stage):
        feature = features.get(stage)
        next_prefixes = []
        for prefix in prefixes:
            candidates = search_stage(raw, blocks, fall_y, prefix, waypoints[stage - 1], target,
                                      stage > len(targets), center, feature, resources)
            for segment in candidates:
                steps = prefix + segment
                if steps not in next_prefixes:
                    next_prefixes.append(steps)
            if len(next_prefixes) >= 4:
                break
        if not next_prefixes:
            return None
        prefixes = next_prefixes[:4]
    return prefixes[0]


def matching_arrival(definitions, prefix, cutoff, resources):
    """Check that removing the wall leaves the complete approach history intact."""
    with closing(ParkourBatch(definitions, resources=resources, max_ticks=600, fall_below_y=cutoff,
                              track_position=True, track_movement=True)) as batch:
        obs, info = batch.reset(seeds=[42, 42])
        for action in (None, *prefix):
            if action is not None:
                obs, _, _, _, info = batch.step([action, action])
            if (not (info["status"] == "running").all()
                    or not np.array_equal(obs[0, :STATE_WIDTH], obs[1, :STATE_WIDTH])
                    or any(not np.array_equal(info[key][0], info[key][1])
                           for key in ("position", "velocity", "yaw", "jumped", "landed_on"))):
                return False
    return True


def verify_challenge(course, challenge, trace, jumps, actions, resources):
    """Return the native event or traversal that substantiates the obstacle label."""
    family = challenge["family"]
    jump_index = challenge["jump"] - 1
    jump = jumps[jump_index]
    start = jumps[jump_index - 1]["landing_tick"] if jump_index else 0
    takeoff, land = jump["takeoff_tick"], jump["landing_tick"]
    if start >= takeoff or jump["landing"] != challenge["landing"] or jump["takeoff"] != challenge["takeoff"]:
        raise ValueError(f"{family} was bypassed")
    frames = trace["frames"]
    air = frames[takeoff:land]

    if family == "low_ceiling":
        for frame in air:
            x, y, z = frame["position"]
            clipped = any(
                abs(y + 1.8 - by) < 1e-6 and bx - 0.3 < x < bx + 1.3 and bz - 0.3 < z < bz + 1.3
                for bx, by, bz in challenge["obstacle"]
            )
            if clipped and abs(frame["velocity"][1] + 0.0784) < 1e-6:
                return {"head_contact_tick": frame["tick"], "feet_y": y}
        raise ValueError("head did not contact the low ceiling")

    pad = challenge["takeoff_pad"]
    if family in ("beam_takeoff", "connected_strange"):
        grounded = [tuple(floor(axis) for axis in frame["position"]) for frame in frames[start:takeoff]
                    if frame["grounded"]]
        visited = [block for block in pad if (block[0], block[1] + 1, block[2]) in grounded]
        if len(visited) < 3 or pad[-1] not in visited:
            raise ValueError(f"native approach bypassed the {family} approach cells")
        if family == "beam_takeoff" and jump["gap"][0] < 3:
            raise ValueError("beam takeoff did not cross a three-row gap")
        return {"visited_supports": visited, "takeoff_tick": takeoff, "landing_tick": land}

    tx, _, tz = challenge["takeoff"]
    sx, sz = challenge["side_axis"]
    fx, fz = challenge["forward_axis"]
    wall_front = max((bx - tx) * fx + (bz - tz) * fz for bx, _, bz in challenge["obstacle"])
    crossings = []
    for frame in air:
        x, _, z = frame["position"]
        relative_x, relative_z = x - tx - 0.5, z - tz - 0.5
        ahead = relative_x * fx + relative_z * fz
        along_side = relative_x * sx + relative_z * sz
        # 0.5 is half a block and 0.3 is the standing player's half-width.
        if abs(ahead - wall_front) < 0.5 and along_side >= 0.8 - 1e-6:
            crossings.append(frame["tick"])
    if not crossings:
        raise ValueError(f"native trajectory did not clear the {family} on its annotated side")

    raw, blocks, fall_y = from_course(course)
    target = tuple(challenge["landing"])
    center = (target[0] + 0.5, target[1], target[2] + 0.5)
    waypoints = list(map(tuple, pad))
    blocked = set(map(tuple, challenge["obstacle"]))
    opened_course = {**course, "blocks": [entry for entry in course["blocks"] if cell(entry["position"]) not in blocked]}
    opened_raw, opened_blocks, _ = from_course(opened_course)
    direct = actions[:start]
    if not matching_arrival([raw, opened_raw], direct, fall_y, resources):
        raise ValueError(f"removing the {family} changed the arrival during the control prefix")
    # Test the target-seeking parameter grids under both obstacle conditions.
    for grid in (PRIMARY_GRID, FALLBACK_GRID):
        if run_stage_batch(raw, blocks, direct, waypoints, target, False, center, fall_y, grid, resources):
            raise ValueError(f"a direct controller bypassed the {family}")
    if not any(run_stage_batch(opened_raw, opened_blocks, direct, waypoints, target, False,
                               center, fall_y, grid, resources) for grid in (PRIMARY_GRID, FALLBACK_GRID)):
        raise ValueError(f"the direct control also missed without the {family}")
    return {"wall_clearance_ticks": crossings, "direct_blocked": True, "direct_open": True}
