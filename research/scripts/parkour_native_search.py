"""Deterministic Action v7 search and movement receipts using Horizon's native tick."""

from contextlib import closing
from dataclasses import dataclass
from itertools import product
import json
from math import floor
from random import Random

import numpy as np

from generate_training_routes import TURNS
from horizon_parkour import ParkourBatch
from parkour_probe_cases import Action, Cell, Obstacle, xyz
from v2_campaign_obstacles import neo_steps, turn_steps


WORLD_SEED = 42
NEUTRAL = [0, 0, 0, 0, 0, 3]


@dataclass(frozen=True)
class Frame:
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    grounded: bool
    jumped: bool
    landed: Cell | None
    status: str


def make_batch(course: dict, count: int, resources) -> ParkourBatch:
    return ParkourBatch([json.dumps(course)] * count, resources=resources, max_ticks=600,
                        fall_below_y=min(b["position"]["y"] for b in course["blocks"]) - 4,
                        track_position=True, track_movement=True)


def replay(course: dict, actions: list[Action], resources) -> list[Frame]:
    """Start from the serialized spawn and retain native inputs and contacts one tick at a time."""
    with closing(make_batch(course, 1, resources)) as batch:
        obs, info = batch.reset(seed=WORLD_SEED)
        frames = []
        for action in (None, *actions):
            if action is not None:
                if frames[-1].status != "running":
                    break
                obs, _, _, _, info = batch.step([action])
            frames.append(Frame(tuple(info["position"][0]), tuple(info["velocity"][0]), bool(obs[0, 3]),
                                bool(info["jumped"][0]), info["landed_on"][0], str(info["status"][0])))
    return frames


def supports(position: np.ndarray, cells: tuple[Cell, ...]) -> np.ndarray:
    """Horizontal overlap with the standing player's 0.6-wide footprint."""
    x, z = position[:, 0], position[:, 2]
    hit = np.zeros(len(position), dtype=bool)
    for bx, _, bz in cells:
        hit |= (bx - 0.3 < x) & (x < bx + 1.3) & (bz - 0.3 < z) & (z < bz + 1.3)
    return hit


def roof_hit(frame: Frame, cells: tuple[Cell, ...]) -> bool:
    x, y, z = frame.position
    return abs(frame.velocity[1] + 0.0784) < 2e-6 and any(
        abs(y + 1.8 - by) < 2e-6 and bx - 0.3 < x < bx + 1.3 and bz - 0.3 < z < bz + 1.3
        for bx, by, bz in cells
    )


def search_direct(course: dict, pad: tuple[Cell, ...], target: Cell, prefix: list[Action], resources,
                  *, fast: bool, obstacles: tuple[Obstacle, ...] = (), walkoff: bool = False,
                  tuck: bool = False, limit: int = 10, hard: bool = False) -> list[list[Action]]:
    """Sweep launch timing, braking and air control. Keep varied arrivals for the next hop."""
    braking = (0, 2, 5) if prefix else (0,)
    if any(o.kind == "back-walled-pad" for o in obstacles):
        braking = (0, 3, 6, 9)
    timing = (0, 1, 2, 3, 4, 6, 9, 12)
    air_modes = (0, 1, 2) if fast else (0, 1, 2, 3)
    biases = (0,) if fast else (0, -8, 8)
    distance_from_lip = np.linalg.norm(np.array(target)[[0, 2]] - np.array(pad[-1])[[0, 2]])
    edge_factors = (0.72, 0.0, 1.35) if not fast and distance_from_lip >= 4.5 else (0.72,)
    if hard:
        timing = (*range(8), 10, 12)
        edge_factors = (0.0, 0.4, 0.72, 1.0, 1.35) if not fast else (0.0, 0.72)
    corners = (0.0, 0.40, 0.49) if hard and distance_from_lip >= 4.5 else (0.0,)
    configs = list(product(braking, timing, air_modes, biases, (1, 0) if not fast else (1,), edge_factors, corners))
    brake, run, air, bias, sprint, edge_factor, corner = np.array(configs).T
    size = len(configs)
    goal = np.array(target, dtype=float) + (0.5, 1.0, 0.5)
    goal_aim = goal - corner[:, None] * np.sign((np.array(target) - pad[-1]) * (1, 0, 1))
    # A 2x2 pad has an extra lateral row. Its run-up follows the edge facing the target.
    navigation = (pad[0], pad[-1]) if hard or len(pad) >= 5 or (len(pad) == 4 and all(
        abs(p[0] - pad[0][0]) + abs(p[2] - pad[0][2]) <= 2 for p in pad
    )) else pad
    if len(pad) == 1:
        navigation = pad
    waypoints = np.array(navigation, dtype=float) + (0.5, 1.0, 0.5)
    waypoint = np.zeros(size, dtype=int)
    ran = np.zeros(size, dtype=int)
    jumped = np.zeros(size, dtype=bool)
    airborne = np.zeros(size, dtype=bool)
    was_grounded = np.zeros(size, dtype=bool)
    previous_lip = np.zeros(size, dtype=bool)
    hit_roof = np.zeros(size, dtype=bool)
    roofs = tuple(p for o in obstacles if o.kind.startswith(("2bc", "3bc")) for p in o.cells)
    door = next((o for o in obstacles if o.kind == "doorway-diagonal"), None)
    aperture = None
    if door is not None:
        columns = [x for x, _, _ in door.cells]
        aperture = np.array([(min(columns) + max(columns)) / 2 + 0.5, goal[1], door.cells[0][2] + 1.0])
    actions = []
    found = []
    with closing(make_batch(course, size, resources)) as batch:
        obs, info = batch.reset(seeds=[WORLD_SEED] * size)
        active = info["status"] == "running"
        for action in prefix:
            obs, _, term, trunc, info = batch.step(np.tile(action, (size, 1)), active=active)
            active &= ~(term | trunc)
        for tick in range(52):
            if not active.any():
                break
            position = info["position"]
            velocity = info["velocity"]
            grounded = obs[:, 3].astype(bool)
            airborne |= was_grounded & ~grounded
            was_grounded |= grounded
            delta_pad = position - waypoints[waypoint]
            waypoint += (waypoint < len(navigation) - 1) & (np.hypot(delta_pad[:, 0], delta_pad[:, 2]) < 0.63)
            overlap_lip = supports(position, (pad[-1],)) & (waypoint == len(navigation) - 1)
            on_lip = overlap_lip | (previous_lip & grounded)
            previous_lip = overlap_lip
            target_now = on_lip | airborne | (len(navigation) == 1)
            aim = np.where(target_now[:, None], goal_aim, waypoints[waypoint])
            if tuck:
                aim[:, 2] = np.where(target_now, waypoints[-1, 2] + 3, aim[:, 2])
            if aperture is not None:
                approaching = target_now & (position[:, 2] < aperture[2] - 0.35)
                aim[approaching] = aperture
            delta = aim - position
            distance = np.hypot(delta[:, 0], delta[:, 2])
            desired = np.degrees(np.arctan2(-delta[:, 0], delta[:, 2])) + bias * ~airborne * target_now
            yaw_error = (desired - info["yaw"] + 180.0) % 360.0 - 180.0
            turn = np.argmin(np.abs(TURNS - yaw_error[:, None]), axis=1)
            facing = np.abs(yaw_error) <= 13
            braking_now = (tick < brake) & ~airborne
            forward = (airborne | facing) & ~braking_now
            coast = airborne & (air > 0) & (distance < 0.50 + 0.20 * (air == 2))
            reverse = airborne & (air == 3) & (distance < 0.45) & facing
            back = braking_now & ((brake == 2) | (not prefix))
            predicted = position + velocity * edge_factor[:, None]
            near_edge = ~supports(predicted, pad)
            launch = on_lip & forward & ~airborne & info["jump_ready"] & ((ran >= run) | near_edge) & (not walkoff)
            ran += on_lip & forward & ~airborne
            move = np.where(back | reverse | (airborne & tuck), 2, forward & ~coast)
            action = np.column_stack((move, np.zeros(size, dtype=int), launch, (move == 1) & (sprint == 1),
                                      braking_now & ~back, turn))
            actions.append(action)
            obs, _, term, trunc, info = batch.step(action, active=active)
            jumped |= info["jumped"]
            for bx, by, bz in roofs:
                x, y, z = info["position"].T
                hit_roof |= (np.abs(y + 1.8 - by) < 2e-6) & (np.abs(info["velocity"][:, 1] + 0.0784) < 2e-6) & (
                    bx - 0.3 < x) & (x < bx + 1.3) & (bz - 0.3 < z) & (z < bz + 1.3)
            for slot in np.flatnonzero(active):
                contact = info["landed_on"][slot]
                if contact == target and (jumped[slot] or walkoff) and (not roofs or hit_roof[slot]):
                    p = info["position"][slot]
                    found.append((slot, tick + 1, float(np.linalg.norm(p - goal)), p.copy(), info["velocity"][slot].copy()))
                if contact is not None and (contact not in pad or airborne[slot]):
                    active[slot] = False
            active &= ~(term | trunc)
    # Keep distinct arrival states so chained searches can try both carried speed and braking.
    unique = {}
    for slot, ticks, distance, p, v in sorted(found, key=lambda row: (row[2], row[1])):
        key = tuple(np.round(np.concatenate((p, v * 3)), 1))
        if key not in unique:
            unique[key] = [action[slot].tolist() for action in actions[:ticks]]
    return list(unique.values())[:limit]


def search_stage(course: dict, pad: tuple[Cell, ...], target: Cell, prefix: list[Action], resources,
                 *, fast: bool, obstacles: tuple[Obstacle, ...] = (), walkoff: bool = False,
                 hard: bool = False) -> list[list[Action]]:
    wrap = next((o for o in obstacles if o.kind.startswith("neo-") or o.kind == "blind-landing"), None)
    if wrap is None:
        candidates = search_direct(course, pad, target, prefix, resources, fast=fast, obstacles=obstacles,
                                   walkoff=walkoff, tuck=walkoff, hard=hard)
        if hard and not obstacles and not walkoff and abs(target[0] - pad[-1][0]) and abs(target[2] - pad[-1][2]):
            straight = search_sprint_line(course, pad[-1], target, prefix, resources)
            candidates = straight + candidates
        return candidates
    if "-aligned-dy" in wrap.kind:
        return search_aligned_wrap(course, pad, target, prefix, wrap, resources, fast=fast)
    # The existing V2 controllers are independent candidate producers. Their output is replayed below.
    takeoff = pad[-1]
    if len(pad) > 1:
        previous = pad[-2]
        forward = (takeoff[0] - previous[0], takeoff[2] - previous[2])
    else:
        deltas = (target[0] - takeoff[0], target[2] - takeoff[2])
        forward = (int(np.sign(deltas[0])), 0) if abs(deltas[0]) > abs(deltas[1]) else (0, int(np.sign(deltas[1])))
    side = (forward[1] * wrap.side, -forward[0] * wrap.side)
    challenge = {"takeoff": takeoff, "landing": target, "takeoff_pad": pad, "side": wrap.side,
                 "side_axis": side, "forward_axis": forward}
    raw = json.dumps(course)
    occupied = {xyz(b["position"]) for b in course["blocks"]}
    cutoff = min(p[1] for p in occupied) - 4
    candidates = neo_steps(raw, cutoff, prefix, challenge, resources, limit=20)
    if not candidates and wrap.kind.startswith("neo-"):
        candidates = search_long_wrap(course, pad, target, prefix, wrap, forward, side, resources, fast=fast)
    if not candidates and not fast:
        candidates = turn_steps(raw, occupied, cutoff, prefix, challenge, resources, limit=20)
    return candidates


def search_sprint_line(course: dict, lip: Cell, target: Cell, prefix: list[Action], resources) -> list[list[Action]]:
    """Sweep straight sprint lines to the near corner of a diagonal landing."""
    start = np.array(lip)[[0, 2]] + 0.5
    displacement = np.array(target)[[0, 2]] + 0.5 - start
    depth = int(np.argmax(np.abs(displacement)))
    forward = np.sign(displacement[depth])
    longitudinal, lateral, turn_bias, brake = np.array(list(product(
        (0.40, 0.54, 0.68, 0.80, 0.92, 1.04), (-0.32, 0.0, 0.22, 0.42),
        (-13, -8, -4, 0, 4, 8, 13), (0, 3, 6) if prefix else (0,),
    ))).T
    yaw = np.degrees(np.arctan2(-displacement[0], displacement[1])) + turn_bias
    size = len(yaw)
    flying = np.zeros(size, dtype=bool)
    actions, found = [], []
    goal_here = xyz(course["goal"]["min"]) == target
    with closing(make_batch(course, size, resources)) as batch:
        obs, info = batch.reset(seeds=[WORLD_SEED] * size)
        active = info["status"] == "running"
        for action in prefix:
            obs, _, term, trunc, info = batch.step(np.tile(action, (size, 1)), active=active)
            active &= ~(term | trunc)
        for tick in range(40):
            if not active.any():
                break
            offset = info["position"][:, (0, 2)] - start
            error = (yaw - info["yaw"] + 180) % 360 - 180
            turn = np.argmin(np.abs(TURNS - error[:, None]), axis=1)
            advancing = (tick >= brake) & (np.abs(error) <= 8)
            jump = (~flying & advancing & info["jump_ready"] & (offset[:, depth] * forward >= longitudinal)
                    & (offset[:, 1 - depth] * np.sign(displacement[1 - depth]) >= lateral))
            action = np.column_stack((advancing, np.zeros(size, dtype=int), jump, advancing, tick < brake, turn))
            actions.append(action)
            obs, _, term, trunc, info = batch.step(action, active=active)
            flying |= info["jumped"]
            for slot in np.flatnonzero(active & flying):
                contact = info["landed_on"][slot]
                if contact == target and (not goal_here or info["status"][slot] == "success"):
                    distance = np.linalg.norm(info["position"][slot] - (np.array(target) + (0.5, 1, 0.5)))
                    found.append((distance, tick + 1, slot))
                if contact is not None or obs[slot, 3]:
                    active[slot] = False
            active &= ~(term | trunc)
    unique = {}
    for _, ticks, slot in sorted(found):
        key = tuple(tuple(action[slot]) for action in actions[:ticks])
        unique.setdefault(key, [list(map(int, action)) for action in key])
    return list(unique.values())[:10]


def search_aligned_wrap(course: dict, pad: tuple[Cell, ...], target: Cell, prefix: list[Action], wrap: Obstacle,
                        resources, *, fast: bool) -> list[list[Action]]:
    """Sprint out from the lip, straighten beside the wall, and swing back late."""
    start = np.array(pad[-1])[[0, 2]] + 0.5
    direction = np.sign(np.array(target)[[0, 2]] + 0.5 - start)
    side = np.array([direction[1], -direction[0]]) * wrap.side
    yaw = np.degrees(np.arctan2(-direction[0], direction[1]))
    far = max((np.array([x + 0.5, z + 0.5]) - start) @ direction for x, _, z in wrap.cells) + 0.5
    lateral_edges = (0.64, 0.77, 0.84, 0.92) if far > 3 else (0.53, 0.69, 0.78)
    configs = list(product(
        (-1.8, -1.4, -1.05, -0.75, -0.45), (6, 20, 35), lateral_edges, (0.19, 0.35, 0.55, 0.69),
        (0.82, 0.92), (-1.4, -1.05, -0.75, -0.40), (12, 35) if not fast else (22,), (0, 1),
    ))
    found = {}
    misses = []
    goal = np.array(target) + (0.5, 1, 0.5)
    # Cap the batch size so a larger controller grid does not multiply the native world footprint.
    for chunk in range(0, len(configs), 432):
        swing, out_yaw, edge_x, edge_z, cruise_x, turn_at, in_yaw, ground_strafe = np.array(configs[chunk:chunk + 432]).T
        size = len(swing)
        flying = np.zeros(size, dtype=bool)
        actions = []
        with closing(make_batch(course, size, resources)) as batch:
            obs, info = batch.reset(seeds=[WORLD_SEED] * size)
            active = info["status"] == "running"
            for action in prefix:
                obs, _, term, trunc, info = batch.step(np.tile(action, (size, 1)), active=active)
                active &= ~(term | trunc)
            for tick in range(40):
                if not active.any():
                    break
                position = info["position"][:, (0, 2)] - start
                velocity = info["velocity"][:, (0, 2)]
                advance = position @ direction
                across = position @ side
                predicted = across + 2.5 * (velocity @ side)
                departure = (advance >= swing) & (predicted < cruise_x)
                straighten = np.where(predicted < cruise_x - 0.06, 10, np.where(predicted > cruise_x + 0.07, -8, 0))
                inward = advance >= far + turn_at
                desired = np.where(flying, np.where(inward, -in_yaw, straighten), np.where(departure, out_yaw, 0))
                error = (yaw - wrap.side * desired - info["yaw"] + 180) % 360 - 180
                turn = np.argmin(np.abs(TURNS - error[:, None]), axis=1)
                forward = (np.abs(error) <= 35) | flying | departure
                launch = ~flying & info["jump_ready"] & (advance >= edge_z) & (across >= edge_x)
                out_key = 1 if wrap.side > 0 else 2
                strafe = np.where(flying & inward & (across > 0.2), 3 - out_key,
                                  np.where(~flying & departure & (ground_strafe != 0), out_key, 0))
                action = np.column_stack((forward, strafe, launch, forward,
                                          np.zeros(size, dtype=int), turn))
                actions.append(action)
                obs, _, term, trunc, info = batch.step(action, active=active)
                flying |= info["jumped"]
                active = collect_wrap_arrivals(info, obs, active, flying, actions, goal, target, found, misses)
                active &= ~(term | trunc)
        if len(found) >= 12:
            break
    if len(found) < 4 and misses:
        refine_wrap_controls(course, target, prefix, resources, goal, found, misses, fast=fast)
    ranked = sorted(found, key=lambda key: (found[key], len(key), key))
    return [[list(action) for action in seq] for seq in ranked[:20]]


def collect_wrap_arrivals(info, obs, active, flying, actions, goal, target, found, misses):
    """Score the first descending arrival at landing height and retain near misses for refinement."""
    position = info["position"]
    resolved = active & flying & ((position[:, 1] <= goal[1] + 1e-7) | obs[:, 3].astype(bool))
    for slot in np.flatnonzero(resolved):
        if position[slot, 1] > goal[1] + 1e-7:
            continue
        error = np.abs(position[slot, (0, 2)] - goal[[0, 2]])
        outside = np.linalg.norm(np.maximum(error - 0.48, 0))
        if outside > 1.4:
            continue
        sequence = tuple(tuple(map(int, row[slot])) for row in actions)
        if info["landed_on"][slot] == target and (error <= 0.5).all():
            found.setdefault(sequence, float(np.linalg.norm(error)))
        else:
            misses.append((float(outside + 0.05 * np.linalg.norm(error)), sequence))
    return active & ~resolved


def refine_wrap_controls(course, target, prefix, resources, goal, found, misses, *, fast):
    """Recombine yaw, strafe and takeoff timing near the best native wrap arrivals."""
    rng = Random(8407)
    tested = set()
    for _ in range(4 if fast else 24):
        parents = list(dict.fromkeys(sequence for _, sequence in sorted(misses)))[:12]
        if not parents or len(found) >= 12:
            break
        proposals = []
        for parent in parents:
            jump_tick = next(i for i, action in enumerate(parent) if action[2])
            for _ in range(28):
                proposal = [list(action) for action in parent] + [[1, 0, 0, 1, 0, 3]] * 2
                if rng.random() < 0.3:
                    proposal[jump_tick][2] = 0
                    proposal[max(2, jump_tick + rng.choice((-2, -1, 1, 2)))][2] = 1
                tick = rng.randrange(max(0, jump_tick - 7), len(parent))
                for i in range(tick, min(tick + rng.randint(1, 4), len(parent))):
                    change = rng.random()
                    if i < jump_tick and change < 0.08:
                        proposal[i][0] = 1 - proposal[i][0]
                    elif change < 0.47:
                        proposal[i][1] = rng.randrange(3)
                    else:
                        proposal[i][5] = min(6, max(0, proposal[i][5] + rng.choice((-2, -1, 1, 2))))
                key = tuple(tuple(action) for action in proposal)
                if key not in tested:
                    tested.add(key)
                    proposals.append(proposal)
        if not proposals:
            break
        size = len(proposals)
        ticks = max(map(len, proposals))
        controls = np.array([seq + [[1, 0, 0, 1, 0, 3]] * (ticks - len(seq)) for seq in proposals]).transpose(1, 0, 2)
        flying = np.zeros(size, dtype=bool)
        with closing(make_batch(course, size, resources)) as batch:
            obs, info = batch.reset(seeds=[WORLD_SEED] * size)
            active = info["status"] == "running"
            for action in prefix:
                obs, _, term, trunc, info = batch.step(np.tile(action, (size, 1)), active=active)
                active &= ~(term | trunc)
            for tick, action in enumerate(controls):
                if not active.any():
                    break
                obs, _, term, trunc, info = batch.step(action, active=active)
                flying |= info["jumped"]
                active = collect_wrap_arrivals(info, obs, active, flying, controls[:tick + 1], goal, target, found, misses)
                active &= ~(term | trunc)


def search_long_wrap(course: dict, pad: tuple[Cell, ...], target: Cell, prefix: list[Action], wrap: Obstacle,
                     forward: tuple[int, int], side: tuple[int, int], resources, *, fast: bool) -> list[list[Action]]:
    """Delay the inward strafe until the trailing edge of a longitudinal post."""
    start = np.array([pad[-1][0] + 0.5, pad[-1][2] + 0.5])
    finish = np.array([target[0] + 0.5, target[2] + 0.5])
    far_edge = max((np.array([x + 0.5, z + 0.5]) - start) @ forward for x, _, z in wrap.cells) + 0.8
    yaw = np.degrees(np.arctan2(-forward[0], forward[1]))
    out_key = 1 if wrap.side > 0 else 2
    near, lateral, edge, turn_in = np.array(list(product(
        (-1.2, -0.8, -0.45, -0.22), (0.49, 0.61, 0.72, 0.80),
        (-0.1, 0.15, 0.35, 0.55), (-1.5, -1.0, -0.6) if not fast else (-1.0,),
    ))).T
    size = len(near)
    flight = np.zeros(size, dtype=bool)
    actions, found = [], []
    with closing(make_batch(course, size, resources)) as batch:
        obs, info = batch.reset(seeds=[WORLD_SEED] * size)
        active = info["status"] == "running"
        for action in prefix:
            obs, _, term, trunc, info = batch.step(np.tile(action, (size, 1)), active=active)
            active &= ~(term | trunc)
        for tick in range(48):
            if not active.any():
                break
            position = info["position"][:, (0, 2)]
            speed = info["velocity"][:, (0, 2)]
            ahead = (position - start) @ forward
            across = (position - start) @ side
            predicted_across = across + (speed @ side) * 2
            landing_across = (finish - start) @ side
            return_in = ahead >= far_edge + turn_in
            launch = ~flight & info["jump_ready"] & (across >= lateral) & (ahead >= edge)
            heading = (yaw - info["yaw"] + 180) % 360 - 180
            turn = np.argmin(np.abs(TURNS - heading[:, None]), axis=1)
            correction = np.where(predicted_across > landing_across + 0.12, 3 - out_key,
                                  np.where(predicted_across < landing_across - 0.12, out_key, 0))
            lateral_key = np.where(flight & return_in, correction, np.where(
                (ahead >= near) & (predicted_across < 0.96), out_key, 0))
            forward_key = (np.abs(heading) <= 13) | flight
            action = np.column_stack((forward_key, lateral_key * forward_key, launch, forward_key,
                                      np.zeros(size, dtype=int), turn))
            actions.append(action)
            obs, _, term, trunc, info = batch.step(action, active=active)
            flight |= info["jumped"]
            for slot in np.flatnonzero(active & flight):
                if info["landed_on"][slot] == target:
                    distance = float(np.linalg.norm(info["position"][slot, (0, 2)] - finish))
                    found.append((distance, tick + 1, slot))
                if info["landed_on"][slot] is not None or obs[slot, 3]:
                    active[slot] = False
            active &= ~(term | trunc)
    unique = {}
    for _, ticks, slot in sorted(found):
        key = tuple(tuple(action[slot]) for action in actions[:ticks])
        unique.setdefault(key, [list(map(int, action)) for action in key])
    return list(unique.values())[:20]


def ordered_jumps(frames: list[Frame], pads: tuple[tuple[Cell, ...], ...], *, walkoff: bool = False
                  ) -> list[tuple[int, int]] | None:
    """Check every native contact and takeoff independently of the search controller."""
    if not frames or frames[-1].status != "success":
        return None
    jumps = []
    source, launch = 0, None
    for tick, frame in enumerate(frames[1:], 1):
        prior = frames[tick - 1]
        if frame.jumped or (walkoff and prior.grounded and not frame.grounded):
            if launch is not None or not prior.grounded or source + 1 >= len(pads):
                return None
            px, py, pz = pads[source][-1]
            # On the lip Horizon can still report grounded on the tick the center exits its support envelope.
            start = jumps[-1][1] if jumps else 0
            if not any(f.grounded and abs(y - py - 1) < 1e-6 and px - 0.3 < x < px + 1.3
                       and pz - 0.3 < z < pz + 1.3 for f in frames[max(start, tick - 3):tick]
                       for x, y, z in (f.position,)):
                return None
            launch = tick
        if frame.landed is None:
            continue
        if source + 1 >= len(pads) or pads[source + 1][0] != frame.landed or launch is None:
            return None
        jumps.append((launch, tick))
        source += 1
        launch = None
    return jumps if source == len(pads) - 1 else None


def grounded_cell(frame: Frame) -> Cell:
    x, y, z = frame.position
    return floor(x), round(y) - 1, floor(z)


def aligned_wrap_arc(wrap: Obstacle, lip: Cell, target: Cell, frames: list[Frame], actions: list[Action],
                     start: int, launch: int, end: int) -> dict | None:
    """Measure a two-sided Action v7 yaw arc through every row of an aligned wall."""
    _, length, _, dy_label = wrap.kind.split("-", 3)
    expected_dy = int(dy_label.removeprefix("dy").replace("p", "+"))
    depth = 2 if lip[2] != target[2] else 0
    cross = 2 - depth
    direction = 1 if target[depth] > lip[depth] else -1
    cross_sign = wrap.side * direction * (1 if depth == 2 else -1)
    rows = set(range(lip[depth] + direction, target[depth], direction))
    if (lip[cross] != target[cross] or target[1] - lip[1] != expected_dy or len(rows) != int(length)
            or {(p[cross], p[depth]) for p in wrap.cells} != {(lip[cross], row) for row in rows}
            or not actions[launch - 1][3]):
        return None
    lateral = [(f.position[cross] - lip[cross] - 0.5) * cross_sign for f in frames[start:end + 1]]
    turns = [-wrap.side * int(TURNS[action[5]]) for action in actions[start:end]]
    yaw_out = sum(turn for turn in turns[:launch - start] if turn > 0)
    yaw_in = -sum(turn for turn in turns[launch - start:] if turn < 0)
    if (max(lateral) - lateral[0] < 0.34 or max(lateral) - lateral[-1] < 0.30
            or abs(lateral[-1]) > 0.5 or min(yaw_out, yaw_in) < 6):
        return None
    passed = {}
    for tick in range(launch, end):
        frame = frames[tick]
        row = floor(frame.position[depth])
        if (row in rows and lateral[tick - start] >= 0.8 - 1e-6
                and any(p[depth] == row and frame.position[1] < p[1] + 1 and frame.position[1] + 1.8 > p[1]
                        for p in wrap.cells)):
            passed.setdefault(row, tick)
    if passed.keys() != rows:
        return None
    return {"row_ticks": [passed[row] for row in sorted(rows, reverse=direction < 0)],
            "peak_lateral": round(max(lateral), 5), "landing_lateral": round(lateral[-1], 5),
            "yaw_out": yaw_out, "yaw_in": yaw_in}
