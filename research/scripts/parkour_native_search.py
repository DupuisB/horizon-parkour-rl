"""Deterministic Action v7 search and movement receipts using Horizon's native tick."""

from contextlib import closing
from dataclasses import dataclass
from itertools import product
import json
from math import floor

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
                  tuck: bool = False, limit: int = 10) -> list[list[Action]]:
    """Sweep launch timing, braking and air control. Keep varied arrivals for the next hop."""
    braking = (0, 2, 5) if prefix else (0,)
    if any(o.kind == "back-walled-pad" for o in obstacles):
        braking = (0, 3, 6, 9)
    timing = (0, 1, 2, 3, 4, 6, 9, 12)
    air_modes = (0, 1, 2) if fast else (0, 1, 2, 3)
    biases = (0,) if fast else (0, -8, 8)
    distance_from_lip = np.linalg.norm(np.array(target)[[0, 2]] - np.array(pad[-1])[[0, 2]])
    edge_factors = (0.72, 0.0, 1.35) if not fast and distance_from_lip >= 4.5 else (0.72,)
    configs = list(product(braking, timing, air_modes, biases, (1, 0) if not fast else (1,), edge_factors))
    brake, run, air, bias, sprint, edge_factor = np.array(configs).T
    size = len(configs)
    goal = np.array(target, dtype=float) + (0.5, 1.0, 0.5)
    # A 2x2 pad has an extra lateral row. Its run-up follows the edge facing the target.
    navigation = (pad[0], pad[-1]) if len(pad) >= 5 or (len(pad) == 4 and all(
        abs(p[0] - pad[0][0]) + abs(p[2] - pad[0][2]) <= 2 for p in pad
    )) else pad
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
            aim = np.where(target_now[:, None], goal, waypoints[waypoint])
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
                 *, fast: bool, obstacles: tuple[Obstacle, ...] = (), walkoff: bool = False) -> list[list[Action]]:
    wrap = next((o for o in obstacles if o.kind.startswith("neo-") or o.kind == "blind-landing"), None)
    if wrap is None:
        return search_direct(course, pad, target, prefix, resources, fast=fast, obstacles=obstacles,
                             walkoff=walkoff, tuck=walkoff)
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
