#!/usr/bin/env python3
"""Generate and verify a supervised-training dataset of diverse 2-5 jump parkour routes."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from best_recording import geometry_hash, validate_recording
from horizon_parkour import Resources, ParkourBatch
from horizon_parkour.full_map import FullMapBatch
from horizon_parkour.staged import StagedBatch
from multicourse_policy import geometry as canonical_geometry, trace_data
from overnight_report import atomic_replace, json_text, write_bytes, write_json

DEFAULT_OUT = ROOT / "artifacts/night/procedural"
DEFAULT_RESOURCES = ROOT / "minecraft/resources/26.3"

ALLOWED_GAPS = {
    -1: {0: 0, 1: 1, 2: 2, 3: 3, 4: 3},
    0: {0: 0, 1: 1, 2: 2, 3: 3, 4: 2},
    1: {0: 0, 1: 1, 2: 2, 3: 2},
}

ALL_GAP_SPECS = [
    (major, minor, dy)
    for dy in (-1, 0, 1)
    for major, max_minor in sorted(ALLOWED_GAPS[dy].items())
    for minor in range(max_minor + 1)
]
EXTREME_GAPS = {(3, 2, 1), (4, 2, 0), (4, 3, -1)}
CORE_GAP_SPECS = [g for g in ALL_GAP_SPECS if g not in EXTREME_GAPS]

TURNS = np.array([-15.0, -6.0, -2.0, 0.0, 2.0, 6.0, 15.0])
CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
ARCHETYPES = ("straight_weave", "slalom", "spiral_left", "spiral_right", "switchback", "mixed")
PAD_SHAPES = ("1x1", "runway_2", "runway_3", "l_turn_3", "2x2")
GOAL_SHAPES = ("1x1", "1x2", "2x2", "1x3")


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def format_jump_label(major, minor, height):
    base = str(major) if minor == 0 else f"{major}x{minor}"
    if height > 0:
        return f"{base}+{height}"
    if height < 0:
        return f"{base}{height}"
    return base


def target_yaw_deg(x, z, tx, tz):
    return wrap_deg(math.degrees(math.atan2(-(tx - x), tz - z)))


def best_heading(cur_yaw, tgt_yaw):
    diff = wrap_deg(tgt_yaw - cur_yaw)
    return int(np.argmin(np.abs(TURNS - diff)))


def has_support(x, z, blocks_set, y_block):
    x0, x1 = math.floor(x - 0.3 + 1e-6), math.floor(x + 0.3 - 1e-6)
    z0, z1 = math.floor(z - 0.3 + 1e-6), math.floor(z + 0.3 - 1e-6)
    for bx in range(x0, x1 + 1):
        for bz in range(z0, z1 + 1):
            if (bx, y_block, bz) in blocks_set:
                return True
    return False


def verify_jumps(course, trace, *, min_jump_velocity=0.30):
    frames = trace["frames"]
    blocks = [
        (entry["position"]["x"], entry["position"]["y"], entry["position"]["z"])
        for entry in course["blocks"]
    ]
    route = [(t["x"], t["y"], t["z"]) for t in course["route"]["targets"]]
    gmin = course["goal"]["min"]
    gmax = course["goal"]["max"]
    route.append((gmin["x"], gmin["y"], gmin["z"]))

    import ctypes

    spawn_yaw = ctypes.c_float(course["spawn"]["yaw"]).value
    if spawn_yaw == 180.0:
        spawn_yaw = -180.0
    assert frames[0]["position"] == course["spawn"]["position"]
    assert frames[0]["yaw"] == spawn_yaw
    assert frames[-1]["status"] == "success"

    checkpoints = []
    takeoff = None
    for frame in frames:
        tick = frame["tick"]
        if frame["jumped"] and frame["velocity"][1] > min_jump_velocity and frames[tick - 1]["grounded"]:
            takeoff = frames[tick - 1]
        lo = frame["landed_on"]
        if lo is None or len(checkpoints) == len(route):
            continue
        lot = tuple(lo)
        if len(checkpoints) == len(route) - 1:
            if not (lot[1] == gmin["y"] and gmin["x"] <= lot[0] <= gmax["x"] and gmin["z"] <= lot[2] <= gmax["z"]):
                continue
        elif lot != route[len(checkpoints)]:
            continue
        assert takeoff is not None, f"{course['id']}: missing takeoff before landing at tick {tick}"
        for sample in reversed(frames[max(0, takeoff["tick"] - 3) : takeoff["tick"] + 1]):
            x, y, z = sample["position"]
            support = [
                (max(px - x, 0, x - px - 1) ** 2 + max(pz - z, 0, z - pz - 1) ** 2, (px, py, pz))
                for px, py, pz in blocks
                if py + 1 == y
            ]
            if support and min(support)[0] < 2 * 0.3 ** 2:
                _, (px, py, pz) = min(support)
                break
        else:
            raise ValueError((course["id"], tick, takeoff["tick"], takeoff["position"]))
        lx, ly, lz = lot
        major, minor = sorted((max(0, abs(lx - px) - 1), max(0, abs(lz - pz) - 1)), reverse=True)
        height = ly - py
        assert height in ALLOWED_GAPS and major in ALLOWED_GAPS[height], (course["id"], tick, major, minor, height)
        assert minor <= ALLOWED_GAPS[height][major], (course["id"], tick, major, minor, height)
        checkpoints.append({
            "jump": len(checkpoints) + 1,
            "takeoff": [px, py, pz],
            "landing": [lx, ly, lz],
            "gap": [major, minor, height],
            "size": format_jump_label(major, minor, height),
            "takeoff_tick": takeoff["tick"] + 1,
            "landing_tick": tick,
        })
    assert len(checkpoints) == len(route), f"{course['id']}: expected {len(route)} jumps, got {len(checkpoints)}"
    return checkpoints


def load_excluded_geometries(out_dir):
    excluded = set()
    scan_dirs = [
        ROOT / "artifacts/night/development",
        ROOT / "artifacts/night/train",
        ROOT / "fixtures/courses",
        ROOT / "artifacts/morning/replays",
    ]
    for folder in scan_dirs:
        if not folder.is_dir():
            continue
        for path in folder.glob("*.json"):
            if path.name.endswith(".course.json") or folder == ROOT / "fixtures/courses":
                try:
                    data = json.loads(path.read_bytes())
                    if "blocks" in data and "goal" in data:
                        excluded.add(canonical_geometry(path.read_bytes()))
                except Exception:
                    pass
    if out_dir.is_dir():
        for path in out_dir.glob("*.course.json"):
            try:
                excluded.add(canonical_geometry(path.read_bytes()))
            except Exception:
                pass
    return excluded


def jump_displacement(major, minor, heading_deg, rng):
    """Map (major, minor) and continuous heading into discrete (dx, dz) matching ALLOWED_GAPS."""
    ux = -math.sin(math.radians(heading_deg))
    uz = math.cos(math.radians(heading_deg))
    sx = 1 if ux >= 0 else -1
    sz = 1 if uz >= 0 else -1
    if major == 0 and minor == 0:
        return sx, sz
    if abs(ux) >= abs(uz):
        dx = sx * (major + 1)
        dz = sz * (minor + 1) if minor > 0 else 0
    else:
        dz = sz * (major + 1)
        dx = sx * (minor + 1) if minor > 0 else 0
    if rng.random() < 0.25 and minor == 0:
        # Occasional slight axis swap when heading is near 45 deg
        if abs(abs(ux) - abs(uz)) < 0.25:
            dx, dz = dz, dx
    return dx, dz


def build_pad_blocks(landing_block, shape, out_dir_vec, in_dir_vec, rng):
    """Construct pad blocks and ordered waypoints [landing_block, ..., takeoff_block]."""
    lx, ly, lz = landing_block
    # Choose primary direction away from incoming jump so landing_block is front-most.
    ox, oz = out_dir_vec
    ix, iz = in_dir_vec
    away_dirs = [
        d for d in CARDINALS
        if d[0] * ix + d[1] * iz >= 0  # not pointing back toward previous takeoff
    ]
    if not away_dirs:
        away_dirs = list(CARDINALS)
    # Prefer direction aligned with outgoing jump
    away_dirs.sort(key=lambda d: d[0] * ox + d[1] * oz, reverse=True)
    d1 = away_dirs[0] if rng.random() < 0.7 else away_dirs[int(rng.integers(len(away_dirs)))]

    if shape == "1x1":
        return [(lx, ly, lz)], [(lx, ly, lz)]
    if shape == "runway_2":
        k = (lx + d1[0], ly, lz + d1[1])
        return [(lx, ly, lz), k], [(lx, ly, lz), k]
    if shape == "runway_3":
        m = (lx + d1[0], ly, lz + d1[1])
        k = (lx + 2 * d1[0], ly, lz + 2 * d1[1])
        return [(lx, ly, lz), m, k], [(lx, ly, lz), m, k]
    if shape == "l_turn_3":
        perp = [d for d in CARDINALS if d[0] * d1[0] + d[1] * d1[1] == 0]
        perp.sort(key=lambda d: d[0] * ox + d[1] * oz, reverse=True)
        d2 = perp[0] if rng.random() < 0.75 else perp[1]
        m = (lx + d1[0], ly, lz + d1[1])
        k = (m[0] + d2[0], ly, m[2] + d2[1])
        return [(lx, ly, lz), m, k], [(lx, ly, lz), m, k]
    # 2x2 pad
    perp = [d for d in CARDINALS if d[0] * d1[0] + d[1] * d1[1] == 0 and d[0] * ix + d[1] * iz >= 0]
    if not perp:
        perp = [d for d in CARDINALS if d[0] * d1[0] + d[1] * d1[1] == 0]
    perp.sort(key=lambda d: d[0] * ox + d[1] * oz, reverse=True)
    d2 = perp[0]
    b0 = (lx, ly, lz)
    b1 = (lx + d1[0], ly, lz + d1[1])
    b2 = (lx + d2[0], ly, lz + d2[1])
    b3 = (lx + d1[0] + d2[0], ly, lz + d1[1] + d2[1])
    # Pick takeoff block closest to outgoing direction
    candidates = [b1, b2, b3]
    k = max(candidates, key=lambda b: (b[0] - lx) * ox + (b[2] - lz) * oz)
    return [b0, b1, b2, b3], [b0, k]


def build_goal_blocks(landing_block, takeoff_prev, dy, shape, rng):
    """Build valid goal rectangle {min, max} where all blocks satisfy ALLOWED_GAPS from takeoff_prev."""
    lx, ly, lz = landing_block
    px, py, pz = takeoff_prev

    def valid_goal_block(bx, bz):
        major, minor = sorted((max(0, abs(bx - px) - 1), max(0, abs(bz - pz) - 1)), reverse=True)
        return major in ALLOWED_GAPS[dy] and minor <= ALLOWED_GAPS[dy][major]

    ix = lx - px
    iz = lz - pz
    dx_out = 1 if ix >= 0 else -1
    dz_out = 1 if iz >= 0 else -1

    rects = []
    if shape == "1x2":
        if rng.random() < 0.5:
            rects.append(((min(lx, lx + dx_out), min(lz, lz)), (max(lx, lx + dx_out), max(lz, lz))))
            rects.append(((lx, min(lz, lz + dz_out)), (lx, max(lz, lz + dz_out))))
        else:
            rects.append(((lx, min(lz, lz + dz_out)), (lx, max(lz, lz + dz_out))))
            rects.append(((min(lx, lx + dx_out), lz), (max(lx, lx + dx_out), lz)))
    elif shape == "1x3":
        if abs(ix) >= abs(iz):
            rects.append(((min(lx, lx + 2 * dx_out), lz), (max(lx, lx + 2 * dx_out), lz)))
        else:
            rects.append(((lx, min(lz, lz + 2 * dz_out)), (lx, max(lz, lz + 2 * dz_out))))
    elif shape == "2x2":
        rects.append(((min(lx, lx + dx_out), min(lz, lz + dz_out)), (max(lx, lx + dx_out), max(lz, lz + dz_out))))

    for (x0, z0), (x1, z1) in rects:
        cells = [(x, ly, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)]
        if all(valid_goal_block(x, z) for x, _, z in cells):
            return cells, {"min": {"x": x0, "y": ly, "z": z0}, "max": {"x": x1, "y": ly, "z": z1}}

    # Fallback to 1x1 goal
    return [(lx, ly, lz)], {"min": {"x": lx, "y": ly, "z": lz}, "max": {"x": lx, "y": ly, "z": lz}}


def pads_conflict(new_blocks, existing_pads):
    """Ensure new_blocks has clean clearance from non-adjacent pads and full headroom."""
    all_existing = {b for pad in existing_pads for b in pad}
    for bx, by, bz in new_blocks:
        if (bx, by, bz) in all_existing:
            return True
        # Headroom 1..3 blocks above new block, and new block not blocking existing headroom
        for h in (1, 2, 3):
            if (bx, by + h, bz) in all_existing or (bx, by - h, bz) in all_existing:
                return True
    # Non-adjacent pads (all except immediate predecessor) need horizontal Chebyshev >= 2 or |dy| >= 4
    for pad in existing_pads[:-1]:
        for bx, by, bz in new_blocks:
            for ex, ey, ez in pad:
                if max(abs(bx - ex), abs(bz - ez)) <= 1 and abs(by - ey) <= 3:
                    return True
    # Also ensure immediate predecessor pad does not touch new blocks horizontally unless jump gap is 0
    if existing_pads:
        prev_pad = existing_pads[-1]
        for bx, by, bz in new_blocks:
            for ex, ey, ez in prev_pad:
                # Never allow overlapping x,z on adjacent pads
                if bx == ex and bz == ez:
                    return True
    return False


def sample_course(course_id, rng, jump_count, gap_counts, archetype):
    """Sample a geometrically valid Course v1 dict and metadata."""
    for _attempt in range(80):
        base_y = int(rng.integers(56, 85))
        heading = float(rng.uniform(-180.0, 180.0))
        spiral_sign = -1.0 if archetype == "spiral_left" else 1.0
        slalom_sign = 1.0 if rng.random() < 0.5 else -1.0

        # Sample jump gap sequence using least-used stratified weighting over CORE_GAP_SPECS
        # (and occasional extreme gaps on multi-block pads if desired)
        chosen_gaps = []
        for j_idx in range(jump_count):
            weights = np.array([1.0 / (gap_counts[g] + 2.0) for g in CORE_GAP_SPECS], dtype=np.float64)
            probs = weights / weights.sum()
            chosen_gaps.append(CORE_GAP_SPECS[int(rng.choice(len(CORE_GAP_SPECS), p=probs))])

        # Sample headings per jump
        headings = [heading]
        for j_idx in range(1, jump_count):
            prev_h = headings[-1]
            if archetype == "straight_weave":
                delta = float(rng.uniform(-35.0, 35.0))
            elif archetype == "slalom":
                delta = slalom_sign * float(rng.uniform(40.0, 115.0))
                slalom_sign *= -1.0
            elif archetype in ("spiral_left", "spiral_right"):
                delta = spiral_sign * float(rng.uniform(45.0, 105.0))
            elif archetype == "switchback":
                if rng.random() < 0.55:
                    delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(105.0, 178.0))
                else:
                    delta = float(rng.uniform(-75.0, 75.0))
            else:
                delta = float(rng.uniform(-180.0, 180.0))
            headings.append(wrap_deg(prev_h + delta))

        # Construct pads 0..jump_count
        pads_blocks = []
        pad_waypoints = []
        pad_shapes_used = []
        targets = []

        # Pad 0 (spawn)
        major0, minor0, dy0 = chosen_gaps[0]
        h0 = headings[0]
        ux0, uz0 = -math.sin(math.radians(h0)), math.cos(math.radians(h0))
        if major0 == 4 or (major0 == 3 and dy0 == 1 and minor0 >= 1):
            s_shape = str(rng.choice(["runway_2", "runway_3", "2x2", "l_turn_3"], p=[0.4, 0.3, 0.2, 0.1]))
        else:
            s_shape = str(rng.choice(PAD_SHAPES, p=[0.35, 0.25, 0.15, 0.10, 0.15]))
        l0 = (0, base_y, 0)
        p0_blocks, p0_wps = build_pad_blocks(l0, s_shape, (ux0, uz0), (ux0, uz0), rng)
        pads_blocks.append(p0_blocks)
        pad_waypoints.append(p0_wps)
        pad_shapes_used.append(s_shape)

        # Spawn pose on l0
        if rng.random() < 0.30:
            dx_sp, dz_sp = 0.0, 0.0
        else:
            dx_sp = float(rng.choice([-0.22, -0.12, 0.0, 0.12, 0.22]))
            dz_sp = float(rng.choice([-0.22, -0.12, 0.0, 0.12, 0.22]))
        yaw_mode = rng.random()
        if yaw_mode < 0.30:
            spawn_yaw = wrap_deg(h0 + float(rng.uniform(-12.0, 12.0)))
        elif yaw_mode < 0.65:
            spawn_yaw = wrap_deg(h0 + float(rng.choice([-1.0, 1.0]) * rng.uniform(20.0, 75.0)))
        else:
            spawn_yaw = wrap_deg(h0 + float(rng.choice([-1.0, 1.0]) * rng.uniform(85.0, 180.0)))
        if spawn_yaw == 180.0:
            spawn_yaw = -180.0
        spawn_pos = [round(l0[0] + 0.5 + dx_sp, 4), float(l0[1] + 1), round(l0[2] + 0.5 + dz_sp, 4)]

        failed_geom = False
        for j_idx in range(jump_count):
            major, minor, dy = chosen_gaps[j_idx]
            h_cur = headings[j_idx]
            k_prev = pad_waypoints[-1][-1]
            dx, dz = jump_displacement(major, minor, h_cur, rng)
            land_b = (k_prev[0] + dx, k_prev[1] + dy, k_prev[2] + dz)

            # Incoming unit direction
            norm = math.hypot(dx, dz) or 1.0
            in_vec = (dx / norm, dz / norm)

            if j_idx == jump_count - 1:
                # Goal pad
                g_shape = str(rng.choice(GOAL_SHAPES, p=[0.45, 0.25, 0.20, 0.10]))
                g_blocks, goal_dict = build_goal_blocks(land_b, k_prev, dy, g_shape, rng)
                if pads_conflict(g_blocks, pads_blocks):
                    failed_geom = True
                    break
                pads_blocks.append(g_blocks)
                pad_waypoints.append([land_b])
                pad_shapes_used.append(f"goal:{g_shape}")
            else:
                next_major, _, next_dy = chosen_gaps[j_idx + 1]
                h_next = headings[j_idx + 1]
                out_vec = (-math.sin(math.radians(h_next)), math.cos(math.radians(h_next)))
                if next_major == 4 or (next_major == 3 and next_dy == 1):
                    p_shape = str(rng.choice(["runway_2", "runway_3", "l_turn_3", "2x2", "1x1"], p=[0.35, 0.25, 0.15, 0.15, 0.10]))
                else:
                    p_shape = str(rng.choice(PAD_SHAPES, p=[0.45, 0.20, 0.12, 0.13, 0.10]))
                p_blocks, p_wps = build_pad_blocks(land_b, p_shape, out_vec, in_vec, rng)
                if pads_conflict(p_blocks, pads_blocks):
                    failed_geom = True
                    break
                pads_blocks.append(p_blocks)
                pad_waypoints.append(p_wps)
                pad_shapes_used.append(p_shape)
                targets.append(land_b)

        if failed_geom:
            continue

        # Assign materials (stone / cobblestone mix) and sort blocks canonically
        blocks_list = []
        for pad_idx, pad in enumerate(pads_blocks):
            pad_mat = "minecraft:cobblestone" if rng.random() < 0.4 else "minecraft:stone"
            mixed_pad = rng.random() < 0.25
            for b in pad:
                mat = ("minecraft:cobblestone" if rng.random() < 0.5 else "minecraft:stone") if mixed_pad else pad_mat
                blocks_list.append({"position": {"x": b[0], "y": b[1], "z": b[2]}, "id": mat})
        blocks_list.sort(key=lambda blk: (blk["position"]["x"], blk["position"]["y"], blk["position"]["z"]))

        # Check bounding box limits (keep compact <= 64 per axis)
        xs = [b["position"]["x"] for b in blocks_list]
        ys = [b["position"]["y"] for b in blocks_list]
        zs = [b["position"]["z"] for b in blocks_list]
        if max(xs) - min(xs) + 1 > 60 or max(ys) - min(ys) + 1 > 60 or max(zs) - min(zs) + 1 > 60:
            continue

        course = {
            "format_version": 1,
            "id": course_id,
            "blocks": blocks_list,
            "spawn": {
                "position": spawn_pos,
                "yaw": round(spawn_yaw, 2),
                "pitch": 0.0,
            },
            "goal": goal_dict,
            "route": {
                "version": 1,
                "targets": [{"x": t[0], "y": t[1], "z": t[2]} for t in targets],
            },
        }
        return course, pad_waypoints, chosen_gaps, pad_shapes_used, g_shape, (dx_sp, dz_sp, round(spawn_yaw, 2))
    return None


def make_param_grids():
    # Fast primary grid (96 slots): covers standard sprints, runway sprints, slight yaw biases, and short hops
    primary = []
    for brake in (0, 2, 4, 6):
        for settle in (0, 1):
            for lv in (0.0, 0.14, 0.28):
                for yaw_bias in (-4.0, 0.0, 4.0):
                    primary.append((brake, settle, 99, lv, yaw_bias, 1, 0))
    for brake in (0, 2, 4):
        for run_t in (2, 3, 4, 6, 8, 11):
            primary.append((brake, 0, run_t, None, 0.0, 1, 0))
    for brake in (0, 2):
        for run_t in (2, 5):
            primary.append((brake, 0, run_t, 0.14, 0.0, 0, 0))
            primary.append((brake, 0, run_t, 0.14, 0.0, 1, 1))
    primary = list(dict.fromkeys(primary))
    if len(primary) > 96:
        step = len(primary) / 96
        primary = [primary[int(i * step)] for i in range(96)]

    # Rich fallback grid (192 slots): wider brake, settle, yaw_bias, lv, walk, air_coast
    fallback = []
    for brake in (0, 1, 2, 3, 4, 5, 6, 7):
        for settle in (0, 1, 2):
            for lv in (0.0, 0.10, 0.22, 0.36):
                for yaw_bias in (-7.0, 0.0, 7.0):
                    fallback.append((brake, settle, 99, lv, yaw_bias, 1, 0))
    for brake in (0, 1, 3, 5):
        for run_t in (1, 2, 3, 4, 5, 6, 8, 10, 13, 16):
            for yaw_bias in (-5.0, 0.0, 5.0):
                fallback.append((brake, 0, run_t, None, yaw_bias, 1, 0))
    for brake in (0, 2, 4):
        for run_t in (1, 2, 4, 7, 12):
            fallback.append((brake, 0, run_t, 0.10, 0.0, 0, 0))
            fallback.append((brake, 0, run_t, 0.10, 0.0, 1, 1))
    fallback = list(dict.fromkeys(fallback))
    if len(fallback) > 192:
        step = len(fallback) / 192
        fallback = [fallback[int(i * step)] for i in range(192)]
    return primary, fallback


PRIMARY_GRID, FALLBACK_GRID = make_param_grids()


def run_stage_batch(course_str, blocks_set, prefix, waypoints, target_block, is_goal, goal_center,
                    fall_y, grid, resources, max_stage_ticks=48, *, min_jump_velocity=0.30):
    """Run one batched parameter search for a single stage from `prefix`."""
    B = len(grid)
    k_block = waypoints[-1]
    cur_block = waypoints[0]
    k_set = {k_block}
    if is_goal:
        tx, ty, tz = goal_center
    else:
        tx, ty, tz = target_block[0] + 0.5, target_block[1], target_block[2] + 0.5

    batch = ParkourBatch(
        [course_str] * B, resources=resources, max_ticks=600, fall_below_y=fall_y,
        track_position=True, track_movement=True,
    )
    try:
        obs, info = batch.reset(seed=42)
        active = info["status"] == "running"
        for act in prefix:
            acts = np.tile(np.array(act, dtype=np.int64), (B, 1))
            obs, _, term, trunc, info = batch.step(acts, active=active)
            active &= ~(term | trunc)
        if not active.any():
            return []

        cur_y = int(round(info["position"][0][1])) - 1
        slot_actions = [[] for _ in range(B)]
        jumped_yet = np.zeros(B, dtype=bool)
        jumped_ok = np.zeros(B, dtype=bool)
        stage_tick = np.zeros(B, dtype=int)
        settle_left = np.array([p[1] for p in grid], dtype=int)
        wp_index = np.zeros(B, dtype=int)
        run_done = np.zeros(B, dtype=int)
        candidates = []

        for _ in range(max_stage_ticks):
            if not active.any():
                break
            acts = np.tile(np.array([0, 0, 0, 0, 0, 3], dtype=np.int64), (B, 1))
            pos = info["position"]
            vel = info["velocity"]
            yaws = info["yaw"]
            grd = info["jump_ready"]
            prev_grounded = obs[:, 3].astype(bool)

            for s in np.flatnonzero(active):
                brake, _, run_t, lv, yaw_bias, sprint, air_coast = grid[s]
                px, _, pz = pos[s]
                vx, _, vz = vel[s]
                yaw = float(yaws[s])

                # Advance waypoint index along multi-block pad
                while wp_index[s] < len(waypoints) - 1:
                    wx, _, wz = waypoints[wp_index[s]]
                    if math.hypot(px - (wx + 0.5), pz - (wz + 0.5)) < 0.65:
                        wp_index[s] += 1
                    else:
                        break

                on_takeoff = has_support(px, pz, k_set, cur_y) or (
                    not has_support(px, pz, blocks_set, cur_y) and grd[s]
                )
                if jumped_yet[s]:
                    ayaw = target_yaw_deg(px, pz, tx, tz)
                    h = best_heading(yaw, ayaw)
                    if air_coast and math.hypot(tx - px, tz - pz) < 0.45:
                        acts[s] = [0, 0, 0, 0, 0, h]
                    else:
                        acts[s] = [1, 0, 0, sprint, 0, h]
                else:
                    use_target = (wp_index[s] >= len(waypoints) - 1 and on_takeoff) or k_block == cur_block
                    if use_target:
                        aim_x, aim_z = tx, tz
                    else:
                        wb = waypoints[min(wp_index[s], len(waypoints) - 1)]
                        if math.floor(px) == wb[0] and math.floor(pz) == wb[2] and wp_index[s] < len(waypoints) - 1:
                            wb = waypoints[wp_index[s] + 1]
                        aim_x, aim_z = wb[0] + 0.5, wb[2] + 0.5
                    tyaw = wrap_deg(target_yaw_deg(px, pz, aim_x, aim_z) + (yaw_bias if use_target else 0.0))

                    if stage_tick[s] < brake:
                        h = best_heading(yaw, tyaw)
                        nx = px + vx * 1.85 - 0.12 * (-math.sin(math.radians(yaw)))
                        nz = pz + vz * 1.85 - 0.12 * (math.cos(math.radians(yaw)))
                        if has_support(nx, nz, blocks_set, cur_y):
                            acts[s] = [2, 0, 0, 0, 0, h]
                        else:
                            acts[s] = [0, 0, 0, 0, 0, h]
                    else:
                        yaw_err = abs(wrap_deg(tyaw - yaw))
                        if yaw_err > 8.0 or settle_left[s] > 0 or not prev_grounded[s]:
                            h = best_heading(yaw, tyaw)
                            acts[s] = [0, 0, 0, 0, 0, h]
                            if yaw_err <= 8.0 and prev_grounded[s] and settle_left[s] > 0:
                                settle_left[s] -= 1
                        else:
                            h = best_heading(yaw, tyaw)
                            fx, fz = -math.sin(math.radians(tyaw)), math.cos(math.radians(tyaw))
                            if lv is not None:
                                nx = px + lv * fx
                                nz = pz + lv * fz
                                near_edge = use_target and (not has_support(nx, nz, blocks_set, cur_y))
                            else:
                                near_edge = False
                            if use_target and (run_done[s] >= run_t or near_edge) and grd[s]:
                                acts[s] = [1, 0, 1, sprint, 0, h]
                                jumped_yet[s] = True
                            else:
                                acts[s] = [1, 0, 0, sprint, 0, h]
                                if use_target:
                                    run_done[s] += 1
                stage_tick[s] += 1
                slot_actions[s].append(acts[s].tolist())

            obs, _, term, trunc, info = batch.step(acts, active=active)
            for s in np.flatnonzero(active):
                if info["jumped"][s] and info["velocity"][s][1] > min_jump_velocity and prev_grounded[s]:
                    jumped_ok[s] = True
                st = str(info["status"][s])
                lo = info["landed_on"][s]
                if is_goal:
                    if st == "success" and jumped_ok[s]:
                        px, _, pz = info["position"][s]
                        dist_c = math.hypot(px - tx, pz - tz)
                        candidates.append((dist_c, len(slot_actions[s]), list(slot_actions[s])))
                        active[s] = False
                else:
                    if lo == target_block and st == "running" and jumped_ok[s]:
                        px, _, pz = info["position"][s]
                        dist_c = math.hypot(px - tx, pz - tz)
                        candidates.append((dist_c, len(slot_actions[s]), list(slot_actions[s])))
                        active[s] = False
                    elif st != "running":
                        active[s] = False
            active &= ~(term | trunc)

        return candidates
    finally:
        batch.close()


def solve_course_witness(course, pad_waypoints, resources):
    """Find a verified Action v7 witness using batched parameter search + prefix replay with beam fallback."""
    course_str = json_text(course, pretty=True)
    blocks_set = {(b["position"]["x"], b["position"]["y"], b["position"]["z"]) for b in course["blocks"]}
    targets = [(t["x"], t["y"], t["z"]) for t in course["route"]["targets"]]
    gmin, gmax = course["goal"]["min"], course["goal"]["max"]
    goal_center = ((gmin["x"] + gmax["x"] + 1) / 2.0, gmin["y"], (gmin["z"] + gmax["z"] + 1) / 2.0)
    fall_y = float(min(math.floor(course["spawn"]["position"][1]), min(b[1] for b in blocks_set)) - 4)

    n_stages = len(targets) + 1
    beam = [[]]  # up to 2 prefixes per stage
    search_steps = 0

    for stage in range(n_stages):
        is_goal = (stage == len(targets))
        t_block = None if is_goal else targets[stage]
        wps = pad_waypoints[stage]

        stage_next = []
        for prefix in beam:
            for grid in (PRIMARY_GRID, FALLBACK_GRID):
                cands = run_stage_batch(
                    course_str, blocks_set, prefix, wps, t_block, is_goal,
                    goal_center, fall_y, grid, resources,
                )
                search_steps += len(grid) * (len(prefix) + 25)
                if cands:
                    cands.sort(key=lambda item: (item[0], item[1]))
                    for dist_c, _, seg in cands[:2]:
                        stage_next.append((dist_c, len(prefix) + len(seg), prefix + seg))
                    break
            if stage_next:
                break
        if not stage_next:
            return None, search_steps
        stage_next.sort(key=lambda item: (item[0], item[1]))
        # Keep up to 2 diverse prefixes
        beam = [stage_next[0][2]]
        if len(stage_next) > 1 and stage_next[1][2] != stage_next[0][2]:
            beam.append(stage_next[1][2])

    return beam[0], search_steps


def normalize_frames(frames):
    return json.loads(json.dumps(frames))


def verify_and_build_trace(course, actions, resources, *, min_jump_velocity=0.30):
    """Replay actions through FullMapBatch, StagedBatch, RoutePolicyBatch, validate_recording, and verify_jumps."""
    raw_course = json_text(course, pretty=True).encode("utf-8")
    course_str = raw_course.decode("utf-8")
    fall_y = float(min(math.floor(course["spawn"]["position"][1]),
                       min(b["position"]["y"] for b in course["blocks"])) - 4)
    n_targets = len(course["route"]["targets"])

    # 1. FullMapBatch exact verification
    with closing(FullMapBatch(
        course_str, 1, task="guided_parkour_v1", reward_version="ordered_landing_v2",
        max_ticks=600, fall_below_y=fall_y, record=True, resources=resources,
    )) as fm:
        fm.reset(seed=42)
        for act in actions:
            _, _, term, trunc, info = fm.step(np.array([act], dtype=np.int64))
            if term[0] or trunc[0]:
                row, frames = info["finished"][0]
                break
        else:
            raise ValueError("FullMapBatch did not finish")

    if row["status"] != "success" or row["completed_targets"] != n_targets or row["goal_landings"] != 1:
        raise ValueError(f"FullMapBatch incomplete: {row}")

    frames_norm = normalize_frames(frames)
    trace = {
        "course": course["id"],
        "action_version": 7,
        "world_seed": 42,
        "frames": frames_norm,
        "checkpoint": "procedural-witness-horizon-26.3",
        "trained_ticks": 0,
        "env_ticks": row["ticks"],
    }

    # 2. StagedBatch verification
    with closing(StagedBatch(
        course_str, 1, variable_holds=False, hop_ticks=80, fall_below_y=fall_y,
        fixed_opening_yaw=False, progress_weight=0.15, crouch_penalty=0.02,
        reset_seed=42, record=True, resources=resources,
    )) as sb:
        sb.set_depth(sb.stage_count)
        sb.reset(seed=42)
        for act in actions:
            _, _, term_s, trunc_s, info_s = sb.step(np.array([[*act, 0]], dtype=np.int64))
            if term_s[0] or trunc_s[0]:
                s_row, _ = info_s["finished"][0]
                break
        else:
            raise ValueError("StagedBatch did not finish")

    if s_row["status"] != "success" or s_row["ticks"] != row["ticks"]:
        raise ValueError(f"StagedBatch mismatch: {s_row} vs {row['ticks']}")

    # 3. Recording & jump legality validation
    validate_recording(course, {
        "ticks": row["ticks"],
        "status": row["status"],
        "route_progress": row["route_progress"],
        "reward": row["reward"],
        "env_ticks": row["ticks"],
    }, trace)
    jumps = verify_jumps(course, trace, min_jump_velocity=min_jump_velocity)

    # 4. RoutePolicyBatch supervised trace_data verification (+ mirror check)
    data, _ = trace_data(raw_course, trace, resources, "terrain", mirror=False)
    assert data is not None
    from multicourse_policy import mirror_course
    m_data, _ = trace_data(mirror_course(raw_course), trace, resources, "terrain", mirror=True)
    mirrored_ok = m_data is not None

    verify_ticks = row["ticks"] + s_row["ticks"] + len(frames_norm) * (2 if mirrored_ok else 1)
    return raw_course, trace, row, s_row, jumps, mirrored_ok, verify_ticks


def publish_pair_atomic(out_dir, cid, raw_course, trace):
    """Write <id>.json first, then publish the sidecar as the completed-pair marker."""
    trace_path = out_dir / f"{cid}.json"
    course_path = out_dir / f"{cid}.course.json"
    write_json(trace_path, trace, pretty=False, replace=False)
    write_bytes(course_path, raw_course, replace=False)
    return trace_path, course_path


def write_reproduce_script(out_dir):
    script = '''"""Exact deterministic reproduction and verification program for artifacts/night/procedural."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
os.environ.setdefault("HORIZON_RESOURCES", str(PROJECT / "minecraft/resources/26.3"))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np
from best_recording import geometry_hash, validate_recording
from generate_training_routes import normalize_frames, verify_jumps
from horizon_parkour import Resources
from horizon_parkour.full_map import FullMapBatch
from horizon_parkour.staged import StagedBatch
from multicourse_policy import geometry as canonical_geometry, mirror_course, trace_data


def check_no_eval_overlap(entries):
    dev_geoms = set()
    for folder in (PROJECT / "artifacts/night/development", PROJECT / "artifacts/night/train"):
        if folder.is_dir():
            for path in folder.glob("*.course.json"):
                dev_geoms.add(canonical_geometry(path.read_bytes()))
    overlap = {e["canonical_geometry_sha256"] for e in entries} & dev_geoms
    assert not overlap, f"geometry overlap with train/dev: {overlap}"


def reproduce_entry(resources, entry):
    cid = entry["id"]
    raw_course = (PROJECT / entry["course_file"]).read_bytes()
    raw_trace = (PROJECT / entry["replay_file"]).read_bytes()
    course = json.loads(raw_course)
    trace = json.loads(raw_trace)

    assert sha256(raw_course).hexdigest() == entry["course_sha256"], f"{cid}: course sha mismatch"
    assert sha256(raw_trace).hexdigest() == entry["replay_sha256"], f"{cid}: replay sha mismatch"
    assert geometry_hash(course) == entry["geometry_sha256"], f"{cid}: geometry hash mismatch"
    assert canonical_geometry(raw_course) == entry["canonical_geometry_sha256"], f"{cid}: canonical hash mismatch"

    actions = entry["actions"]
    fall_below_y = entry["fall_below_y"]
    course_str = raw_course.decode("utf-8")
    n_targets = len(course["route"]["targets"])

    with closing(FullMapBatch(
        course_str, 1, task="guided_parkour_v1", reward_version="ordered_landing_v2",
        max_ticks=600, fall_below_y=fall_below_y, record=True, resources=resources,
    )) as fm:
        fm.reset(seed=42)
        for act in actions:
            _, _, term, trunc, info = fm.step(np.array([act], dtype=np.int64))
            if term[0] or trunc[0]:
                row, frames = info["finished"][0]
                break
        else:
            raise AssertionError(f"{cid}: episode did not finish")

    assert row["status"] == "success"
    assert row["completed_targets"] == n_targets
    assert row["goal_landings"] == 1
    assert row["ticks"] == entry["native_ticks"]
    assert normalize_frames(frames) == trace["frames"], f"{cid}: replayed frames differ"

    with closing(StagedBatch(
        course_str, 1, variable_holds=False, hop_ticks=80, fall_below_y=fall_below_y,
        fixed_opening_yaw=False, progress_weight=0.15, crouch_penalty=0.02,
        reset_seed=42, record=True, resources=resources,
    )) as sb:
        sb.set_depth(sb.stage_count)
        sb.reset(seed=42)
        for act in actions:
            _, _, term_s, trunc_s, info_s = sb.step(np.array([[*act, 0]], dtype=np.int64))
            if term_s[0] or trunc_s[0]:
                s_row, _ = info_s["finished"][0]
                break

    assert s_row["status"] == "success" and s_row["ticks"] == entry["native_ticks"]

    validate_recording(course, {
        "ticks": row["ticks"],
        "status": row["status"],
        "route_progress": row["route_progress"],
        "reward": row["reward"],
        "env_ticks": row["ticks"],
    }, trace)
    jumps = verify_jumps(course, trace)
    assert [j["size"] for j in jumps] == entry["jump_sizes"]

    data, _ = trace_data(raw_course, trace, resources, "terrain", mirror=False)
    assert data is not None
    if entry.get("mirrored_ok"):
        m_data, _ = trace_data(mirror_course(raw_course), trace, resources, "terrain", mirror=True)
        assert m_data is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", help="Course id to reproduce (default: all in manifest.jsonl)")
    parser.add_argument("--limit", type=int, help="Maximum number of courses to verify")
    parser.add_argument("--repeat", type=int, default=1, help="Number of repeated passes")
    args = parser.parse_args()

    manifest = [
        json.loads(line)
        for line in (ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    check_no_eval_overlap(manifest)
    if args.course:
        manifest = [e for e in manifest if e["id"] == args.course]
        if not manifest:
            raise SystemExit(f"Course not found in manifest.jsonl: {args.course}")
    if args.limit is not None:
        manifest = manifest[: args.limit]

    resources = Resources(os.environ["HORIZON_RESOURCES"])
    for rep in range(1, args.repeat + 1):
        for entry in manifest:
            reproduce_entry(resources, entry)
        print(f"REPRODUCED PASS {rep}/{args.repeat}: {len(manifest)} courses OK", flush=True)


if __name__ == "__main__":
    main()
'''
    write_bytes(out_dir / "reproduce.py", script.encode("utf-8"), replace=True)


def compute_summary(entries, seed, wall_seconds, total_search_ticks, out_dir, lengths, prefix):
    gap_dist = {}
    jump_count_dist = {}
    archetype_dist = {}
    pad_shape_dist = {}
    goal_shape_dist = {}
    total_native_ticks = 0
    total_verify_ticks = 0
    mirrored_ok_count = 0
    yaw_buckets = {"aligned_lt15": 0, "angled_15_75": 0, "wide_gt75": 0}
    pose_offsets = {"centered": 0, "off_center": 0}

    for entry in entries:
        jc = str(entry["jump_count"])
        jump_count_dist[jc] = jump_count_dist.get(jc, 0) + 1
        arch = entry["archetype"]
        archetype_dist[arch] = archetype_dist.get(arch, 0) + 1
        gs = entry["goal_shape"]
        goal_shape_dist[gs] = goal_shape_dist.get(gs, 0) + 1
        for ps in entry["pad_shapes"]:
            if not ps.startswith("goal:"):
                pad_shape_dist[ps] = pad_shape_dist.get(ps, 0) + 1
        for js in entry["jump_sizes"]:
            gap_dist[js] = gap_dist.get(js, 0) + 1
        total_native_ticks += entry["native_ticks"]
        total_verify_ticks += entry["verification_ticks"]
        if entry.get("mirrored_ok"):
            mirrored_ok_count += 1
        dx, dz, _ = entry["spawn_pose_offset"]
        if dx == 0.0 and dz == 0.0:
            pose_offsets["centered"] += 1
        else:
            pose_offsets["off_center"] += 1
        yaw_delta = abs(entry["spawn_yaw_delta"])
        if yaw_delta < 15.0:
            yaw_buckets["aligned_lt15"] += 1
        elif yaw_delta <= 75.0:
            yaw_buckets["angled_15_75"] += 1
        else:
            yaw_buckets["wide_gt75"] += 1

    all_gap_labels = {format_jump_label(m, n, dy) for m, n, dy in ALL_GAP_SPECS}
    missing_gaps = sorted(all_gap_labels - set(gap_dist))

    return {
        "seed": seed,
        "dataset_purpose": "supervised_training_only",
        "course_count": len(entries),
        "total_jumps": sum(e["jump_count"] for e in entries),
        "total_witness_ticks": total_native_ticks,
        "total_verification_ticks": total_verify_ticks,
        "total_search_steps_est": total_search_ticks,
        "mirrored_ok_count": mirrored_ok_count,
        "wall_seconds": round(wall_seconds, 2),
        "jump_count_distribution": dict(sorted(jump_count_dist.items())),
        "archetype_distribution": dict(sorted(archetype_dist.items())),
        "pad_shape_distribution": dict(sorted(pad_shape_dist.items())),
        "goal_shape_distribution": dict(sorted(goal_shape_dist.items())),
        "spawn_offset_distribution": pose_offsets,
        "spawn_yaw_delta_distribution": yaw_buckets,
        "gap_type_count": len(gap_dist),
        "gap_type_total_allowed": len(all_gap_labels),
        "missing_allowed_gaps": missing_gaps,
        "gap_distribution": dict(sorted(gap_dist.items())),
        "reproduce_command": f".venv/Scripts/python.exe {out_dir.relative_to(ROOT).as_posix()}/reproduce.py --repeat 2",
        "seed_lengths": lengths,
        "id_prefix": prefix,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--prefix", default="proc")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--deadline-utc", type=datetime.fromisoformat)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    if args.count <= 0 or (args.max_attempts is not None and args.max_attempts < args.count):
        parser.error("provide a positive count and at least that many allowed attempts")
    if any(not 2 <= length <= 12 for length in args.lengths):
        parser.error("--lengths must be between 2 and 12 jumps")
    if not 1 <= len(args.prefix) <= 20 or not all(
            char.isascii() and (char.islower() or char.isdigit() or char == "-")
            for char in args.prefix) or not args.prefix[0].isalnum():
        parser.error("--prefix must be a short lowercase course ID prefix")
    if args.deadline_utc and args.deadline_utc.utcoffset() is None:
        parser.error("--deadline-utc requires an offset")

    out_dir = args.out.resolve()
    if not out_dir.is_relative_to(ROOT):
        parser.error("--out must be inside the workspace for relative evidence paths")
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"choose a new dataset directory: {out_dir}")
    os.environ.setdefault("HORIZON_RESOURCES", str(DEFAULT_RESOURCES))
    resources = Resources(os.environ["HORIZON_RESOURCES"])

    manifest_path = out_dir / "manifest.jsonl"
    excluded_geoms = load_excluded_geometries(out_dir)
    gap_counts = {g: 0 for g in ALL_GAP_SPECS}
    rng = np.random.default_rng(args.seed)
    entries = []
    total_search_ticks = 0

    t0 = perf_counter()
    write_reproduce_script(out_dir)

    idx = 0
    attempts = 0
    max_attempts = args.max_attempts or 12 * args.count
    while len(entries) < args.count and attempts < max_attempts:
        if (out_dir / "stop.requested").exists():
            print(f"Stop requested at {len(entries)} verified courses.", flush=True)
            break
        if args.deadline_utc and datetime.now(timezone.utc) >= args.deadline_utc:
            print(f"Reached UTC deadline at {len(entries)} courses.", flush=True)
            break
        attempts += 1
        jump_count = args.lengths[idx % len(args.lengths)]
        archetype = ARCHETYPES[idx % len(ARCHETYPES)]
        cid = f"{args.prefix}-{idx + 1:04d}-j{jump_count}-{archetype.replace('_', '-')}"

        sampled = sample_course(cid, rng, jump_count, gap_counts, archetype)
        if sampled is None:
            continue
        course, pad_waypoints, chosen_gaps, pad_shapes_used, goal_shape, pose_info = sampled

        raw_preview = json_text(course, pretty=True).encode("utf-8")
        cgeom = canonical_geometry(raw_preview)
        if cgeom in excluded_geoms:
            continue

        actions, search_steps = solve_course_witness(course, pad_waypoints, resources)
        if actions is None:
            continue

        try:
            raw_course, trace, row, s_row, jumps, mirrored_ok, verify_ticks = verify_and_build_trace(
                course, actions, resources,
            )
        except Exception as err:
            print(f"SKIP {cid}: verification failed ({err})", flush=True)
            continue

        if len(jumps) != jump_count:
            continue

        excluded_geoms.add(cgeom)
        for vj in jumps:
            g = tuple(vj["gap"])
            if g in gap_counts:
                gap_counts[g] += 1

        trace_path, course_path = publish_pair_atomic(out_dir, cid, raw_course, trace)
        fall_y = float(min(math.floor(course["spawn"]["position"][1]),
                           min(b["position"]["y"] for b in course["blocks"])) - 4)
        first_h = target_yaw_deg(
            course["spawn"]["position"][0], course["spawn"]["position"][2],
            pad_waypoints[0][-1][0] + 0.5 if len(pad_waypoints[0]) > 1 else (
                course["route"]["targets"][0]["x"] + 0.5
            ),
            pad_waypoints[0][-1][2] + 0.5 if len(pad_waypoints[0]) > 1 else (
                course["route"]["targets"][0]["z"] + 0.5
            ),
        )
        entry = {
            "id": cid,
            "seed": args.seed,
            "sample_index": idx,
            "archetype": archetype,
            "course_file": course_path.relative_to(ROOT).as_posix() if course_path.is_relative_to(ROOT) else str(course_path),
            "replay_file": trace_path.relative_to(ROOT).as_posix() if trace_path.is_relative_to(ROOT) else str(trace_path),
            "course_sha256": sha256(raw_course).hexdigest(),
            "replay_sha256": sha256(trace_path.read_bytes()).hexdigest(),
            "geometry_sha256": geometry_hash(course),
            "canonical_geometry_sha256": cgeom,
            "jump_count": jump_count,
            "jump_sizes": [j["size"] for j in jumps],
            "pad_shapes": pad_shapes_used,
            "goal_shape": goal_shape,
            "spawn_pose_offset": [pose_info[0], pose_info[1], pose_info[2]],
            "spawn_yaw_delta": round(wrap_deg(pose_info[2] - first_h), 2),
            "native_ticks": row["ticks"],
            "staged_native_ticks": s_row["ticks"],
            "verification_ticks": verify_ticks,
            "search_steps_est": search_steps,
            "mirrored_ok": mirrored_ok,
            "status": row["status"],
            "completed_targets": row["completed_targets"],
            "goal_landings": row["goal_landings"],
            "verified_jumps": jumps,
            "fall_below_y": fall_y,
            "reproduction_command": f".venv/Scripts/python.exe {out_dir.relative_to(ROOT).as_posix()}/reproduce.py --course {cid}",
            "actions": actions,
        }
        entries.append(entry)
        total_search_ticks += search_steps
        idx += 1

        # Atomic manifest update
        manifest_text = "\n".join(json.dumps(e, separators=(",", ":"), allow_nan=False) for e in entries) + "\n"
        write_bytes(manifest_path, manifest_text.encode("utf-8"), replace=True)

        if len(entries) % 10 == 0 or len(entries) == args.count:
            summary = compute_summary(entries, args.seed, perf_counter() - t0, total_search_ticks,
                                      out_dir, args.lengths, args.prefix)
            write_json(out_dir / "summary.json", summary, pretty=True, replace=True)
            print(
                f"[{len(entries)}/{args.count}] {cid} | ticks={row['ticks']} | "
                f"gaps={summary['gap_type_count']}/{summary['gap_type_total_allowed']} | "
                f"elapsed={perf_counter() - t0:.1f}s | attempts={attempts}",
                flush=True,
            )

    summary = compute_summary(entries, args.seed, perf_counter() - t0, total_search_ticks,
                              out_dir, args.lengths, args.prefix)
    summary["attempts"] = attempts
    summary["requested_courses"] = args.count
    write_json(out_dir / "summary.json", summary, pretty=True, replace=True)
    print(json.dumps({
        "course_count": summary["course_count"],
        "total_jumps": summary["total_jumps"],
        "gap_type_count": summary["gap_type_count"],
        "missing_allowed_gaps": summary["missing_allowed_gaps"],
        "wall_seconds": summary["wall_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
