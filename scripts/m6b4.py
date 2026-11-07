#!/usr/bin/env python3
"""Freeze, train or evaluate the 32-course M6b4 continuation."""

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import random
import runpy

M6B2 = runpy.run_path(str(Path(__file__).with_name("m6b2.py")))

import numpy as np

from horizon_parkour.ppo import ParkourVecEnv

ROOT, FROZEN, SOURCE = (M6B2[key] for key in ("ROOT", "FROZEN", "SOURCE"))
read_json, write_json, digest = (M6B2[key] for key in ("read_json", "write_json", "digest"))
PLAN = ROOT / "experiments/m6b4-plan"
SLOTS = 8
# Project the frozen button sequences at fixed look. These three add long gaps,
# signed offsets -1 through -3, and three different runway/goal dimension pairs.
SUPPLEMENTAL = (
    "m5a-diagonal-000000000000000b-n2-g3-3-l2-2-w1-5-d1-5",
    "m5a-diagonal-0000000000000014-n2-g4-4-l1-1-w1-5-d1-5",
    "m5a-diagonal-0000000000000010-n2-g4-4-l3-3-w1-5-d1-5",
)


def controlled_config(prior, ids):
    config = {**prior, "training_ids": ids, "environment_slots": SLOTS}
    del config["slots_per_course"]
    return config


def slot_pools(cases, seed):
    pools = [[case["id"]] for case in cases[:SLOTS]]
    rng = random.Random(seed)
    for diagonal in (False, True):
        extras = [case["id"] for case in cases[SLOTS:] if bool(case["course"]["shift_x"]) == diagonal]
        rng.shuffle(extras)
        for pool, initial in zip(pools, cases[:SLOTS], strict=True):
            pool.extend(extras.pop() for _ in range(2 - (bool(initial["course"]["shift_x"]) == diagonal)))
        if extras:
            raise ValueError("expected two courses of each family per slot")
    return pools


def select(output, resources, exporter):
    manifest, witness_file = (FROZEN / name for name in ("manifest.jsonl", "witnesses.jsonl"))
    manifest_hash = M6B2["TRAINER"]["MANIFEST_SHA256"]
    witness_hash = M6B2["WITNESSES_SHA256"]
    if digest(manifest) != manifest_hash or digest(witness_file) != witness_hash:
        raise ValueError("frozen manifest or witness digest differs")
    cases = {r["case"]["id"]: r["case"] for r in map(json.loads, manifest.read_text().splitlines())
             if r["split"] == "training"}
    if len(cases) != 160:
        raise ValueError("expected 160 frozen training courses")
    witnesses = {r["id"]: r["actions"] for r in map(json.loads, witness_file.read_text().splitlines())
                 if r["id"] in cases}
    prior = M6B2["configuration"](True)
    original, = read_json(SOURCE / "config.json")["training_ids"]
    max_ticks = prior["episode"]["max_ticks"]
    encode = M6B2["witness_actions"]
    compatible = {cid for cid in cases if cid != original and encode(witnesses[cid], 0, max_ticks) is not None}
    existing = prior["training_ids"]
    if not set(existing) <= compatible or compatible.intersection(SUPPLEMENTAL):
        raise ValueError("unexpected set of compatible stored witnesses")
    ids = [*existing, *sorted(compatible.difference(existing)), *SUPPLEMENTAL]
    selected = [cases[cid] for cid in ids]
    if (len(set(ids)) != 32 or len({c["geometry_sha256"] for c in selected}) != 32
            or sum(c["course"]["shift_x"] == 0 for c in selected) != 16):
        raise ValueError("expected 32 distinct geometries with 16 courses per family")
    config = controlled_config(prior, ids)
    courses = M6B2["load_courses"](config, exporter)
    world_seed = M6B2["GENERAL"]["WORLD_SEED"]
    for case in selected:
        cid = case["id"]
        yaw = json.loads(courses[cid])["spawn"]["yaw"]
        frozen_actions = witnesses[cid]
        supplemental = cid in SUPPLEMENTAL
        actions = [{**a, "yaw": None} for a in frozen_actions] if supplemental else frozen_actions
        v1_actions = encode(actions, yaw, max_ticks)
        if v1_actions is None or len(v1_actions) != case["landing"]["ticks"]:
            raise ValueError(f"invalid v1 witness input: {cid}")
        with closing(M6B2["make_batch"]([cid], courses, config, resources)) as batch:
            rows = iter(v1_actions)
            result = M6B2["evaluate_batch"](batch, [cid], lambda _obs: np.array([next(rows)]), world_seed)
        if result["outcomes"] != {"success": 1} or result["mean_length"] != len(v1_actions) or result["mean_return"] != 1:
            raise ValueError(f"v1 witness failed native landing replay: {cid}")
        case["v1_replay"] = {
            "source": "fixed_look_projection" if supplemental else "frozen_witness",
            "ticks": len(v1_actions),
            "trace_sha256": result["trace_sha256"],
        }
        if supplemental:
            case["v1_replay"]["actions"] = v1_actions
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(output / "selection.json", {
        "schema": 1, "split": "training", "manifest_sha256": manifest_hash, "witnesses_sha256": witness_hash,
        "excluded_original_course": original, "witness_world_seed": world_seed, "courses": selected,
        "rule": "Keep M6b3 order, then remaining directly compatible frozen witnesses in ID order, excluding "
                "the original retention course. Add three native v1 replays of frozen buttons at fixed look "
                "to cover longer gaps, three offsets and different platform dimensions.",
        "schedule": "Keep the M6b3 initial assignments. Partition the added courses by seeded shuffle so each "
                    "slot has two straight and two diagonal layouts. At terminal reset choose the course with "
                    "the fewest applied ticks in that slot, breaking ties by pool order.",
        "slot_pools": slot_pools(selected, config["seed"]),
    })


def configuration():
    config = read_json(PLAN / "config.json")
    selection = read_json(PLAN / "selection.json")
    cases = selection["courses"]
    ids = [case["id"] for case in cases]
    prior = M6B2["configuration"](True)
    if (config != controlled_config(prior, ids) or ids[:SLOTS] != prior["training_ids"]
            or len(set(ids)) != 32 or len({case["geometry_sha256"] for case in cases}) != 32
            or selection["slot_pools"] != slot_pools(cases, config["seed"])):
        raise ValueError("expected the predeclared 32-course plan with unchanged M6b3 PPO settings")
    return config, selection["slot_pools"]


class RotatingCourseEnv(ParkourVecEnv):
    """Present eight ordered slots over a pool of resident, masked native worlds."""

    def __init__(self, batch, ids, pools, *, initial_ticks=None):
        self.course_ids = tuple(ids)
        indices = {cid: index for index, cid in enumerate(ids)}
        self.pools = [[indices[cid] for cid in pool] for pool in pools]
        if (len(pools) != SLOTS or any(len(pool) != 4 for pool in pools)
                or sorted(index for pool in self.pools for index in pool) != list(range(batch.num_envs))):
            raise ValueError("expected eight disjoint pools of four native worlds")
        self.course_slots = {index: slot for slot, pool in enumerate(self.pools) for index in pool}
        self.active = None
        self.done = np.zeros(len(pools), dtype=bool)
        self.world_seed = None
        self.initial_ticks = np.zeros(batch.num_envs, dtype=np.int64)
        if initial_ticks is not None:
            self.initial_ticks[:] = [initial_ticks[cid] for cid in ids]
        self.total_ticks = self.initial_ticks.copy()
        self.native_actions = np.zeros((batch.num_envs, len(batch.single_action_space.nvec)), dtype=np.int64)
        super().__init__(batch, num_envs=len(pools))

    def start_window(self):
        super().start_window()
        self.window_start_ticks = self.total_ticks.copy()
        self.course_outcomes = [Counter() for _ in self.course_ids]
        self.course_returns = np.zeros(len(self.course_ids))
        self.course_lengths = np.zeros(len(self.course_ids), dtype=np.int64)

    def _reset_batch(self, *, seed=None, mask=None):
        if mask is None:
            if seed is not None:
                self.world_seed = seed
            self.active = np.array([pool[0] for pool in self.pools])
            self.total_ticks[:] = self.initial_ticks
            self.start_window()
            mask = np.ones(self.num_envs, dtype=bool)
        elif not mask.any() or not np.array_equal(mask, self.done):
            raise ValueError("course rotation requires a terminal reset")
        observations = info = None
        native_mask = np.zeros(self.batch.num_envs, dtype=bool)
        for slot in np.flatnonzero(mask):
            index = min(self.pools[slot], key=self.total_ticks.__getitem__)
            self.active[slot] = index
            native_mask[index] = True
            # ParkourBatch adds the native index to its seed. Keep the original
            # M6b3 world seed for this logical slot even when its course changes.
            base_seed = None if self.world_seed is None else (self.world_seed + int(slot) - index) % (2**64)
            observations, info = self.batch.reset(seed=base_seed, mask=native_mask)
            native_mask[index] = False
        self.done.fill(False)
        return observations[self.active], {key: value[self.active] for key, value in info.items()}

    def _step_batch(self, actions):
        if self.active is None:
            raise RuntimeError("reset before stepping")
        active_mask = np.zeros(self.batch.num_envs, dtype=bool)
        active_mask[self.active] = True
        self.native_actions[self.active] = actions
        obs, rewards, terminated, truncated, info = self.batch.step(self.native_actions, active=active_mask)
        self.total_ticks[self.active] += 1
        self.done = (terminated | truncated)[self.active]
        return (obs[self.active], rewards[self.active], terminated[self.active], truncated[self.active],
                {key: value[self.active] for key, value in info.items()})

    def step_wait(self):
        applied_courses = self.active.copy() if self.active is not None else None
        observations, rewards, done, infos = super().step_wait()
        for slot, (index, info) in enumerate(zip(applied_courses, infos, strict=True)):
            info["course_id"] = self.course_ids[index]
            if done[slot]:
                self.course_outcomes[index][info["status"]] += 1
                self.course_returns[index] += info["episode"]["r"]
                self.course_lengths[index] += info["episode"]["l"]
                self.reset_infos[slot]["course_id"] = self.course_ids[self.active[slot]]
        return observations, rewards, done, infos

    def reset(self):
        observations = super().reset()
        for index, info in zip(self.active, self.reset_infos, strict=True):
            info["course_id"] = self.course_ids[index]
        return observations

    def course_report(self):
        report = {}
        for index, cid in enumerate(self.course_ids):
            outcomes = self.course_outcomes[index]
            episodes = outcomes.total()
            report[cid] = {
                "slot": self.course_slots[index], "ticks": int(self.total_ticks[index] - self.window_start_ticks[index]),
                "episodes": episodes, "outcomes": dict(outcomes),
                "mean_return": float(self.course_returns[index]) / episodes if episodes else None,
                "mean_length": int(self.course_lengths[index]) / episodes if episodes else None,
            }
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", type=Path, default=ROOT / "target/release/parkour-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
        if name == "evaluate":
            command.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    M6B2["TRAINER"]["configure_runtime"]()
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    resources = M6B2["Resources"](resource_dir)
    if args.command == "select":
        select(args.output, resources, args.exporter)
        return
    config, pools = configuration()
    if args.command == "train":
        def make_env(batch):
            return RotatingCourseEnv(batch, config["training_ids"], pools)

        M6B2["train"](args.output, None, config, resources, resource_dir, args.exporter,
                      plan=PLAN, slots=SLOTS, make_env=make_env)
    else:
        M6B2["evaluate"](args.run.resolve(), args.output, config, resources, resource_dir, args.exporter,
                         plan=PLAN, slots=SLOTS)


if __name__ == "__main__":
    main()
