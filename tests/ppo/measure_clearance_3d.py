"""Measure paired native-tick and route observation throughput from the repo root."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from horizon_parkour.research.route_policy import CLEARANCE_3D_LAYOUTS, RoutePolicyBatch
from horizon_parkour.research.voxel_observation import VOXEL_LAYOUT


def measure(definition, layout, slots, cycles):
    batch = RoutePolicyBatch(definition, slots, layout=layout, variable_holds=False,
                             hop_ticks=80, fall_below_y=-64.)
    with closing(batch):
        actions = np.tile(batch.neutral_action, (slots, 1))
        batch.reset(seed=17)
        batch.step(actions)
        start = perf_counter()
        for cycle in range(cycles):
            batch.reset(seed=18 + cycle)
            for tick in range(60):
                actions[:, 5] = 6 if tick % 2 == 0 else 3
                batch.step(actions)
        return batch.native_ticks - slots, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path,
                        default=Path("fixtures/courses/night/development/canyon-serpentine.json"))
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--base-layout", choices=("clearance", *CLEARANCE_3D_LAYOUTS), default="clearance")
    parser.add_argument("--compare-layout", choices=(*CLEARANCE_3D_LAYOUTS, VOXEL_LAYOUT), default="clearance_3d")
    args = parser.parse_args()
    if min(args.slots, args.cycles, args.repetitions) <= 0:
        parser.error("slots, cycles and repetitions must be positive")
    if args.base_layout == args.compare_layout:
        parser.error("choose two distinct layouts")
    definition = args.course.read_text(encoding="utf-8")
    rates = {args.base_layout: [], args.compare_layout: []}
    for repeat in range(args.repetitions):
        ordered_layouts = rates if repeat % 2 == 0 else reversed(rates)
        for layout in ordered_layouts:
            ticks, seconds = measure(definition, layout, args.slots, args.cycles)
            rates[layout].append(round(ticks / seconds, 2))
    medians = {layout: median(values) for layout, values in rates.items()}
    print(json.dumps({"course": str(args.course), "slots": args.slots, "ticks_per_repeat": ticks,
                      "samples_ticks_per_second": rates, "median_ticks_per_second": medians,
                      "throughput_ratio": medians[args.compare_layout] / medians[args.base_layout]}, indent=2))


if __name__ == "__main__":
    main()
