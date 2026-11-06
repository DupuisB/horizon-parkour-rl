# M4b batch stepping and scaling

## Batch contract and correctness

`ParkourEnvironmentSet::step_batch(&[PlayerAction])` advances one Horizon controlled tick per slot in ascending environment ID order and returns an owned `Vec<StepResult>` in that order. It checks the action count, episode state and yaw before advancing any slot. The single-slot `step` and `reset` APIs remain available between batches, including when one slot finishes before the others. A native tick error returns the completed prefix and the failing slot ID. The failed slot must be reset. [API and recovery rules](ENVIRONMENT.md#synchronous-batch-stepping).

The three new automated tests run under `./scripts/verify.sh --horizon`. The trajectory test compares 6,144 batched ticks against individual stepping in reverse ID order across three 512-round replays. It also compares one interleaved individual step per replay. It checks full results and the existing M3 native movement snapshot, including position and velocity bits, ground and collision state, input and sprint/jump history, health clocks and world RNG state. Two slots receive identical inputs, other slots use different inputs, and one is reset partway through each replay. The rejection tests snapshot all slots around wrong counts, invalid yaws and a finished middle slot, then confirm stepping can resume. They cover empty batches, success, falling failure and time-limit truncation.

## Workloads

The benchmark uses fixed, benchmark-only layouts built from the original gap and explicit ranges of stone blocks. The timed scripts start at the same spawn and each wave lasts 64 ticks. The goal is beyond the timed segment and each slot is checked for truncation at the end of every wave.

| Layout | Block placements per slot | Occupied chunk columns per slot | Timed trajectory |
| --- | ---: | ---: | --- |
| Short | 18 | 1 | Jump the first gap, release input after tick 20 and settle on the second platform. A third platform sits beyond another gap. |
| Long | 104 | 4 | Jump the same gap, continue sprinting over a chunk boundary and jump again on the long deck. Three further platforms extend the course to Z = 59. |
| Walls | 186 | 6 | Use the long script and floor with a two-block-high stone corridor and a barrier at Z = 17. The scripted second jump hits the ceiling and the sprint hits the barrier. |
| Large | 8,296 | 20 | Use the long route and add two 64 × 64 stone surfaces in two vertical sections across 16 distant columns. The route stays clear of the added geometry. |
| Mixed | 18 to 8,296 | 1 to 20 | Cycle short, long, walls and large by slot ID, including their corresponding actions. At size 1 this reduces to short. |

The untimed first wave verifies truncation and a grounded final state on each route, checks progress beyond the first gap or chunk boundary as applicable, and checks that the wall course records horizontal and ceiling contacts. Long versus large holds local geometry and inputs fixed to isolate extra resident terrain. Long versus walls changes nearby geometry and therefore the movement trajectory. Short and long also use different action mixes.

## Method

The benchmark ran on an Intel Core Ultra 7 255H pinned to logical CPU 0 under x86-64 WSL2 (kernel 6.18.33.1), with Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, release opt-level 3, thin LTO, one codegen unit and the system allocator (glibc 2.43). Use the prepared Minecraft 26.3 bundle described in the integration guide. [Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```bash
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
out=$(mktemp -d)
for run in 1 2; do
  if [[ $run == 1 ]]; then
    layouts=(short long walls large mixed)
    counts=(1 16 128 512 1024)
    first=batch
  else
    layouts=(mixed large walls long short)
    counts=(1024 512 128 16 1)
    first=individual
  fi
  for layout in "${layouts[@]}"; do
    for count in "${counts[@]}"; do
      PARKOUR_BENCH_LAYOUT=$layout PARKOUR_BENCH_COUNT=$count PARKOUR_BENCH_FIRST=$first \
        taskset -c 0 cargo test --release --locked --features horizon --lib \
        environment::tests::benchmark_batch::benchmark_batch_scaling -- --exact --ignored --nocapture \
        > "$out/$run-$layout-$count.log" 2>&1 || exit 1
    done
  done
done
```

Each process loads one bundle and builds one set. Both paths run the same precomputed actions on that set and reset at the start of each wave. Individual calls use ascending IDs and consume each result immediately with `black_box`. Batch calls pass the returned vector to `black_box` and drop it inside the timing. Each path warms up with at least 10,000 aggregate steps after the route check. Four paired samples alternate path order in each process. Each path in a pair executes at least 100,000 aggregate ticks, rounded up to a whole wave (100,032 to 131,072 ticks). Step time includes validation, physics and returning results. It excludes reset, action preparation and the post-wave assertions. Reset time measures the individual reset loop separately, including returning each reset observation.

The paired batch-call delta divides the difference in paired step times by the number of synchronous calls. It compares each batch with a loop of the same number of individual steps. It includes whole-batch validation, vector construction and destruction, and any effects of the extra pass on locality. Timing does not separate these costs. A positive delta means batch took longer. Throughput and paired delta are medians with min–max ranges over eight pairs per configuration. Aggregate ticks/s counts every slot's tick. Divide by the slot count for the effective ticks/s of any one slot in this lockstep workload.

Set initialization starts with the bundle, courses, slot specs and action arrays already prepared. It includes each slot's course validation, world and player construction and spawn collision check. Warm process RSS comes from `/proc/self/smaps_rollup` after both paths have warmed up. The allocator reading is glibc `mallinfo2` (`uordblks + hblkhd`), which estimates in-use bytes including allocator overhead and some retained memory. Its deltas subtract a before-set sample from the same process. The set remains alive at both the initialized and warm measurements. RSS and allocator numbers are process-level measurements, and the allocator can reuse pages already resident from resource loading. Initialization and memory are medians over two processes.

## Measurements

All 50 processes passed their route and episode checks. The 200 timed pairs covered 45,521,920 physics ticks across both paths. Median bundle load and binding time was 1,055.7 ms (956.2 to 1,182.7 ms). Median RSS was 3.49 MiB before bundle load and 71.72 MiB before set construction. The before-set range was 71.47 to 71.89 MiB.

### Throughput and batch latency

| Layout | Slots | Batch aggregate k ticks/s | Individual aggregate k ticks/s | Batch µs/call | Paired Δ µs/call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 272.6 (262.1 to 293.4) | 271.0 (262.5 to 296.0) | 3.67 | +0.01 (-0.16 to +0.19) |
| Short | 16 | 280.1 (264.9 to 297.2) | 285.4 (256.8 to 300.5) | 57.13 | +0.33 (-3.29 to +4.48) |
| Short | 128 | 275.5 (255.5 to 300.4) | 281.5 (262.6 to 298.8) | 464.56 | -2.30 (-19.95 to +43.01) |
| Short | 512 | 272.6 (262.3 to 275.1) | 265.1 (247.3 to 286.1) | 1877.98 | -42.30 (-128.34 to +93.95) |
| Short | 1,024 | 229.0 (223.0 to 247.1) | 249.1 (213.5 to 272.2) | 4470.93 | +300.48 (-332.54 to +628.97) |
| Long | 1 | 294.7 (269.9 to 302.9) | 297.6 (278.0 to 313.8) | 3.39 | +0.07 (-0.15 to +0.26) |
| Long | 16 | 298.8 (282.2 to 321.5) | 303.5 (288.9 to 315.8) | 53.55 | +0.11 (-3.82 to +4.88) |
| Long | 128 | 290.8 (279.3 to 297.0) | 298.7 (262.0 to 317.3) | 440.12 | +8.93 (-30.29 to +29.52) |
| Long | 512 | 272.7 (252.0 to 285.7) | 270.9 (249.7 to 287.2) | 1877.54 | -15.03 (-144.91 to +103.06) |
| Long | 1,024 | 228.1 (217.2 to 281.3) | 243.5 (219.6 to 268.3) | 4490.60 | +229.51 (-176.10 to +625.96) |
| Walls | 1 | 223.4 (212.6 to 238.2) | 222.0 (212.9 to 234.7) | 4.48 | -0.06 (-0.25 to +0.10) |
| Walls | 16 | 224.4 (206.6 to 237.2) | 216.1 (205.0 to 231.8) | 71.32 | -1.35 (-4.42 to +1.17) |
| Walls | 128 | 205.9 (197.7 to 221.9) | 207.1 (201.4 to 235.2) | 621.97 | +9.39 (-6.97 to +32.74) |
| Walls | 512 | 183.3 (160.3 to 194.5) | 192.7 (161.3 to 210.9) | 2793.19 | +137.91 (-0.71 to +210.25) |
| Walls | 1,024 | 159.6 (140.7 to 195.9) | 161.0 (144.0 to 189.4) | 6416.02 | -36.24 (-756.64 to +1248.84) |
| Large | 1 | 294.5 (279.4 to 308.8) | 292.0 (276.8 to 309.5) | 3.40 | -0.04 (-0.22 to +0.18) |
| Large | 16 | 306.7 (288.3 to 322.1) | 300.7 (295.3 to 312.8) | 52.16 | +0.23 (-2.93 to +2.26) |
| Large | 128 | 291.1 (278.5 to 295.8) | 290.4 (279.0 to 311.1) | 439.77 | +3.85 (-13.50 to +21.35) |
| Large | 512 | 274.7 (256.6 to 293.7) | 276.6 (261.5 to 292.2) | 1863.63 | -8.85 (-183.10 to +161.62) |
| Large | 1,024 | 228.1 (212.3 to 264.6) | 223.9 (203.1 to 259.9) | 4492.23 | -139.49 (-767.95 to +386.66) |
| Mixed | 1 | 283.6 (278.5 to 295.8) | 284.0 (271.4 to 301.3) | 3.53 | +0.03 (-0.19 to +0.23) |
| Mixed | 16 | 260.5 (245.6 to 275.2) | 261.3 (247.8 to 276.1) | 61.43 | -0.23 (-1.94 to +1.04) |
| Mixed | 128 | 255.0 (246.4 to 277.2) | 254.7 (244.1 to 278.7) | 501.98 | +3.54 (-8.05 to +20.48) |
| Mixed | 512 | 234.1 (205.5 to 256.2) | 239.6 (206.7 to 256.0) | 2187.35 | +44.14 (-188.28 to +157.81) |
| Mixed | 1,024 | 209.3 (162.1 to 236.8) | 229.2 (187.5 to 251.9) | 4892.42 | +403.48 (-153.70 to +882.41) |

### Construction, reset and memory

| Layout | Slots | Set init ms | Reset µs/slot | Warm RSS MiB | Allocator Δ init / warm MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 0.050 | 1.77 (1.33 to 1.94) | 71.86 | 0.016 / 0.271 |
| Short | 16 | 0.132 | 1.76 (1.15 to 2.02) | 71.95 | 0.244 / 0.535 |
| Short | 128 | 0.729 | 2.32 (1.86 to 2.88) | 71.88 | 2.022 / 2.529 |
| Short | 512 | 2.709 | 2.05 (1.76 to 2.60) | 71.85 | 8.145 / 9.397 |
| Short | 1,024 | 5.140 | 2.12 (1.74 to 3.10) | 71.89 | 16.305 / 18.547 |
| Long | 1 | 0.067 | 1.61 (1.24 to 1.93) | 71.85 | 0.019 / 0.279 |
| Long | 16 | 0.247 | 1.45 (1.14 to 1.72) | 71.84 | 0.370 / 0.662 |
| Long | 128 | 1.806 | 2.36 (1.84 to 3.09) | 71.86 | 3.092 / 3.609 |
| Long | 512 | 5.854 | 2.16 (1.86 to 2.53) | 71.94 | 12.414 / 13.719 |
| Long | 1,024 | 13.204 | 2.25 (1.94 to 2.39) | 71.86 | 24.839 / 27.188 |
| Walls | 1 | 0.081 | 1.36 (1.19 to 1.48) | 71.88 | 0.029 / 0.286 |
| Walls | 16 | 0.389 | 1.60 (1.37 to 1.98) | 71.84 | 0.522 / 0.811 |
| Walls | 128 | 3.162 | 2.35 (1.82 to 2.91) | 71.94 | 4.321 / 4.827 |
| Walls | 512 | 9.736 | 2.43 (2.10 to 2.57) | 71.88 | 17.326 / 18.577 |
| Walls | 1,024 | 21.397 | 2.41 (1.78 to 2.72) | 72.70 | 34.665 / 36.909 |
| Large | 1 | 0.492 | 1.55 (1.29 to 1.91) | 71.80 | 0.103 / 0.358 |
| Large | 16 | 7.312 | 1.67 (1.31 to 1.92) | 71.89 | 1.627 / 1.917 |
| Large | 128 | 61.177 | 2.53 (1.94 to 2.88) | 71.97 | 13.243 / 13.759 |
| Large | 512 | 234.404 | 2.23 (1.88 to 2.42) | 76.85 | 53.037 / 54.338 |
| Large | 1,024 | 486.536 | 2.42 (1.87 to 2.90) | 131.65 | 106.094 / 108.442 |
| Mixed | 1 | 0.053 | 1.38 (1.16 to 1.66) | 71.93 | 0.015 / 0.269 |
| Mixed | 16 | 1.970 | 1.74 (1.35 to 2.10) | 71.98 | 0.688 / 0.980 |
| Mixed | 128 | 15.962 | 2.24 (1.78 to 2.62) | 71.98 | 5.650 / 6.165 |
| Mixed | 512 | 62.883 | 2.45 (1.74 to 2.84) | 71.88 | 22.710 / 23.991 |
| Mixed | 1,024 | 124.323 | 2.31 (1.81 to 3.07) | 72.73 | 45.453 / 47.752 |

The following endpoint slopes divide the increase between size 1 and 1,024 by 1,023 additional slots. The final column uses only 512 to 1,024 to show the change once the largest sets outgrow the resident pages available for reuse. The mixed size-1 endpoint contains only a short slot.

| Layout | Init KiB/slot | Warm KiB/slot | Warm RSS KiB/slot | Warm RSS 512→1,024 KiB/slot |
| --- | ---: | ---: | ---: | ---: |
| Short | 16.3 | 18.3 | 0.0 | 0.1 |
| Long | 24.8 | 26.9 | 0.0 | -0.2 |
| Walls | 34.7 | 36.7 | 0.8 | 1.6 |
| Large | 106.1 | 108.2 | 59.9 | 109.6 |
| Mixed | 45.5 | 47.5 | 0.8 | 1.7 |

## Scaling implications

- **One core supports the tested sets.** At 1,024 slots, batch medians ranged from 159.6 to 229.0 k aggregate ticks/s, or about 156 to 224 ticks/s per slot. One call advanced all slots in about 4.5 to 6.4 ms. A full reset loop cost about 2.2 to 2.5 ms and was timed separately. The mixed median fell from 255.0 k aggregate ticks/s at 128 slots to 209.3 k at 1,024 slots. Individual mixed stepping also slowed, from 254.7 to 229.2 k. Additional slots grow the batch and reduce effective ticks/s per slot on one core. Results establish feasibility through 1,024 slots. Several thousand compact worlds look plausible from the memory slope, with lower per-slot rates and higher call latencies. Those counts remain unmeasured.
- **Nearby contact costs more tick time in this workload.** Walls produced about 30% lower median batch throughput than long at 1,024 slots, with a similar gap on the individual path. The wall comparison includes the movement and sprint behavior caused by the obstacles. Large and long both measured 228.1 k aggregate batch ticks/s at 1,024, and their batch ranges overlap at every count. Their matched local route isolates the cost of the extra remote terrain. Horizon's resident block queries look up chunks and sections by position, which is consistent with nearby contacts affecting throughput more strongly than distant block count here. The separate reference CPU profile also found collision scanning to be its largest sampled function. The measurements here give end-to-end timings. [Ownership audit](INDEPENDENT_ENVIRONMENTS.md#ownership-at-the-pinned-horizon-revision), [reference baseline](BASELINE.md).
- **Duplicated terrain matters for larger repeated layouts.** Short adds about 18 KiB of warm allocator footprint per slot. Large adds about 108 KiB, compared with about 27 KiB for long with the same local route. At 1,024 slots, the extra 8,192 remote placements raised initialization from about 13 to 487 ms and the warm allocator delta by about 81 MiB. Warm RSS at that size was 131.65 MiB for large and 71.86 MiB for long. For smaller sets, previously resident pages absorbed much of the slot allocation and the allocator slope captures the increase more clearly. The roughly 81 KiB per slot difference between large and long includes populated sections, column storage and world bookkeeping. Sharing immutable populated chunks across copies of the same large layout could save a meaningful portion of that footprint and some construction work. The experiment did not isolate how much is shareable. At 4,096 large slots, a linear allocator projection is roughly 430 MiB of slot-related memory, plus fixed process costs.
- **Batch overhead is workload-dependent at the largest size.** At 1,024 slots, the short, long and mixed median paired deltas were about +0.30, +0.23 and +0.40 ms per call, respectively. For mixed, the median of paired elapsed-time ratios was about 9.5% above individual stepping. All five delta ranges at 1,024 cross zero, and the wall and large medians favor batch. At 128 mixed slots the median delta was +3.54 µs on a roughly 502 µs batch call. The measurements support treating the extra batch pass and result allocation as a secondary cost that can matter at the largest count. There is insufficient evidence for a universal penalty or for attributing it to any one allocation or cache effect.

After M4b review, proceed to M5 with independent worlds and the synchronous batch API. Track occupied columns, block placements and layout reuse as course sizes grow. For a later initial training run, 128 slots give roughly the same aggregate rate as smaller mixed sets with shorter calls and lower memory than 1,024. Use a measured training budget to decide when to profile result handling or prototype immutable geometry sharing. The current measurements provide no optimization prerequisite for a small initial training experiment.

## Remaining correctness scope

The evidence covers same-build replays on the prepared static stone and cobblestone bundle. The batch test exercises input preflight and all three ordinary episode endings. Native tick fault recovery is specified but has yet to be exercised with an induced Horizon error. Callers must use the completed prefix to recover from a native failure in the middle of a batch. Replays across other platforms, resource bundles or installed native mod hooks remain unverified. The benchmark routes validate the timed segments, while reachability of the later platforms and goals is outside those checks. M3's full vanilla local-player parity question for minor wall contact and sprint state remains open.

## Verification and provenance

M4a acceptance was recorded in `34459987ce32a9d70fe1a211339d93f613cf9ecc`. The API and correctness tests are at `a0ada3415dc08331a0caf8d629b4d141df88ee7b`, and the measured benchmark source is at `6abd8a221b15c6b189b6a0c34ef64038596c00f5`.

The checks ran from the project root with the Zig wrapper on PATH and the prepared launcher bundle.

```bash
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --lib environment::tests::batch -- --nocapture
cargo test --locked --features horizon --test horizon_movement --test parkour_environment -- --nocapture
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
taskset -c 0 ./scripts/benchmark.sh 1 1
git diff --exit-code be743859783a6cdab447aca9761671be7fa61858 -- \
  Cargo.toml Cargo.lock tests/horizon_movement.rs tests/parkour_environment.rs \
  src/environment/tests/independence.rs src/environment/tests/validation.rs
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short
git diff --check
```

Setup passed the C compile and link probe. Plain verification passed 18 correctness tests. Horizon verification passed 39 correctness tests, including the M2, M3 and M4a regressions, and skipped three opt-in benchmarks. Both modes passed the tooling failure checks. The focused batch and integration commands passed three and 11 tests, respectively. All six prepared resource hashes matched. The separate baseline executable passed its 64-tick movement and replay smoke checks. The source diff check passed and the reference Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. Standalone vanilla oracle evidence is carried forward from M3. [M3 evidence](PHYSICS_VALIDATION.md#vanilla-evidence).

During development, the first release harness build failed at action array type inference. The first mixed 16-slot smoke run also detected that its initial barrier placement was beyond the timed route. The matrix used an explicit action array type and a barrier inside the route. The release linker reported that it ignored the deprecated optimization setting `1`. A hardware-counter probe with `LD_LIBRARY_PATH=/tmp/horizon-audit-tools/lib /tmp/horizon-audit-tools/bin/perf stat -e cycles,instructions,cache-misses true` exited 1 because the WSL guest does not expose the requested events.
