# M5b2 single-jump calibration and benchmark

## Sweep

The sweep used the M5a generator at `be354c4985198ef8ed8d4606c0661cd3f00e1d19`, the M5b1 controller at `b006deae08d6fc57dc140ffbd601d6b52cbc91b3`, and Horizon at `41f822b659789780f58d32c63ddfb6887ea1b8bf` with the prepared Minecraft Java 26.3 tables. Each layout has two level platforms at block Y = 63. The standard spawn is at `(0.5, 64, 0.5)`, facing +Z, with zero pitch and the environment's default initial velocity. The search budget is 128 attempts per case, with search seed `20261106`, world seed 42, a 40-tick episode limit and a fall threshold of Y = 60. The controller and its timing follow M5b1. [Search and landing rules](REACHABILITY.md#search-and-classification).

The base sweep crosses empty Z gaps of 1–6 rows with signed X shifts of −4 through +4 blocks between platform origins. For the dimension profiles, scan seeds 0 through 999 in ascending order using a one-row gap and a one-block shift magnitude. Keep the first 16 seeds of each sign with globally distinct `(start width, start depth, goal width, goal depth)` tuples. Seed 32 filled the last quota. The generator samples each dimension from 1–5 blocks, and all five values occur for each dimension in the retained profiles. Reuse the same seeds and therefore the same dimensions at every gap and every magnitude for their sign. At zero shift, use both seed groups. Each nonzero signed gap/shift cell has 16 layouts, and each zero-shift cell has 32. The sign groups use different dimension profiles.

Of **960 distinct layouts**, **433** produced a witness and **527** were unresolved. The base sweep used 73,656 attempts and 8.61 s of summed search time. Including the 180 matched spawn variants, 536 of 1,140 initial-state cases produced witnesses, 604 were unresolved, and 85,536 attempts took 10.07 s of summed search time. Search time includes environment creation and the fresh exact replay for a success. The primary command took 11.275 s wall time including resources, perturbation replays and output. Unresolved cases reached the attempt budget. Attempt counts describe this controller, candidate ordering and budget.

| Empty Z rows | −4 | −3 | −2 | −1 | 0 | +1 | +2 | +3 | +4 | Witnessed / tested | Total attempts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 14 | 15 | 16 | 32 | 16 | 15 | 15 | 15 | 147 / 160 | 2,870 |
| 2 | 8 | 12 | 14 | 16 | 32 | 16 | 15 | 15 | 9 | 137 / 160 | 4,486 |
| 3 | 7 | 8 | 14 | 16 | 32 | 14 | 11 | 9 | 2 | 113 / 160 | 8,233 |
| 4 | 3 | 3 | 5 | 7 | 16 | 2 | 0 | 0 | 0 | 36 / 160 | 17,107 |
| 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 160 | 20,480 |
| 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 160 | 20,480 |

Four-row gaps sharply reduced the controller's coverage, particularly for positive shifts. A positive shift moves the near goal edge away from the spawn's X = 0.5 column, while some negative shifts still leave that column aligned with the goal. The sign groups also differ in their dimension profiles. The controller found a few witnesses at shift magnitude 4 with gaps 1–4, including 15/16 at gap 1 and shift +4 versus 2/16 at gap 3 and shift +4. The five- and six-row layouts remain unresolved under this budget.

Dimension results below pool the 480 base layouts at gaps 2–4. Values are witnessed/tested. Each column groups by one dimension across the sampled values of the other dimensions.

| Platform dimension | 1 block | 2 blocks | 3 blocks | 4 blocks | 5 blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start X width | 77/120 | 62/105 | 26/45 | 78/150 | 43/60 |
| Start Z depth | 52/90 | 81/120 | 57/75 | 42/60 | 54/135 |
| Goal X width | 74/150 | 52/90 | 62/90 | 21/45 | 77/105 |
| Goal Z depth | 37/90 | 38/60 | 44/60 | 84/135 | 83/135 |

For straight four-row gaps, start depths 2–4 yielded 16/17 witnesses, while depths 1 and 5 yielded 0/15 combined. For three- and four-row diagonals at shift magnitudes 2–3, goal depth 1 yielded 3/24 witnesses and depths 2–5 yielded 47/104. Goal width 1 yielded 10/40 in that group, while width 5 yielded 18/28. Dimensions vary together within the profiles, so these are controller-specific associations.

### Spawn, orientation and launch

For each gap 2–4 and each shift −3, −2, 0, +2 and +3, take the first four base layouts with start width ≥2 and depth ≥3. On each of these 60 layouts, rerun search after changing one spawn parameter. The matched standard spawns yielded 34/60 witnesses in 4,252 attempts.

| Initial-state variant | Witnessed | Unresolved | Gained / lost vs. matched standard spawn | Attempts | Search s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start 0.5 block from front edge along Z | 36 | 24 | 7 / 5 | 3,680 | 0.29 |
| Start centered across platform X | 35 | 25 | 5 / 4 | 3,825 | 0.56 |
| Start at yaw +15° | 32 | 28 | 4 / 6 | 4,375 | 0.61 |

The short-runway probe reduced the spawn-to-edge distance from 2.5–4.5 blocks to 0.5. It yielded 20/20 witnesses at gap 2 (standard 17/20), 16/20 at gap 3 (standard 14/20) and 0/20 at gap 4 (standard 3/20). Its successful witnesses traveled a median 0.66 block along Z before pressing jump, compared with 3.07 blocks among matched standard-spawn successes. Centering X and changing yaw altered which layouts the controller solved, with small net changes in coverage. In this search, spawn and yaw also affect candidate headings, so the matched changes measure the combined response of the initial state and controller.

The archive records the Z displacement from spawn to the pre-press feet center and the signed Z distance from that center to the start platform's front edge. Across standard-spawn successes, the median displacements were 1.17 blocks of run-up and 0.35 block of distance remaining. Basic straight and longer straight median run-ups were 1.17 and 2.55 blocks, with 0.63 and −0.31 blocks remaining, respectively. Negative remaining distances place the feet center beyond the block edge. The pre-press observation reported grounded and the press tick raised the feet on all 536 successful traces, including all 200 benchmark witnesses.

## Task categories and split counts

Each row covers standard-spawn layouts. Diagonal shift magnitudes use the platform origins, so some placements overlap in X. These groups are preliminary curriculum categories.

| Category | Gap / shift magnitude (blocks) | Layouts | Witnessed | Unresolved | Attempts, all | Successful attempts mean / median / p95 / max | Search s | Training / validation / evaluation |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Basic straight | Gap 1–2, shift 0 | 64 | 64 | 0 | 346 | 5.41 / 3 / 16 / 20 | 0.05 | 32 / 4 / 4 |
| Longer straight | Gap 3–4, shift 0 | 64 | 48 | 16 | 2,917 | 18.10 / 12 / 76 / 76 | 0.35 | 24 / 3 / 3 |
| Basic diagonal | Gap 1–2, shift 1–2 | 128 | 123 | 5 | 1,497 | 6.97 / 2 / 26 / 102 | 0.22 | 48 / 6 / 6 |
| Extended diagonal | Gap 2 with shift 3, or gap 3–4 with shift 1–3 | 224 | 116 | 108 | 16,612 | 24.03 / 12 / 98 / 122 | 1.96 | 56 / 7 / 7 |
| Outside initial groups | Remaining cells | 480 | 82 | 398 | 52,284 | 16.34 / 5 / 58 / 122 | 6.03 | 0 / 0 / 0 |

The median and p95 use sorted successful attempts at ranks ⌈0.5N⌉ and ⌈0.95N⌉. Among the 200 benchmark courses, median/p95 successful attempts are 4/16, 13/76, 2/26 and 13/98 in category order. The counts and time describe controller effort. Relative RL difficulty remains unmeasured.

## Witness robustness

For each category, sort its training witnesses by (attempt count, geometry hash) and take eight evenly spaced ranks, including both endpoints. Run the recorded tick inputs with single-axis horizontal offsets of ±0.05 and ±0.15 blocks, initial yaw offsets of ±2° and ±5°, and four joint corners at each scale. The joint offsets use every sign pair for X/Z and assign negative yaw when the signs agree, positive when they differ. Initial Y, pitch, velocity, world seed, physics and tick timing were fixed. The current public reset uses Horizon's default momentum, so initial momentum was outside these probes.

A trial counts as a success if Horizon reports a landing within the original sequence of actions. Replay stops at the last recorded action, so a delayed landing beyond that prefix counts as a miss. The yaw-only replays retained all landings because the controller settles without movement before issuing an absolute approach yaw. The +15° search probe instead affects which candidates the controller considers.

| Category | ±0.05 block only | ±2° yaw only | Small joint | ±0.15 block only | ±5° yaw only | Large joint | Witnesses passing all 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic straight | 29/32 | 16/16 | 26/32 | 26/32 | 16/16 | 22/32 | 4/8 |
| Longer straight | 26/32 | 16/16 | 21/32 | 23/32 | 16/16 | 17/32 | 2/8 |
| Basic diagonal | 32/32 | 16/16 | 32/32 | 31/32 | 16/16 | 30/32 | 7/8 |
| Extended diagonal | 31/32 | 16/16 | 30/32 | 24/32 | 16/16 | 17/32 | 3/8 |
| Total | 118/128 | 64/64 | 109/128 | 104/128 | 64/64 | 86/128 | 16/32 |

Overall, 545/640 replays landed (85.2%). All 16 witnesses that missed a perturbation still land on exact replay from their recorded initial state. The lowest per-witness result in the sample was 10/20. The effort-rank sample describes these specific recorded trajectories and offsets. Robustness outside the sampled offsets remains unmeasured.

For the first training experiment, start with **35% basic straight, 15% longer straight, 35% basic diagonal and 15% extended diagonal**, sampling uniformly within each training group. This gives most exposure to the short-gap groups with high witnessed coverage and leaves 30% for the longer or larger-offset tasks. Use the frozen validation set for iteration and the evaluation set for the final comparison. The witness files are simulator evidence and should be excluded from policy inputs unless testing imitation learning explicitly.

## Frozen benchmark and evidence

The files under [benchmark/m5b2-v1](../benchmark/m5b2-v1) contain the complete recipe, stable references and exact split membership. Each JSONL line is a record.

- `config.json` pins the generator and simulator revisions, configuration, sampling bounds, controller and attempt budget.
- `calibration.jsonl` lists all 1,140 cases. A non-null `landing` means the search found and exactly replayed a witness. It records landing ticks, pre-press metrics and SHA-256 of the compact JSON pair `[initial observation, frames]`. A null landing means unresolved. The 180 modified spawns reuse base geometry hashes.
- `manifest.jsonl` contains 160 training, 20 validation and 20 evaluation courses. Entries reference the M5a seed, gap, signed X shift and spawn variant. The `course` command materializes a validated v1 course with its original ID and verifies its geometry hash.
- `witnesses.jsonl` contains the per-tick actions for the 200 manifest courses, keyed by course ID. A replay computes and compares the full trace digest, including the reset observation and each action and tick result.
- `robustness.jsonl` records every applied offset and landing outcome. `search-microseconds.jsonl` pairs case IDs with the primary run's elapsed search times. Timing values are machine- and run-dependent.

Geometry identity is SHA-256 over the compact v1 JSON array `[format_version, blocks sorted by (x, y, z), goal]`, with block materials and absolute coordinates included. Labels, seeds and player spawn are excluded, so a spawn change cannot move the same geometry into another split. There are 200 distinct manifest geometry hashes. Within each category, order the witnessed standard-spawn layouts by ascending geometry hash and fill the fixed training, validation and evaluation quotas in that order. Membership within each category depends only on witnessed reachability and hash order.

The validation and evaluation records in the checked-in manifest are frozen for v1. Their SHA-256 digests over the original lines in manifest order, each with its terminating LF, are:

| Split | SHA-256 |
| --- | --- |
| Validation | `f808f0173e670b948d23c78fb12ce46d3c2da0a695a6a2698a35e8cb60bf8c1b` |
| Evaluation | `109e65d0529b3aa53151a170dfda613288b8c1d1fea897371bc8dec3d1188b09` |

A changed split requires a new benchmark version. The frozen sets share the same parameter and dimension profile pool as training. They measure performance on held-out exact layouts within this distribution. The sweep is bounded to widths and depths 1–5 and level, two-platform layouts, with one sampled seed pool, fixed controller and prepared resource bundle. Generalization to other profiles, widths and depths 6–8, successive jumps, other initial states or other builds remains unverified. The existing vanilla wall/sprint parity limitation remains open. [M3 parity evidence](PHYSICS_VALIDATION.md#vanilla-evidence).

## Reproduction and verification

The benchmark implementation and frozen evidence were committed at `dc8548a42f7a8d50fb217dc6235daf78edc0379f`. M5b1 acceptance was recorded separately in `0551e4a27d83cfc25f66c9ba701374d415620c99` from the evidence at `0f2d5ea90b160dc0288029b88af406d1e344ed03`.

Run from the repository root on the pinned Rust toolchain with prepared resources. This run used Rust 1.99.1 and the Zig 0.14.1 C compiler wrapper on x86-64 WSL2 with an Intel Core Ultra 7 255H. The full sweep is an explicit CLI operation. Ordinary Horizon verification checks the frozen evidence, replays the 200 stored witnesses and 640 perturbations, and repeats search for six representative cases.

```bash
set -euo pipefail
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --lib benchmark::tests -- --nocapture
cargo build --release --locked --features horizon --bin parkour-benchmark
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short

bin=target/release/parkour-benchmark
frozen=benchmark/m5b2-v1
out=artifacts/m5b2-repeat  # Use a fresh path.
mkdir -p artifacts
taskset -c 0 "$bin" check "$frozen"
time taskset -c 0 "$bin" generate "$out"
for file in config.json calibration.jsonl manifest.jsonl witnesses.jsonl robustness.jsonl; do
  cmp "$frozen/$file" "$out/$file"
done
taskset -c 0 "$bin" check "$out"
sha256sum "$frozen"/*
first_id=m5a-straight-000000000000001a-n2-g1-1-l0-0-w1-5-d1-5
env -u HORIZON_RESOURCES "$bin" course "$frozen" "$first_id" "$out/exported-course.json"
git diff --check
```

Setup and plain verification passed, including 24 correctness tests. Horizon verification passed 58 correctness tests and skipped three opt-in throughput tests. All five focused benchmark tests passed. The release build succeeded with a deprecated linker optimization warning. The separate generation reproduced all five deterministic evidence files byte for byte. Both CLI checks and resource-free course export passed. A preliminary checksum invocation pointed at an absent relative file and exited 1. The command above matched all six baseline resource hashes. The Horizon reference remained clean at its pinned revision.

The frozen manifest SHA-256 is `98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c`. Standalone vanilla parity, throughput measurements and resource preparation were outside this run.
