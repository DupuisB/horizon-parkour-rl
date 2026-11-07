# M6b5 increased training exposure on 32 parkour courses

After 393,216 additional ticks, the same 32 training courses improved
from **26/32 to 30/32 greedy** and **192/256 to 234/256 sampled**.
Validation stayed at **6/20 greedy** and rose from **54/160 to 55/160
sampled**. Forward reach remained the leading validation failure, and
both four-block validation layouts still failed all 18 episodes.
The result is ready for review. [Fixed endpoint and evidence](../experiments/m6b5-evidence).

M7b acceptance was recorded in `9d133c5` against `c789a74`. Its recorded-state
playback, graphical evidence and limitations are documented with the viewer.
[M7b verification and playback limits](M7B_REPLAY_DEBUGGING.md).

## Frozen run and restoration

The plan was committed at `f0618117d08115e444a213e7639309d31f37a4a0` and
the endpoint and evidence at `9521937`. The run restored the final M6b4
checkpoint at `5909fa7`, including exact policy tensors, Adam moments,
parameter groups and counters. The source checkpoint SHA-256 is
`fa31a5a33d617c7017340102bcae9ea8cced6d475c47f10ca7529325cf45e2ec`.
The original Horizon source remains pinned at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`.
[Frozen plan](../experiments/m6b5-plan/README.md),
[run provenance](../experiments/m6b5-evidence/training/provenance.json).

The ZIP retains the last observation and episode-start flags. It lacks
the Python, NumPy and Torch RNG stream positions and the live native
episode and slot assignment needed to use those observations. The
continuation starts a fresh process and derives segment seed 20654322
from 20261106 plus the source SB3 tick counter. It retains the archived
course tick totals and begins each slot on the least-exposed course in
its original ordered pool. All later assignments occur on terminal reset
under the same least-tick rule, with ties broken by pool order. Native
resets use the segment seed plus logical slot index. SB3 collects a fresh
rollout at startup and carries live episodes and scheduling state across
rollout and reporting boundaries. This restart is specified deterministically.
Bitwise continuation of M6b4's in-flight state is unverified.

The preflight loaded the exact policy and Adam tensors twice. The two
first rollouts matched in observations, actions, rewards, episode-start
flags, values, log probabilities, advantages and returns. Active courses
and per-course accounting also matched. One isolated 2,048-tick smoke
update advanced Adam from 6,144 to 6,176 on all 12 parameter entries,
changed the policy and reloaded both states exactly from a temporary ZIP.
The production run started again from the archived M6b4 checkpoint.
[Preflight output](../experiments/m6b5-evidence/verification/preflight.txt).

| Setting | M6b5 |
| --- | --- |
| Course distribution | Same 32 IDs and eight ordered pools. Two straight and two diagonal courses per pool. |
| Environment | Eight logical slots, 421 observation features, four categorical v1 controls, fixed look, native sparse landing reward, 40-tick limit and fall threshold Y = 60. |
| PPO | 256 steps per slot, 2,048 transitions per rollout, 256-example minibatches, four epochs, 192 rollout updates. |
| Policy and value networks | Two 64-unit Tanh layers per network. |
| Optimizer and loss | Adam, learning rate 0.0003, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy coefficient 0.01, value coefficient 0.5, max gradient norm 0.5, no target-KL stop. |
| Budget | 393,216 added to M6b4's 131,072 for 524,288 ticks on the 32-course branch. SB3 lifetime counter includes 262,144 ancestor ticks and advances from 393,216 to 786,432. |
| Checkpoints | Diagnostic metadata at branch ticks 262,144 and 393,216. Only the predeclared final checkpoint at branch tick 524,288 was evaluated. |

[Exact configuration](../experiments/m6b5-evidence/training/config.json),
[diagnostic checkpoint metadata](../experiments/m6b5-evidence/training/diagnostic-checkpoints.json),
[final checkpoint and Adam state](../experiments/m6b5-evidence/training/checkpoints/000786432.zip).

The final checkpoint SHA-256 is
`f2c3160abdc95c3001b8469e051885bf2691f95e593998ca8103bfd62b2965bf`.
The two intermediate ZIPs are retained in the local run directory and
their hashes are archived with the diagnostic metadata. No validation
data were used during training or to select a checkpoint.

## Exposure and online performance

Each course received 12,271–12,308 additional ticks, for 16,372–16,396
cumulative ticks per course. M6b4 alone allocated 4,082–4,113 per course.
M6b3 applied 131,072 ticks over eight courses, exactly 16,384 per course.
The eight shared courses therefore have nearly equal exposure in M6b3 and
M6b5, under different course distributions and total update budgets.
Each M6b5 slot contributed 49,152 additional ticks and 65,536 cumulative.
Per-course completions ranged from 379 to 876 during M6b5 and 506 to
1,168 across the branch. Partial episodes at the segment boundaries
contribute applied ticks. The carried totals include their earlier ticks.
[Exposure, completions and landings by course](../experiments/m6b5-evidence/courses.csv).

M6b5 recorded 14,930 landings, 1,848 falls and 178 timeouts in 16,956
completed episodes, with mean return 0.772 and mean length 23.19 ticks.
The first reporting window landed 535/677 (79.0%) and the last 680/734
(92.6%). M6b4 recorded 3,370/5,680, and the combined branch recorded
18,300/22,636. Online counts include stochastic collection as the policy
changes. The held-fixed evaluation is reported separately below.

| Diagnostic | M6b3 | M6b4 | M6b5 segment |
| --- | ---: | ---: | ---: |
| Applied ticks | 131,072 | 131,072 | 393,216 |
| Rollout updates | 64 | 64 | 192 |
| Online landings / completions | 3,644/6,233 | 3,370/5,680 | 14,930/16,956 |
| Training-window seconds | 21.08 | 25.31 | 60.41 |
| Applied ticks/s across windows | 6,219 | 5,178 | 6,509 |
| Native step-only ticks/s | 51,610 | 40,045 | 50,043 |
| Optimization seconds | 7.61 | 8.99 | 21.56 |
| Batch creation through checkpoint save, seconds | 21.90 | 26.16 | 61.14 |
| Last logged loss | 0.00026 | −0.00054 | −0.00751 |
| Last policy-gradient loss | −0.01024 | −0.00761 | −0.00651 |
| Last value loss | 0.05437 | 0.06608 | 0.01813 |
| Last entropy loss | −1.77651 | −1.72632 | −1.31234 |
| Last explained variance | 0.90108 | 0.80971 | 0.90849 |
| Last approximate KL | 0.00966 | 0.00717 | 0.00742 |
| Last clip fraction | 0.11279 | 0.03992 | 0.05786 |

M6b5's SB3 epoch counter advanced from 768 to 1,536 and all 12 Adam
entries from 6,144 to 12,288. Window diagnostics record the final
optimization cycle of each 16,384-tick window. CPU affinity was core 0.
Timing includes host contention and checkpoint I/O where indicated.
[All 24 windows and PPO diagnostics](../experiments/m6b5-evidence/training/windows.json).

## Matched final evaluation

The M6b4 procedure runs one greedy and eight seeded sampled episodes
per course with world seed 20261107 and action seeds 20261107–20261114.
The original course also uses the separate M6a6 64+64 batched protocol
at seed 20261107. M6b4 and M6b5 share all 477 single-slot identities.
M6b3 shares 261, with no evaluations on the 24 courses added in M6b4.
[Evaluation protocol](../experiments/m6b5-evidence/after/protocol.json).

| Course group | M6b3 greedy / sampled | M6b4 greedy / sampled | M6b5 greedy / sampled |
| --- | --- | --- | --- |
| All selected training courses | 6/8 · 48/64 | 26/32 · 192/256 | 30/32 · 234/256 |
| Eight shared training courses | 6/8 · 48/64 | 6/8 · 44/64 | 7/8 · 57/64 |
| 24 added training courses | — | 20/24 · 148/192 | 23/24 · 177/192 |
| Straight training | 3/4 · 24/32 | 13/16 · 95/128 | 16/16 · 126/128 |
| Diagonal training | 3/4 · 24/32 | 13/16 · 97/128 | 14/16 · 108/128 |
| Four-block training | 0/1 · 0/8 | 1/3 · 6/24 | 1/3 · 9/24 |
| Original, 64+64 protocol | 64/64 · 64/64 | 64/64 · 64/64 | 64/64 · 64/64 |
| Validation | 9/20 · 66/160 | 6/20 · 54/160 | 6/20 · 55/160 |
| Straight validation | 4/7 · 25/56 | 3/7 · 24/56 | 3/7 · 24/56 |
| Diagonal validation | 5/13 · 41/104 | 3/13 · 30/104 | 3/13 · 31/104 |
| Four-block validation | 0/2 · 0/16 | 0/2 · 0/16 | 0/2 · 0/16 |

- **Training** gained greedy landings on T01, T22, T25 and T30. T01 went
  from 0/9 to 9/9 and now lands directly from the tick-3 hop at tick 14.
  T25 gained five sampled landings and T26 gained six net. T26 also had the
  sole sampled regression, seed 20261110, which cleared the gap and missed
  the native landing. T30 gained 3/8 sampled and used a third jump at tick
  27 on its greedy success. T08 and T32 remained greedy misses.
- **Validation** regained V10 greedy with a tick-14 landing from the first
  hop. It lost V16 greedy after an in-bounds far-lip crossing and a tick-40
  timeout. V16 gained two sampled landings, and V14 gained one. V08 and
  V15 lost one sampled landing each. All other validation course counts
  stayed the same. The original course also retained 1/1 greedy and 8/8
  sampled in the single-slot procedure.

[Every course's counts](../experiments/m6b5-evidence/courses.csv),
[paired diagnostics](../experiments/m6b5-evidence/comparison.json),
[original course metrics](../experiments/m6b5-evidence/after/original-64.json).

## Movement failures

Primary failure categories use the existing trajectory classifier.
It checks strict far-lip clearance, lateral position, timeouts, approach
and launch evidence in priority order. A native timeout may therefore
appear under another primary category. A geometric crossing alone does
not establish a native landing.

| Diagnostic | Training M6b4 → M6b5 (288) | Validation M6b3 → M6b4 → M6b5 (180) |
| --- | ---: | ---: |
| Qualifying takeoff | 283 → 288 | 176 → 175 → 178 |
| Strict clearance | 224 → 259 | 72 → 58 → 62 |
| Insufficient forward reach | 37 → 22 | 63 → 71 → 73 |
| Lateral miss at the far lip | 11 → 0 | 42 → 41 → 37 |
| Clearance without native landing | 20 → 2 | 0 → 2 → 1 |
| Early launch failure | 0 → 0 | 0 → 2 → 0 |
| Native falls | 62 → 22 | 100 → 115 → 111 |
| Native timeouts | 8 → 2 | 5 → 5 → 8 |

On training courses all 11 prior lateral misses landed, as did 19 of 20
prior clearance misses and 16 of 37 prior reach misses. The 21 paired
reach failures that persisted averaged a smaller shortfall at platform
height, 1.858 → 1.198 blocks. On validation, 35 of 41 prior lateral
misses stayed lateral and six changed to reach failures. Two prior reach
failures became lateral. In the 62 paired validation attempts that still
failed on reach, mean shortfall grew from 1.198 to 1.454 blocks. The
training failure mix narrowed to reach and clearance failures. The same
two dominant validation failure types persisted with a few exchanges
between categories and little change in landing frequency.

The first hop was at tick 3 in all 288 M6b5 training episodes and all
180 validation episodes. All recorded second launches were at tick 15,
224 in training and 99 in validation. M6b4 had 235 training second
launches, nine after tick 15, and 100 validation second launches, all
at tick 15. On the 213 paired training second launches, mean takeoff X/Z
moved from 0.780/2.519 to 0.664/2.577 and post-tick forward velocity
rose from 0.264 to 0.269 blocks/tick. The 91 paired validation launches
moved from 1.144/3.090 to 1.027/3.127, while forward velocity fell from
0.284 to 0.274 and signed lateral velocity from 0.027 to 0.001
blocks/tick. These are means over matched episodes with two launches.

Airborne strafe inputs, counted using the pre-action native grounded flag,
rose from 2,422/6,862 (35.3%) to 2,578/6,496 (39.7%) in training. A/D
counts went from 1,504/918 to 1,864/714. On validation the strafe count
rose from 1,842/4,204 (43.8%) to 1,911/4,194 (45.6%) and A/D counts
went from 1,160/682 to 1,267/644. Launch timing alone does not explain the
trajectory differences.

- **V06 forward shortfall.** The M6b5 greedy launch at tick 15 starts at
  X/Z 0.944/3.148 with forward velocity 0.290. T31 shares that launch
  and holds forward with no strafe through its tick-26 landing. V06
  applies backward and D at ticks 18–23. At tick 26 it has fallen below
  platform height at Z = 5.686, short of the far lip at Z = 7. Its
  at-height shortfall grew from 0.987 to 1.374 blocks.
  [V06 launch](../experiments/m6b5-evidence/replay/V06-14.png),
  [V06 shortfall](../experiments/m6b5-evidence/replay/V06-26.png).
- **V13 lateral miss.** The first hop clears Z = 2 at interpolated
  X = 1.130, Y = 65.219 on tick 9. The goal spans X in `[2, 4)`.
  The policy strafes through tick 5 and applies neutral strafe on ticks
  6–20, falling at X = 1.600. V08 illustrates a change of category.
  Its greedy run crossed Z = 6 above the platform at X = 1.288 in M6b4.
  In M6b5, it crossed at X = 1.136 and Y = 62.793 after backward inputs
  at ticks 18–23, so it had both an at-height shortfall and poor lateral
  alignment. [V13 crossing](../experiments/m6b5-evidence/replay/V13-9.png),
  [V13 terminal](../experiments/m6b5-evidence/replay/V13-20.png).
- **Four-block layouts.** T31 kept its greedy landing and improved from
  6/8 to 8/8 sampled. T08 gained one sampled landing. At seed 20261108,
  its tick-15 launch X/Z was 0.599/2.352 with forward velocity 0.279,
  followed by forward and neutral strafe through the landing at Z = 6.132.
  The matched M6b4 sample had comparable launch speed and fell 0.553
  blocks short at platform height. The M6b5 greedy T08 launch still
  had forward velocity 0.134 and fell 1.844 blocks short. T32 remained
  0/9 with a greedy shortfall of 3.049 blocks. The two four-block
  validation layouts V06 and V17 were 0/18 in all three runs, and their
  mean at-height shortfall increased from 1.171 to 1.282 in M6b5.
  [Final per-tick trajectories](../experiments/m6b5-evidence/after/trajectories.jsonl.gz).

The run uses one seed and one fixed validation set. It measures a
change in performance under additional exposure and the specified
checkpoint restart. It cannot isolate the effect of exposure from the
new RNG streams and fresh initial episodes. No independent training run
or cross-platform inference was performed. The reserved final split
received no policy evaluation. The underlying Horizon physics parity
limitations carry forward. [Horizon physics validation](PHYSICS_VALIDATION.md).

## Verification and reproduction

Commands ran from the repository root on WSL2 with the locked Python
environment, Rust 1.99.1 and the prepared Minecraft Java 26.3 bundle.
The M7b viewer dependency change accounts for the Cargo lock hash change
from M6b4. The pinned Horizon revision and all six movement resource
hashes match M6b4. [Setup and build output](../experiments/m6b5-evidence/verification/setup-build.txt).

```sh
export HORIZON_RESOURCES="$PWD/.local/m7a-graphics"
export RUST_TEST_THREADS=1 CARGO_BUILD_JOBS=3
unset DISPLAY WAYLAND_DISPLAY
. .venv/bin/activate

./scripts/setup.sh
uv lock --check
cargo build --release --locked --features viewer --bin replay-viewer --bin parkour-benchmark
maturin develop --release --locked
./scripts/verify.sh
./scripts/verify.sh --horizon
taskset -c 2-5 ./scripts/verify-python.sh --ppo
cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings
cargo test --locked --features viewer --bin replay-viewer

target/release/parkour-benchmark check benchmark/m5b2-v1
./scripts/benchmark.sh 1 1
(cd "$HORIZON_RESOURCES" && sha256sum -c ../../../horizon-rl-baseline/resource-hashes.txt)
for manifest in experiments/*/SHA256SUMS; do
  (cd "$(dirname "$manifest")" && sha256sum -c SHA256SUMS)
done
git diff --exit-code c789a74 -- benchmark fixtures experiments ':(exclude)experiments/m6b5-*'
test "$(git -C ../horizon rev-parse HEAD)" = 41f822b659789780f58d32c63ddfb6887ea1b8bf
test -z "$(git -C ../horizon status --porcelain)"
git diff --check
```

The historical training command ran once from the clean frozen source
at `f061811`. The output paths below were fresh when generated.

```sh
out=artifacts/m6b5
taskset -c 0 python scripts/m6b5.py smoke
taskset -c 0 python scripts/m6b4.py select "$out/selection-repeat"
cmp experiments/m6b4-plan/config.json "$out/selection-repeat/config.json"
cmp experiments/m6b4-plan/selection.json "$out/selection-repeat/selection.json"

taskset -c 0 python scripts/m6b5.py train "$out/training"
taskset -c 0 python scripts/m6b5.py evaluate "$out/after" --run "$out/training"
taskset -c 0 python scripts/m6b5.py --exporter "$PWD/target/debug/parkour-benchmark" \
  evaluate "$out/after-repeat" --run "$out/training"
diff -qr "$out/after" "$out/after-repeat"
taskset -c 0 python scripts/summarize-m6b5.py "$out"
```

To reproduce from the archived endpoint without training, choose a fresh
output path. The summary command checks the archived counters, Adam state
and traces and regenerates the two derived comparison files.

```sh
archive=experiments/m6b5-evidence
review=artifacts/m6b5-review
taskset -c 0 python scripts/m6b5.py evaluate "$review" --run "$archive/training"
diff -qr "$archive/after" "$review"
taskset -c 0 python scripts/summarize-m6b5.py "$archive"
(cd "$archive" && sha256sum -c SHA256SUMS)
```

The graphical checks used the M7b Xvfb recipe with `DISPLAY=127.0.0.1:94`,
`WGPU_BACKEND=vulkan` and the Mesa Lavapipe ICD. The existing viewer read
the exported standalone rows and captured V06 at ticks 14, 26 and 32
and V13 at ticks 9 and 20. The native action replay below compared all
33 V06 frames and all 21 V13 frames with those exports. Use the archived
rows with the same `--course` and `--trace` arguments to repeat the captures.
[Graphical commands and output](../experiments/m6b5-evidence/verification/viewer.txt),
[native replay output](../experiments/m6b5-evidence/verification/viewer-native.txt).

```sh
taskset -c 0 python - <<'PY'
from contextlib import closing
import json
import os
from pathlib import Path
import runpy

m6b5 = runpy.run_path("scripts/m6b5.py")
m6b2 = m6b5["M6B2"]
resources = m6b2["Resources"](os.environ["HORIZON_RESOURCES"])
config, _, _, _, _ = m6b5["configuration"]()
for label in ("V06", "V13"):
    path = Path("artifacts/m6b5/replay")
    course = (path / f"{label}-course.json").read_text()
    frames = json.loads((path / f"{label}-episode.json").read_text())["frames"]
    with closing(m6b2["ParkourBatch"]([course], resources=resources, track_position=True,
                                     track_movement=True, **config["episode"])) as batch:
        obs, info = batch.reset(seed=m6b2["GENERAL"]["WORLD_SEED"])
        frame = m6b2["LANDING"]["frame"]
        assert frame(obs, info, 0) == frames[0]
        for expected in frames[1:]:
            obs, reward, _, _, info = batch.step(m6b2["np"].array([expected["action"]]))
            assert {**frame(obs, info, 0), "action": expected["action"], "reward": float(reward[0])} == expected
    print(f"{label} standalone export matched {len(frames)} native frames through tick {frames[-1]['tick']}.")
PY
```

| Verification | Result |
| --- | --- |
| Setup, build, lock, formatting and Clippy | Passed. The existing deprecated linker optimization warning appeared. |
| Default Rust and Horizon | 24 and 59 correctness tests passed respectively. Three opt-in release throughput tests were skipped. Tooling checks passed in both modes. |
| Python and PPO | One native partial-batch fault test, seven interface tests and 31 PPO tests passed. The PPO suite includes reproduction of the M6b4 endpoint. The explicit M6b5 optimizer-resume smoke also passed. |
| Viewer | Eight viewer tests passed. Both standalone action replays and all five graphical captures passed. |
| Accounting and endpoint | One run, 24 windows, 192 complete rollouts and exactly 393,216 new ticks. Independent evaluation with the debug course exporter and the same native Python build matched all five release-exporter inference files byte for byte. All 477 summaries matched terminal trace records. |
| Reference integrity | 1,140 cases, 200 stored benchmark witnesses and their perturbation sample passed. The benchmark check replays scripted witnesses. The selected training witnesses and regenerated plan matched the M6b4 archive. All archive and resource checksums passed. Git comparisons preserved the benchmark, fixtures and all prior experiment archives. The Horizon reference checkout was clean at the pin. The existing baseline executable passed 64-tick exact replay and two-player isolation. Its build provenance remains unverified. |

The first staged whitespace check flagged a trailing blank line in the
suite log. Trimming the blank line and regenerating the archive checksum
resolved it. All experiment and correctness commands completed successfully.

[Suite output](../experiments/m6b5-evidence/verification/suites.txt),
[archive and benchmark checks](../experiments/m6b5-evidence/verification/references.txt),
[independent evaluation commands](../experiments/m6b5-evidence/verification/evaluation.txt),
[final accounting](../experiments/m6b5-evidence/verification/accounting.txt).
