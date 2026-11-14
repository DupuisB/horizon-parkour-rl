# Held controls, full-map observations and PPO

The report below records Milestone 2 and its original measurements. Milestone
3 supplies the [experimental rewards and scored deadlines](EXPERIMENTAL_REWARDS.md)
for G0/G1/G2/A0/A1. The historical `full_map` declaration retains its sparse
reward and timeout convention. Original 8,192-token timings below do not
measure the new reward profiles.

Milestone 2 extends the [versioned RL configuration](VERSIONED_RL_CONFIG.md)
with action v7, observation v6, `sb3_ppo_full_map_v2`, and two task IDs,
`guided_parkour_v1` and `autonomous_parkour_v1`. Both tasks use the existing
`native_sparse_v1` reward with no coefficients. Native success gives +1,
a fall gives −1, and running and timeout give 0. The managed worker aborts on
invalid-player and physics errors. At Milestone 2, G0, G1, G2, A0 and A1
remained drafts pending reward definitions.

## Action v7

The action is `MultiDiscrete([3, 3, 2, 2, 2, 7])`. Each active slot advances
one native tick per action. The adapter validates the full synchronous
batch before advancing any slot. A masked slot keeps its previous state.

| Head | Categories in order |
| --- | --- |
| Longitudinal | Neutral, forward, backward |
| Lateral | Neutral, left, right |
| Jump | Released, held |
| Sprint | OFF, ON |
| Sneak | OFF, ON |
| Yaw | −15°, −6°, −2°, 0°, +2°, +6°, +15° |

The adapter applies yaw before movement to the prior native yaw and wraps it to
`[-180°, 180°)`. The neutral action is `[0, 0, 0, 0, 0, 3]`. Reset restores
the native spawn state, neutral requested keys and tick 0.

Jump is a level input forwarded to Horizon on every tick, including the
airborne portion of a held jump. Horizon checks ground contact and the native
jump delay before takeoff and clears the delay when jump is released. Holding
through a landing can produce another jump on the next eligible tick.
Sprint OFF clears active native sprint before movement. Sprint ON supplies
the native sprint request. Horizon evaluates movement, posture, collision
and food when applying the request. The double-tap sprint window is zero.
Sneak supplies the native shift key. Native crouch pose, movement speed and
sprint entry can change on different ticks.

## Observation v6

`FullMapBatch` returns a Gymnasium dictionary. Both tasks use the exact
same keys, shapes, dtypes and bounds. Shapes below exclude the batch axis.
Coordinates use feet center, +X east, +Y up and +Z south. With yaw 0° the
player faces +Z. Yaw +90° faces −X.

| Key | Type and shape | Channels and units |
| --- | --- | --- |
| `player` | float32, (18,) | Ordered state below |
| `player_cell` | int32, (3,) | Floor of feet X, Y, Z in world blocks, saturated to the int32 range |
| `local` | uint8, (7, 9, 9) | Binary full-block occupancy in Y, Z, X order. Relative to `player_cell`, Y is −3…+3 and X/Z are −4…+4, with X fastest in memory. Axes stay aligned to the world. Outside the placed geometry is air. |
| `finish` | float64, (11,) | Near and wide center offsets and top-face bounds of the native finish. See the ordered fields below. |
| `blocks` | int32, (8192, 4) | Exact world X, Y, Z minimum corner and material ID. Stone is 1 and cobblestone is 2. Sort lexicographically by X, Y, Z. Valid rows cover every placed M1 block, including blocks outside the local stencil. |
| `valid_blocks` | uint8, (8192,) | 1 for a placed block and 0 for a trailing padding row. Padded block rows are all zero. Courses with more than 8,192 blocks are rejected. |
| `route_hint` | float64, (13,) | Active marker at 0, completed-objective fraction at 1, then the same 11 fields as `finish` for the next objective. Autonomous supplies 13 zeros at every observation. |

### Finish and target geometry

For either landing rectangle, let `d` be its top-face center minus the
player's current feet, in world XYZ. Subtract in float64 before scaling.

| Finish indices | Guided hint indices | Field, units and bounds |
| --- | --- | --- |
| 0–2 | 2–4 | Near center X, Y, Z. Divide `d` in blocks by 16, then clip each component to `[-1, 1]`. |
| 3–5 | 5–7 | Wide center X, Y, Z. For each component, encode `sign(d) × log1p(abs(d)) / log(2^32)` and clip to `[-1, 1]`. |
| 6 | 8 | Lower X edge minus feet X, in blocks |
| 7 | 9 | Exclusive upper X edge minus feet X, in blocks |
| 8 | 10 | Top-face Y minus feet Y, in blocks |
| 9 | 11 | Lower Z edge minus feet Z, in blocks |
| 10 | 12 | Exclusive upper Z edge minus feet Z, in blocks |

The last five channels use raw float64 with no clipping. This preserves
distinct edges even at large world offsets. The wide channels extend the
range beyond the near vector's 16-block saturation and compress differences
at long distances. Float32 policy inputs can round adjacent far distances
together. To recover the Euclidean distance to the closed top rectangle,
take the norm of the vector whose X and Z components are the distances
from zero to the respective edge intervals and whose Y component is the
top offset.

The finish geometry comes from the native course goal. Its top is at
`goal.min.y + 1`. Its horizontal bounds are
`[min.x, max.x + 1) × [min.z, max.z + 1)` for native success. Distance uses
the closure so each boundary has zero distance. Success requires a
qualifying native airborne landing and the half-open horizontal test.
Standing on the goal or walking onto it is insufficient.

| Index | Player state |
| --- | --- |
| 0 | Left velocity, `vx cos(yaw) + vz sin(yaw)` |
| 1 | Up velocity, `vy` |
| 2 | Forward velocity, `−vx sin(yaw) + vz cos(yaw)` |
| 3 | Actual native grounded flag |
| 4 | Actual native sprint flag |
| 5 | Sine of native yaw |
| 6 | Cosine of native yaw |
| 7 | Native pose is crouching |
| 8 | Dry ground jump readiness, native ground contact and remaining native jump delay ≤ 1. Horizon decrements the delay before its next jump check. |
| 9 | Native supporting-block presence, 1 if Horizon reports a supporting block |
| 10 | Native post-tick jump delay in ticks, clamped to `[0, 10]` and divided by 10 |
| 11 | Requested jump held |
| 12 | Requested sprint ON |
| 13 | Requested sneak ON |
| 14 | Remaining time fraction, `clamp(1 − tick / max_ticks, 0, 1)` |
| 15–17 | Feet X, Y, Z fractional parts relative to floor, rounded to float32 |

Velocity uses native stored blocks per tick and clips each component to
`[-1, 1]`. Flags are 0 or 1. Sine and cosine are unitless. Combine cell and
fraction to reconstruct feet position to float32 fractional precision.
Native nonfinite normalized scalars map to zero. With a nonfinite feet
position, cell, fraction, local, finish and hint fields are zero. The
managed task raises on invalid native state. Unreset slots have a zero
dynamic placeholder and retain the cached course geometry.

Reset observes spawn before any physics tick. In particular, a supported
spawn can initially report airborne. Step observes final native state and
the request applied on that tick, including terminal ticks. Guided mode
requires validated `course.route` targets. Each authored target uses the
unit top face of the marked block. At reset the first target is active and
the fraction is zero. Landing natively on the pending target advances one
step on the same tick, provided the tick did not end in a fall. Once all
authored targets are completed, the next objective uses the full native
finish rectangle. The fraction is `(k + s)/(N + 1)`, where `N` is the
number of authored targets, `k` is the number completed in order, and
`s` is 1 only on native success. Native success can occur with skipped
targets. In that case it credits the finish alone and leaves those targets
uncredited. The success observation clears the active marker and all
target geometry and retains the fraction. Timeout and fall observations
retain the active target and fraction as of the last tick. The true finish
remains visible throughout. Autonomous policy input, native outcomes and sparse reward
are invariant to adding a valid authored route to the same geometry.
The archived course bytes still identify the exact input file. SB3 receives
the terminal dictionary before autoreset and applies its existing timeout
bootstrapping convention.

## Full-map policy v2

The batch caches canonical raw course arrays per instance. It returns
independent writable arrays to callers and SB3. Rollouts use SB3's
dictionary buffer with the declared observation dtypes. This stores the
full padded layout per transition, including for small courses.

The CPU policy uses a shared extractor for actor and critic. For each
valid block, subtract the player cell in integer arithmetic, then cast
to float32 and divide the three offsets by 16. Divide the material ID by
2. The shared block MLP is `4 → 64 → 64` with ReLU between layers.
Generate eight 64-dimensional queries from the 18 player channels and
11 finish features. Cast all geometry fields to float32 at the extractor.
Divide the five raw edge and height offsets by 16 without clipping. Feed
the already normalized near and wide vectors as-is. Four-head
cross-attention uses the block embeddings as keys and values. Remove the
common padded suffix and mask padding in the remaining rows. An entirely
masked placeholder row produces a zero map feature vector.

Concatenate 512 attention outputs with 64 ReLU features from the flattened
local stencil and 64 ReLU features from player, finish and route hint.
The latter uses the unchanged hint flag and fraction, and applies the same
scaling to its 11 geometry fields as for the finish. The resulting 640
features feed the registered 128 × 128 Tanh PPO
actor and critic. The bounded probe reused the managed PPO settings except
for smoke dimensions and budget. The extractor recomputes trainable
embeddings on every forward pass, including each optimizer minibatch.

## Managed launch and provenance

Build the pinned Python extension and Rust config validator as described
in [Milestone 1](VERSIONED_RL_CONFIG.md#compose-and-run). Prepare the
locked Hydra environment separately. This example uses an existing fixture
and completes one eight-tick rollout. From PowerShell in the worktree:

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
uv run --project configs --locked --python 3.12.14 python scripts/resolve-config.py full_map --output .local/full-map-smoke.json task.fall_below_y=59 task.max_ticks=4 training.envs=2 policy.n_steps=4 policy.batch_size=8 training.steps=8 training.seconds=60 training.evaluation.sampled_episodes=1
$identity = (Get-FileHash .local/full-map-smoke.json).Hash.ToLowerInvariant()
$run = & .venv/Scripts/python.exe scripts/overnight.py start-config .local/full-map-smoke.json $identity --course-file fixtures/courses/flat-platform.json --root .local/full-map-runs
& .venv/Scripts/python.exe scripts/overnight.py status $run
```

Select Guided by adding `task=guided_parkour` at resolution and passing an
M1 course with valid explicit route targets. Both tasks require an explicit
fall cutoff. The controller, worker and resume path use Milestone 1's
canonical JSON and SHA-256 checks. Provenance includes both new Python
modules, the native extension and config validator, and the effective
physics inputs. Resume checks the parent task and configuration, model
architecture, optimizer state and embedded checkpoint identity.
The draft at `834cf2d` used smaller finish and hint tensors under
`sb3_ppo_full_map_v1`. That draft's files and policy classes are preserved.
The current validator requires the draft's original build to resume its
archives. The v2 policy ID changes the canonical config hash while keeping
observation v6 as the ID of the corrected, still-unmerged schema. New traces
use the same recorded pose format under action
version 7. The recorded sprint field is the sampled v7 category, where 1
requests ON.

The review listed the field groups but did not prescribe numeric scales,
edge representation or terminal hint behavior. This implementation reuses
the existing 16-block goal scale and M9b's signed-log convention, retains
relative top-face edges in float64, and uses the objective and terminal
conventions above for the bounded integration path. The experiment-to-component
mapping, reward coefficients, potential `q` and its history requirements,
and scored deadline semantics for G0, G1, G2, A0 and A1 remain open.
Observation geometry is exact at the block level. PPO consumes
finite-precision features and compresses the map into eight attention
outputs. The tests establish integration, gradients and native outcomes on
deterministic fixtures. They provide no learning-quality estimate.

## Windows review follow-up

The review covered `834cf2db3d31dced3f8e6dd224bd7b64d64e0838`.
The checks below used the same Windows stack and pinned Horizon
resources as the original verification.

| Command or check | Result |
| --- | --- |
| `bash scripts/setup.sh`, `bash scripts/verify.sh`, and `bash scripts/verify.sh --horizon` | Setup and tooling checks passed. Base verification passed 36 Rust tests. Horizon verification passed 73 and ignored one opt-in throughput test. |
| `scripts/build-windows.ps1 -PythonOnly` | Rebuilt and installed the editable release extension. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` | Passed. |
| `cargo test --locked --features python --lib python::tests` | One passed. The fault-prefix boundary preserved completed active ticks after a native error. |
| `cargo test --locked --manifest-path rl-config/Cargo.toml` and strict validator Clippy | One Rust test passed. Clippy passed. |
| `uv run --project configs --locked --python 3.12.14 python -m unittest discover -s tests/config -v` and `uv lock --project configs --check` | 11 passed. The original managed config digest and all five draft gates passed. The validator rejected the old policy ID even with a matching hash. The lock check passed. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | 33 passed. The focused full-map suite also passed all six tests after adding the native fall assertion. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | 86 passed, including current-build restore, historical compatibility gates and existing checkpoint regressions. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_full_map_ppo.py -v` | Four passed, including feature gradients, optimizer state, v1/v2 shape separation and config identity rejection. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | 67 passed. |
| `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml` and `.venv/Scripts/python.exe tests/integration/replay_contract.py <reader.exe>` | The native reader passed legacy, managed, damaged, ordered and held-v7 cases. The archived v4 reward-only trace replayed to success at tick 38 and rewound. The focused M9b suite passed 10 tests with the archived inputs. |
| `parkour-benchmark.exe check benchmark/m5b2-v1` | Passed for 1,140 cases, 200 witnesses and their perturbation sample. |
| Detached `start-config`, trusted `resume`, and `index-runs.py` | Autonomous flat-platform and Guided marked six-jump each completed eight optimized ticks and four Adam steps. Guided resumed for eight more ticks, reaching 16 model ticks and eight Adam steps. Both initial runs yielded two indexed replay snapshots and all three run reports completed. |
| Pre-review archive | Trusted v1 PPO weights loaded with their original 6/4 geometry shapes and produced a valid action. SHA-256 of the ZIP matched its journal before and after inference. The current managed `resume` rejected the v1 config before worker creation. |

All three new smoke archives matched the SHA-256 recorded in provenance.
Autonomous used
`b4677a508c0e0bc3de1037e6110b92024ed0e18b044ab908b1249f62ff7c35c4`,
Guided used
`3d60c44349420e31ac09f2764e37ca583d248996177fc03951388c5448cc5e54`,
and Guided resume used
`077a2bb3f71f95338f313a68ff0aa9d9e3e9b91b517c09776aae43cea8ab30c2`.
The initial interface run caught an incorrect hint-space dtype and a
fixture expectation that missed a takeoff on the cap tick. The corrected
interface and focused reruns passed. Full-capacity timing was kept as
historical evidence below. Graphical acceptance remains unrun.

## Original Windows verification at `834cf2d`

The feature worktree started from GitHub `origin/main` at
`e097bedbab7c5c444da1566a82cef7e1b03024d2`, the merge of PR #3.
Verification used Windows 11 build 26200, MSVC, Rust 1.99.1, CPython
3.12.14, SB3 2.7.1, Torch 2.9.1+cpu, and the prepared Minecraft 26.3
resources. `scripts/windows-common.ps1` supplied the resource and native
build environment. Git Bash used an MSVC compiler-probe wrapper, an
explicit MSVC linker path, and the real `cl.exe` for Cargo's C dependencies.

| Command | Result |
| --- | --- |
| `bash scripts/setup.sh` | Passed the compiler probe and verified the Horizon pin. |
| `bash scripts/verify.sh` | 36 Rust tests passed and tooling failure-path checks passed. |
| `bash scripts/verify.sh --horizon` | 73 Rust tests passed, one opt-in throughput test ignored, and tooling failure-path checks passed. |
| `parkour-benchmark.exe check benchmark/m5b2-v1` | Checked 1,140 frozen cases, 200 stored witnesses and their perturbation sample. |
| `uv sync --locked --no-install-project --group ppo --python 3.12.14` and `scripts/build-windows.ps1 -PythonOnly` | Installed the locked runtime and built the editable release extension. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` | Passed. |
| `cargo test --locked --features python --lib python::tests` | One passed. The Rust/Python boundary preserved the completed active prefix after a native tick error. |
| `rustfmt --edition 2024 --config skip_children=true --check` on the native overlay | Passed. |
| `cargo test --locked --manifest-path rl-config/Cargo.toml` and `cargo clippy --locked --manifest-path rl-config/Cargo.toml --all-targets -- -D warnings` | One Rust test passed and strict Clippy passed. |
| `uv run --project configs --locked --python 3.12.14 python -m unittest discover -s tests/config -v` and `uv lock --project configs --check` | 11 Python tests passed, including both task combinations, mismatch rejection, the historical canonical digest and all five draft gates. The authoring lock passed. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | 32 passed. Covers action categories, held jump and reset, sprint and crouch, yaw and coordinate transforms, all observation fields, the 8,192-token limit, route isolation and native success. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | 85 passed. Includes finite gradients and parameter updates for each feature branch, masked padding, integer offsets in SB3, terminal observation capture, checkpoint/Adam restore and identity rejection. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_resume.py -v` | 16 passed after the final resolved-config dispatch checks. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | 67 passed, including Windows worker and archive behavior. |
| `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml` and `.venv/Scripts/python.exe tests/integration/replay_contract.py <reader.exe>` | Legacy, managed, damaged, ordered and v7 Best/Latest traces passed through the production native reader. The preserved v4 reward-only trace separately decoded, reached recorded success at tick 38, and rewound. The M9b suite rerun with the same archived controls passed 10 tests. |
| `overnight.py start-config` and `overnight.py resume --trust-local-archive --checkpoint-ticks 8 --seconds 60 --steps 8` | Autonomous flat-platform and Guided six-jump fixture with explicit targets each completed 8 applied and optimized ticks, four Adam steps, and report/replay publication. Guided resume completed 8 more ticks with 16 cumulative model ticks and eight cumulative Adam steps. |
| `scripts/index-runs.py --root <guided-root> --run guided=<run-dir>` | The Guided smoke yielded two accepted v7 checkpoint snapshots. |

The first detached smoke reached eight optimized ticks and then failed
report generation because the report expected historical platform arrays.
The final runs exercised the corrected report path. Initial test invocations
also exposed Git Bash's linker precedence and the fixture exporter paths
assumed by several historical Python tests. The successful reruns used
the explicit compiler paths and put the exporter at `target/debug`.
All three runs' archived config digests matched provenance. The Autonomous,
Guided and resumed Guided digests were, respectively,
`1dce1a3c79354f67ccfd7d46c7ada7afe70238ae740b6e63692b1c26800724ae`,
`e4860ca7ace25cdbcda18f698956f074c83b55ee429769daa0d77efbe1788764`
and `6f470e1e8e77cb9b1b67309b8277ded14ca53977a3eb1150b601e9e5f61b950e`.

The original Windows throughput probe ran 128 neutral vector steps with timeouts and
resets, 128 forward passes on prebuilt input tensors, and one eight-tick PPO
rollout with one optimizer minibatch and epoch. Each map size runs in a fresh
process. Timings are single measurements on an Intel Core Ultra 7 255H with
two slots and one Torch CPU thread. These measure system behavior on the
flat fixture and a deterministic capacity fixture.

```powershell
. .\scripts\windows-common.ps1
.venv/Scripts/python.exe tests/ppo/measure_full_map.py fixture
.venv/Scripts/python.exe tests/ppo/measure_full_map.py limit
```

| Valid tokens | Environment ticks/s | Policy predictions/s | PPO ticks/s | Optimizer s | Baseline / peak process working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 | 3,433.60 | 540.69 | 122.36 | 0.0257 | 248.79 / 383.13 MiB |
| 8,192 | 3,555.61 | 45.61 | 10.30 | 0.4863 | 248.54 / 509.76 MiB |

Environment timings include observation construction and terminal reset.
Policy timings use tensor inputs and exclude NumPy conversion and simulation.
PPO timings include rollout and optimization. Exactly 139,979 observation
bytes per slot produce 1,119,832 bytes of observation storage for eight
transitions. At eight environments and 256 rollout steps, dense
observation storage alone is about 273.4 MiB. Large update batches can
add substantial Torch activation memory. The bounded PPO probe does not
establish memory or throughput at that larger budget. Full-capacity PPO
throughput and dense rollout storage remain engineering concerns. The
reviewed observation correction adds 128 bytes per slot per transition
for a total of 140,107 bytes. The measurements above describe the
pre-review policy and observation; corrected full-capacity throughput
was left unmeasured in this review pass.

Verification was headless. Graphical client behavior, cross-platform
runtime and long-run throughput remain unmeasured. The pinned Horizon
checkout at `41f822b659789780f58d32c63ddfb6887ea1b8bf` stayed clean.
The tracked benchmark, fixtures, experiments, evidence and lockfiles
match the branch base. No personal saves were opened.
