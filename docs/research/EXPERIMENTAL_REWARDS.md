# Versioned RL Milestone 3: experimental reward systems

This implements the user's reward contract on merged PR #4 (`eb89971`).
Implementation verification does not establish learning quality; milestone
acceptance remains pending user approval. No comparative learning experiment
or new training course is part of this work.

| Declaration | Task | Immutable reward ID |
| --- | --- | --- |
| G0 | `guided_parkour_v1` | `experimental_sparse_v1` |
| G1 | `guided_parkour_v1` | `guided_potential_v1` |
| G2 | `guided_parkour_v1` | `ordered_landing_v1` |
| A0 | `autonomous_parkour_v1` | `experimental_sparse_v1` |
| A1 | `autonomous_parkour_v1` | `goal_potential_v1` |

All five use action v7, observation v6, `sb3_ppo_full_map_v2`, PPO gamma
0.995 and `scored_deadline_v1`. The encoder, architecture and managed PPO
defaults are unchanged. Reward `coefficients` must be empty: these IDs fix
their constants, and the validator rejects coefficient overrides. Guided
experimental profiles require at least one valid intermediate authored target.
Native course validation owns route support, clearance and uniqueness.

## Reward arithmetic

Every profile pays +10 for native success, −0.2 for native fall, and −0.2
for the native fixed episode deadline. Ordinary ticks and jump, sprint,
sneak and requested-control transitions have zero cost. Invalid native state
and physics errors fail the worker. Native success is authoritative even
when authored targets were skipped. Reporting keeps success, fall and
truncation separate from return.

The reward boundary depends on the existing `ParkourBatch`/`NativeBatch`
`position`, `landed_on`, `status` and `tick` outputs. Action v7 still reaches
the pinned `MotionWorld::controlled_simulation_tick_with_sprint_window` API
with its existing held inputs and zero double-tap window. No Horizon API,
physics code or upstream patch is required for these rewards.

Distance means Euclidean distance from exact float64 native feet to the
**closed** top rectangle, including its true Y. Each marked intermediate
uses its block's unit top face; the finish uses the entire native goal
rectangle. Distance alone cannot award contact or success.

For G1, let N be the authored intermediate count and k the count completed
in order. The objective is intermediate k+1, or the finish once k=N.
For each objective, D is the distance from its fixed anchor to that
objective's top rectangle, clamped to at least 1 block. The first anchor is
the original authored spawn; subsequent anchors are the previous marked
target's top-face center. The last D is measured from the last intermediate
center to the full finish rectangle. D is never recomputed from current
position or actual landing position.

```
q = clip(1 - d / D, 0, 1)
Phi_G = 0.5 * (k + q) / (N + 1)
F = 0.995 * Phi(next) - Phi(current)
```

Current potential starts at the authored spawn, including a possibly
nonzero value when D was clamped. A native contact on the pending target
advances k before computing next potential. This uses the existing Guided
observation contract: validated native airborne landing support equals the
pending target, provided native status is not fall. Horizon and the Rust
adapter require descent from above (or existing fall distance), below
collision, native ground/support, matching top height and horizontal hitbox
overlap. This intermediate rule does not add the finish's separate half-open
feet-center success requirement. Walking, spawn settling, proximity,
revisits and out-of-order contacts do not advance k. Hint and reward use
the same episode progress state.

G2 pays 1/N on each first eligible landing on the pending intermediate,
and nothing for proximity, revisits or skipped targets. Accumulated
intermediate payment is capped at 1, including floating-point roundoff in
the final increment. Native success still pays +10 independently of k.

A1 uses only original spawn, true native finish and current feet:

```
d0 = distance(spawn, finish top rectangle)
Phi_A = 0.5 * clip(1 - d / max(1, d0), 0, 1)
F = 0.995 * Phi(next) - Phi(current)
```

Autonomous reward construction and stepping never inspect route metadata or
ordered objectives. Adding a valid route to identical geometry leaves both
Autonomous profiles' observations, rewards and outcomes unchanged. Exact
archived course bytes still differ and remain separately fingerprinted.

Both potential profiles use Phi=0 for every scored terminal state:
success, fall and deadline. Final shaping is therefore −Phi(current),
including shortcut success. For T transitions discounted shaping telescopes
to `-Phi(initial) + gamma^T * Phi(final)`. A stationary nonterminal state
with positive Phi pays `(gamma - 1) * Phi` as specified; this is distinct
from a tick cost.

## Experimental episode reporting

Guided reporting uses the same ordered eligible native contacts as the reward
and route hint. `highest_landed` is the number k of completed authored
**intermediate** targets, from 0 through N. `first_landed_ticks` has exactly N
entries in authored order: the episode tick of the first eligible pending-target
landing, or null if it was never credited. Revisits, walking, proximity,
out-of-order contacts and contacts on fall ticks cannot populate those entries.
Native finish is recorded separately by status and `goal_landings`, including
shortcut success; it is not appended to the intermediate landing array.

`closest_to_next` is the minimum feet-to-top-rectangle distance attained during
the **current objective stage**. Guided reset starts at spawn-to-first-target
distance. Advancing an intermediate target resets the minimum to the distance
from the actual landing feet to the newly pending target. After all N targets,
the full native finish rectangle becomes pending. Autonomous keeps its
episode-wide minimum finish distance and has no intermediate targets.

No experimental proximity-based "reach" event is defined. `highest_reached`,
`first_reached_ticks` and `first_reached_simulation_seconds` are null, and Guided
per-target `reached_rates` entries are null. Reached values contribute a neutral
internal ranking key without publishing a fabricated zero. Historical tasks
retain their existing reached definitions and serialized values.

For Guided experimental batches `platform_count=N`; statistics report one
ordered `landed_rates` value per intermediate target. A window's
`highest_landed` is the maximum episode k in that window. History and the run
summary retain their existing maximum-over-recorded-episodes scope. Replay
ranking remains native success first, then ordered landing count and route
progress, then the current stage's closest approach and the existing successful
time tie-breaker. HTML labels distinguish ordered intermediate landings from
native finishes and omit undefined reach curves/rates. Autonomous HTML marks
ordered landings as not applicable and labels its native finish indicator.

These are reporting corrections following the
[PR #5 review](https://github.com/DupuisB/horizon-parkour-rl/pull/5#pullrequestreview-5907297606),
not reward or observation changes. Existing trace frames, replay manifests,
index schema, checkpoints and archived bytes are preserved. When older
experimental archives have empty per-target tick/rate arrays, HTML shows the
missing landing telemetry as unavailable instead of claiming zero landings.
Report/index reading never reconstructs or rewrites historical episode events.

## Deadline and compatibility

Portable schema 1 adds an optional object after `task`:

```json
"termination":{"version":"scored_deadline_v1"}
```

It is required for new reward IDs and forbidden for historical rewards.
Omission preserves original canonical bytes and TimeLimit bootstrapping.
Null, unknown versions, incompatible tasks, changed gamma and old
policy/action/observation IDs are rejected by the Rust validator. The
existing named-route canonical SHA-256 remains
`675afa4d6e6f572b66a1c3aa99d8fa5a1f8b636a876f73c071c71344c2c9a953`.

A scored deadline retains native `truncated`, Gymnasium `truncated=True`
and `terminated=False`. SB3 receives done=True, the terminal dictionary
before autoreset and `TimeLimit.truncated=False`. This prevents SB3 2.7.1's
terminal-value addition to rollout reward. Native success and fall also end
continuation. Native success on the final allowed tick wins over deadline.
Historical `native_sparse_v1` and other reward contracts retain their flags
and arithmetic.

A segment stopping because of wall-clock or applied-tick budget does not
alter native episode status, charge a deadline or zero potential. The
existing worker discards incomplete rollouts and saves the last optimized
policy. Resume creates fresh episodes and RNG streams under the existing
managed restore contract.

The termination ID is projected into settings and provenance, covered by
canonical identity and embedded in checkpoint semantic metadata. Resume
rejects changed reward/termination contracts before deserialization through
the resolved-config compatibility gate. Restore additionally verifies embedded
semantics, model/Adam state and config identity. Full-map source fingerprints
include the new reward module. Original entry-point defaults are unchanged.

## Bounded use

Use the existing Windows build environment and prepared resources from
[Milestone 2](HELD_CONTROLS_FULL_MAP.md). This is one implementation rollout:

```powershell
uv run --project configs --locked --python 3.12.14 python scripts/resolve-config.py A1 --output .local/a1-smoke.json task.fall_below_y=59 task.max_ticks=4 training.envs=2 policy.n_steps=4 policy.batch_size=8 training.steps=8 training.seconds=60 training.evaluation.sampled_episodes=1
$identity = (Get-FileHash .local/a1-smoke.json).Hash.ToLowerInvariant()
.venv/Scripts/python.exe scripts/overnight.py start-config .local/a1-smoke.json $identity --course-file fixtures/courses/flat-platform.json --root .local/a1-smoke-runs
```

For Guided, mark the existing six-jump fixture in scratch without changing
geometry, spawn or native finish:

```powershell
.venv/Scripts/python.exe -c 'import json; from pathlib import Path; c=json.loads(Path("fixtures/courses/six-jump.json").read_text()); c["route"]={"version":1,"targets":[b["position"] for b in c["blocks"][2:-1]]}; Path(".local/guided-fixture.json").write_text(json.dumps(c))'
```

Resolve G0, G1 or G2 with the same bounded overrides and pass that scratch
file as `--course-file`. Default declarations retain the existing managed
budget and do not constitute a preregistered learning study.

## Scientific and engineering limits

Reward equations and scored horizon are explicit user choices. They do not
establish effects on exploration, convergence, native completion,
generalization or route choice. Ordered rewards can favor an authored detour
while native success allows shortcuts. Potential invariance arguments concern
the specified discounted augmented state and terminal contract; finite
optimization, compressed inputs and partial physical observability remain
practical limitations. No reward tuning, course design, encoder change or
comparative PPO study was performed.

Dense 8,192-block rollout storage, CPU attention cost, cross-platform
determinism and unresolved vanilla wall/sprint parity remain limitations.
The prior 8,192-token timing in Milestone 2 remains historical evidence and
is not a measurement of these profiles. New bounded measurements and exact
verification results follow below.

## Verification on Windows, 2026-11-14

The isolated `codex/experimental-reward-profiles` worktree started from
`eb899715216675d8290a35428f66151a7716a54b`, without moving local `main`.
Windows MSVC 19.51.36256, Rust 1.99.1, CPython 3.12.14, SB3 2.7.1,
Torch 2.9.1+cpu and the existing prepared Minecraft 26.3 bundle were used.
The host CPU is Intel Core Ultra 7 255H. The
[exact scratch environment and Git Bash compiler adapters](evidence/experimental-rewards/verification-environment.txt)
record resource, compiler, Python, exporter and private temporary paths.
PowerShell commands below ran after `. .local/task-env.ps1`; Bash verification
used `.local/run-verification.sh`. No graphical client or personal save was opened.

| Exact command or check | Final result |
| --- | --- |
| `uv sync --locked --no-install-project --group ppo --python 3.12.14` | Passed; locked worker environment installed. |
| `.venv/Scripts/python.exe -m maturin develop --release --locked` | Fresh release extension built and installed; Cargo build took 17m39s. |
| `bash scripts/setup.sh` | Passed compiler/linker probe and confirmed the Horizon pin. |
| `bash scripts/verify.sh` | Passed 36 Rust tests and tooling failure paths. |
| `bash scripts/verify.sh --horizon` | Passed 73 Rust tests and tooling failure paths; one opt-in throughput test ignored. |
| `cargo build --locked --manifest-path rl-config/Cargo.toml` | Passed. |
| `cargo test --locked --manifest-path rl-config/Cargo.toml` | Passed one Rust test. |
| `cargo clippy --locked --manifest-path rl-config/Cargo.toml --all-targets -- -D warnings` | Passed. |
| `uv run --project configs --locked --python 3.12.14 python -m unittest discover -s tests/config -v` | Passed 12 tests, including all five profile mappings, independent termination/gamma gates and the original canonical digest. |
| `uv lock --project configs --check` | Passed. Both lockfiles remain unchanged. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/rewards -v` | Passed seven resource-independent exact arithmetic, cap and telescoping tests. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_experimental_rewards.py -v` | Passed six native reward tests. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | Passed 39 tests. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | Passed 90 tests, including four new experimental PPO tests and 24 fixed-critic collector cases. CPU thread environment variables were all 1, as in `verify-python.sh`. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | Passed 67 tests. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` | Passed. |
| `cargo test --locked --features python --lib python::tests` | Passed one native-prefix error test. |
| `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark` | Passed. |
| `cargo test --locked --features viewer --bin replay-viewer` | Passed eight tests, including controlled-tick replay and restart. |
| `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml` then `.venv/Scripts/python.exe tests/integration/replay_contract.py tests/integration/replay-reader/target/debug/wave1-replay-contract.exe` | Passed legacy, managed, damaged, ordered and held-v7 production-reader regressions. The generated build directory was subsequently moved under ignored `.local/reader-target`. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | Passed 1,140 frozen cases, 200 stored witnesses and their perturbation sample. |
| `git diff --exit-code dc8548a -- benchmark/m5b2-v1` | Passed; frozen benchmark files unchanged. |
| `git diff --exit-code origin/main -- experiments fixtures Cargo.lock uv.lock configs/uv.lock` | Passed; historical experiments, checkpoints, fixtures and locks unchanged. |
| `.venv/Scripts/python.exe .local/check-integrity.py` (program preserved in the environment transcript) | All 202 digests in ten manifests matched; the original main checkout, Horizon and baseline Git references were clean. |
| `git -C C:/Users/benyo/Documents/MinecraftAI/horizon diff --exit-code 41f822b659789780f58d32c63ddfb6887ea1b8bf --` and `status --short` | Passed with no changes; HEAD remained the reference commit. |

The PPO tests verify finite gradients and updates in every feature branch for
all five profiles, exact checkpoint weights/Adam persistence, wrong semantic
tags and config identity rejection, pre-deserialization reward/termination
transfer rejection, deadline targets, terminal dictionary capture, autoreset
and nonterminal segment stops. Existing historical protocol tests retain their
original-build rejection gate; the historical catalog was not relaxed.

The initial config test run still expected draft declarations and failed five
subcases; it was replaced by the now-authorized runnable-profile checks.
The first native run had five passes and one invalid fixture: its marked target
overlapped spawn support, which M1 forbids. The corrected test asserts that
rejection. The first PPO run had seven failing subcases caused by test expectations:
six compared a long-cap terminal clock against a shortened-cap clock, and one
retained SB3's mutable reward array before its historical bootstrap addition.
Tests now compare the correct cap clock and copy the raw environment reward.
The complete final suites above passed without changing native or historical
reward semantics. The first Bash compiler probe also failed because MSYS
rewrote MSVC slash flags; the recorded adapter fixes that invocation. An initial
whitespace check caught CRLF in the new milestone text. The final branch-wide
check also caught Windows newlines in newly created tests and evidence files.
Those files were normalized to LF in a separate cleanup commit; pre-existing
historical document bytes are preserved.

## Managed lifecycle smoke evidence

Each profile used the bounded resolution/launch commands above with its own
name/output/root. G0/G1/G2 used the unchanged six-jump geometry with scratch
route markers; A0/A1 used the existing flat-platform fixture. All five finished
at eight applied and eight optimized ticks, four Adam steps and a verified
checkpoint/report. G1 additionally ran:

```powershell
.venv/Scripts/python.exe scripts/overnight.py resume <G1-run> --trust-local-archive --checkpoint-ticks 8 --seconds 60 --steps 8 --root .local/m3-smokes/G1-resume
.venv/Scripts/python.exe scripts/index-runs.py --root .local/m3-smokes --run g0=G0/<run> --run g1=G1/<run> --run g2=G2/<run> --run a0=A0/<run> --run a1=A1/<run> --run g1-resume=G1-resume/<run>
```

The resumed segment applied/optimized eight more ticks, reaching 16 cumulative
model ticks and eight Adam steps. Indexing accepted six archives and 12
snapshots without warnings. [Run paths, canonical identities and checkpoint digests](evidence/experimental-rewards/managed-smokes.json)
identify the exact runs. All archived canonical bytes and checkpoint hashes
matched provenance/journals. A scratch polling helper initially hit a transient
PermissionError while reading a replacing Windows state file; a bounded retry
allowed inspection of the already-running worker. No worker failed and no
production persistence contract changed.

These are implementation smokes only, totaling 48 new managed applied ticks
across the five initial runs and one resumed segment. They are not a comparison
of learned policies or a course completion result.

## Bounded resource probes

After native builds and correctness suites finished, each command below ran
in a fresh process for each profile in `G0 G1 G2 A0 A1`:

```powershell
.venv/Scripts/python.exe tests/ppo/measure_full_map.py fixture --profile <profile>
.venv/Scripts/python.exe tests/ppo/measure_full_map.py limit --profile <profile>
```

The existing probe measures 128 two-slot neutral vector steps (including
deadlines/autoresets), 128 two-slot policy calls on prebuilt tensors, and one
eight-transition PPO rollout with one minibatch/epoch. It keeps the v2 encoder
and uses gamma 0.995 for experimental profiles. Other unspecified PPO settings
are the existing probe's SB3 defaults; the registered managed training defaults
were not edited. This is single-sample engineering evidence, with no warmup
normalization, repetition estimate, CPU affinity or frequency control. Differences
among profile rows cannot identify reward overhead or learning quality.

| Profile | Valid tokens | Environment ticks/s | Policy predictions/s | PPO ticks/s | Optimizer s | Peak working set MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [G0](evidence/experimental-rewards/throughput-G0-fixture.json) | 6 | 3,454.41 | 647.25 | 130.99 | 0.0272 | 381.29 |
| [G1](evidence/experimental-rewards/throughput-G1-fixture.json) | 6 | 4,001.53 | 579.22 | 127.50 | 0.0275 | 381.48 |
| [G2](evidence/experimental-rewards/throughput-G2-fixture.json) | 6 | 7,588.92 | 1,295.55 | 295.41 | 0.0118 | 381.55 |
| [A0](evidence/experimental-rewards/throughput-A0-fixture.json) | 6 | 12,225.23 | 712.91 | 300.78 | 0.0129 | 381.75 |
| [A1](evidence/experimental-rewards/throughput-A1-fixture.json) | 6 | 14,222.38 | 954.62 | 323.50 | 0.0115 | 382.39 |
| [G0](evidence/experimental-rewards/throughput-G0-limit.json) | 8,192 | 11,847.68 | 84.22 | 17.83 | 0.3236 | 510.49 |
| [G1](evidence/experimental-rewards/throughput-G1-limit.json) | 8,192 | 11,038.67 | 91.27 | 15.12 | 0.3429 | 511.13 |
| [G2](evidence/experimental-rewards/throughput-G2-limit.json) | 8,192 | 12,532.98 | 107.92 | 26.81 | 0.2098 | 511.02 |
| [A0](evidence/experimental-rewards/throughput-A0-limit.json) | 8,192 | 14,924.33 | 114.57 | 27.73 | 0.2204 | 511.89 |
| [A1](evidence/experimental-rewards/throughput-A1-limit.json) | 8,192 | 13,150.39 | 130.28 | 28.25 | 0.2092 | 512.28 |

Every probe stored 140,107 observation bytes per slot and 1,120,856 bytes for
eight rollout observations. Default eight-environment, 256-step dense observation
storage alone would be 273.65 MiB, excluding Torch activations and all other
buffers. The measured working sets apply only to the tiny rollouts; larger
rollout/update memory and sustained throughput remain unmeasured. The 8,192-token
capacity fixture is the pre-existing deterministic test fixture, not a training
course. The earlier Milestone 2 table remains unchanged as historical evidence.

Graphical acceptance, cross-platform determinism, long-run training, comparative
learning quality and reward tuning were not run. The opt-in Rust throughput test
was intentionally skipped in favor of the bounded profile-specific probes.
Implementation is ready for user review; milestone acceptance is still pending.

## PR #5 reporting review follow-up, 2026-11-14

The [review of `0e8dcc988f53f97bef5e8f6ad402508ec4f90168`](https://github.com/DupuisB/horizon-parkour-rl/pull/5#pullrequestreview-5907297606)
correctly identified dropped landing telemetry, finish-based Guided approach
ranking and suppressed target rates. The correction is committed at
`777e43d1b4b7fbcb0777f39a29537d6fa86f167c` on the existing isolated feature
branch. The reporting contract above now applies to new experimental episodes.

Changed implementation files are `python/horizon_parkour/experimental_rewards.py`
(first landing ticks and stage distance), `full_map.py` (intermediate count),
`six_jump.py` (neutral undefined-reach ranking key), `scripts/overnight_train.py`
(nullable reach, landing statistics, History and evaluation labels), and
`scripts/overnight_report.py` (target labels/rates, undefined reach and older
experimental telemetry). Pure/native tests were extended and
`tests/ppo/test_experimental_reporting.py` exercises the complete reporting path.
No config, Rust physics, action/observation encoding, PPO/deadline implementation,
reward coefficients, potential function or encoder was changed.

The deterministic contact test uses only the existing flat-platform geometry
with two valid scratch route markers and an airborne test spawn. Native contacts
occur at tick 6 on target 1, tick 18 on target 2, and tick 31 revisiting target 2.
The completed episode reports `highest_landed=2` and
`first_landed_ticks=[6,18]`; each stage transition resets its closest distance,
and the revisit adds no progress. A two-slot training fixture yields first-tick
arrays `[6,null]` and `[6,18]`, window landing rates `[1,0.5]`, null reach
metrics, and selection of the two-landing replay. Scripted sampled evaluations
yield rates `[1,1]`. The production History/publisher writes valid recordings;
the report and unchanged index reader accept the selected tick-6/18/31 trace.
Another native test walks toward the finish in one slot and toward the pending
target in the other after the same first landing: the latter ranks higher even
though its finish distance is larger. Walking does not credit target 2.

The reporting integration tests create valid random-weight checkpoints only;
they perform no learning. The existing broad PPO regression suite retains its
bounded implementation smoke updates. No learning-quality experiment was run.

### Reward and compatibility evidence

[Exact parity evidence](evidence/experimental-rewards/pr5-reporting-parity.json)
compares the reviewed reward engine with the corrected engine over 15 native
cases: each profile at success, fall and deadline. All 280 transitions have
identical reward component dictionaries, episode reward totals, potential values
and ordered advancement. The potential function's AST and the gamma/scale
constants are identical. The scratch command was
`.venv/Scripts/python.exe .local/pr5-reward-parity.py`; the evidence records both
source digests and every case's status/contact ticks. The
[verification transcript](evidence/experimental-rewards/pr5-reporting-verification.txt)
preserves that scratch program and its final output.

Historical trace frames, archive/index schemas and stored experiment bytes
remain unchanged. Old experimental empty per-target arrays are displayed as
unavailable; no missing event is inferred. A test hashes every file before and
after report/index reads to verify no archive rewrite. Existing source-bound
checkpoint restore gates remain in force, including original-build requirements
for incompatible historical source fingerprints.

### Review verification

Commands used the same recorded scratch Windows environment, with one Torch
thread for PPO tests. The final commands and outcomes are recorded below.

| Exact command/check | Final result |
| --- | --- |
| `bash scripts/setup.sh` | Passed compiler/linker probe and reference pin check. |
| `bash scripts/verify.sh` | Passed 36 Rust tests and tooling failure paths. |
| `bash scripts/verify.sh --horizon` | Passed 73 Rust tests and tooling failure paths; one opt-in throughput test ignored. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/rewards -v` | Passed 8 tests. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_experimental_rewards.py -v` | Passed 7 tests, including two native ordered landings and a revisit for G0/G1/G2. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | Passed 40 tests. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_experimental_reporting.py -v` | Passed 4 focused tests, including native History/ranking/statistics/report/index integration and read-only compatibility with pre-fix telemetry. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | Passed 94 tests on the final implementation, in 222.447 seconds. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | Passed 67 tests on the final implementation, in 43.855 seconds. |
| `uv run --project configs --locked --python 3.12.14 python -m unittest discover -s tests/config -v` | Passed 12 tests. |
| `cargo test --locked --manifest-path rl-config/Cargo.toml` | Passed one Rust test. |
| `uv lock --project configs --check` | Passed; authoring lock unchanged. |
| `cargo test --locked --features viewer --bin replay-viewer` | Passed 8 tests. |
| `.venv/Scripts/python.exe tests/integration/replay_contract.py .local/reader-target/debug/wave1-replay-contract.exe` | Passed legacy, managed, damaged, ordered and held-v7 production-reader regressions; unchanged reader sources/executable reused. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | Passed 1,140 cases, 200 stored witnesses and their perturbation sample. |
| `.venv/Scripts/python.exe .local/pr5-reward-parity.py` | Exact reward/component/potential/progression parity on 280 native transitions across 15 cases against reviewed HEAD; identical potential AST. |
| `.venv/Scripts/python.exe .local/check-integrity.py` | All 202 archived digests in ten manifests matched. Frozen benchmark and original main/Horizon/baseline references unchanged and clean. |
| `git diff --exit-code 0e8dcc9 -- configs rl-config src python/horizon_parkour/ppo.py python/horizon_parkour/map_policy.py benchmark experiments fixtures Cargo.lock uv.lock` | Passed; protected code, defaults, locks and evidence unchanged. Observation encoding/space AST comparisons also passed. |
| `git diff --check 0e8dcc9` | Passed. |

The first focused reporting run had one error in its sparse Guided subcase:
Windows error 1175 while replacing the scratch heartbeat between initial and
completed state. No reporting or reward assertion failed. The test now checks
initial unavailable reach in memory and writes/checks the completed heartbeat
once, avoiding an unrelated repeated-write stress case. Production persistence
and retry behavior were not changed; their existing archive regressions were
rerun. The corrected focused reporting suite passed all four tests.

The original throughput/memory samples above remain evidence from before this
reporting correction and were not rerun or relabeled as current measurements.
GUI acceptance, cross-platform parity, sustained throughput, independent CI and
PPO learning quality remain outside this correction. The opt-in Rust throughput
test was ignored. Original main, Horizon and baseline references, frozen
benchmark files and historical experiments remain untouched. PR #5 remains a
draft; user review and milestone acceptance are still required.
