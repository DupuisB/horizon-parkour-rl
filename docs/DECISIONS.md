# Architecture decisions

## Versioned RL Milestone 3 — Experimental rewards and scored deadlines

Use four new reward IDs for the five user-specified profiles; G0/A0 share
sparse arithmetic. Fix constants inside these IDs and reject coefficient
and gamma overrides. Reuse native intermediate landing eligibility and
Guided progress state. Normalize each objective by the distance from its
fixed authored anchor to its top rectangle, including the full native
finish. Autonomous reward code does not read routes.

Add an optional `termination` object to schema 1, omitted from historical
serialization. Require `scored_deadline_v1` only for new rewards. Preserve
native truncation and terminal observations while disabling SB3 TimeLimit
value addition for this contract. Segment budgets remain external stops.
Bind termination to config, provenance and checkpoints. This implements the
user's objective without changing historical rewards, encoder or PPO defaults.
See [definitions, limitations and evidence](research/EXPERIMENTAL_REWARDS.md).

## Separate repository — final
Rationale: independent research history and no changes to the reference checkout. Alternative: develop inside Horizon; rejected to preserve separation.

## Reuse controlled tick — provisional
Rationale: measured existing composed tick and existing parity work. Alternatives: rewrite or extract physics; defer both until evidence justifies a change and approval is given.

## Pin Horizon — final
M2a pins `horizon-client-lib` and `horizon-core` as Git dependencies at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. Cargo resolves the sibling crates from that source. The consuming workspace repeats Horizon's `[patch.crates-io]` entries for `naga`, `wgpu-hal` and `libmimalloc-sys` using the same Git revision because Cargo applies patches only at the root. Cargo resolved and built the patched packages and records their sources in `Cargo.lock`.

The baseline's path-based setup would require a separate checkout and revision validation for each build. A pinned Git dependency lets Cargo acquire and verify the source directly. The opt-in `horizon` feature keeps client compilation and game data out of course-only verification, while Cargo still resolves the dependency graph in the shared lockfile.

## Determinism — provisional
Explicitly own and reset relevant player, world and RNG state; verify repeatability rather than assuming cross-platform bit identity. Alternative: best-effort nondeterminism; rejected for validation.

## Course format v1 — implemented in M1

The [course format](COURSE_FORMAT.md) uses strict, versioned JSON with explicit block placements and coordinate-sorted output. Explicit geometry lets later tools reconstruct a generated course independently of generator code or seed. A closed list of two full blocks keeps format validation independent of Horizon's registry. Registry resolution and player-sized collision checks belong to the M2b environment.

## Static world reset — implemented in M2b

Keep the course geometry resident and snapshot Horizon's player and world RNG. For static stone and cobblestone, the controlled tick has no scene geometry or clock writes and the host performs no separate world tick. Cloning the native player captures the movement attributes and private tick history as well as the public observation fields. The native tick test checks that course geometry retains its revision through the episode. [Environment reset](ENVIRONMENT.md#world-and-reset).

## World ownership — implemented in M4a

Give each slot its own Horizon world and share the prepared resource tables by reference. The controlled tick borrows the mutable scene, which owns the RNG and collision inputs. Separate worlds keep those inputs under the same ownership as the player and episode. Horizon already interns uniform sections. Further geometry sharing can be evaluated independently if measurements on larger courses warrant it. [Ownership and measurements](INDEPENDENT_ENVIRONMENTS.md).

## Batch validation — implemented in M4b

Use a dense action slice and an owned result vector in stable slot order. Preflight all slots with the individual step validator before any ticks. Both APIs then use the same tick and outcome path. Callers own reset timing. A native tick failure returns the completed prefix and the failed ID, preserving the individual step's reset requirement without cloning Horizon worlds for rollback. [Batch contract](ENVIRONMENT.md#synchronous-batch-stepping).

## Bounded platform generation — implemented in M5a

Generate one layer of rectangular platforms separated by empty rows. This makes non-overlap and spawn clearance follow from the geometry and lets v1 validation check the finished course directly. Check the block budget against the largest possible layout before sampling so every seed shares the same configuration validity. Archive the complete v1 JSON for replay. [Generator contract](GENERATION.md).

## Bounded control search — implemented in M5b1

Use a finite, seeded grid of scripted controls for single jumps and let the environment judge landings. Confirm successes in a fresh environment and save the exact actions and observations so replay is independent of candidate ordering. Classify budget exhaustion as unresolved and evaluate distinct geometries to keep recurring generator layouts from inflating sample counts. [Search, replay and evidence](REACHABILITY.md).

## Geometry-based benchmark splits — implemented in M5b2

Hash sorted block placements and the goal so labels, seeds, block order and initial-state variants cannot create duplicate geometry across splits. Use witnessed standard-spawn layouts and assign fixed per-category quotas in geometry-hash order. Freeze validation and evaluation membership for this benchmark version. Store witness actions separately from course references, and check those actions against a digest of the full replayed trace. [Identity and split procedure](CALIBRATION.md#frozen-benchmark-and-evidence).

## In-process Python binding — implemented in M6a1

PyO3 and maturin provide typed calls and exceptions while keeping worlds resident in the Rust process that runs the Python policy. A C ABI with ctypes would require a manual ownership and error protocol. A subprocess protocol would add transport and serialization to every decision. The optional Cargo feature uses self_cell to retain an owned resource reference alongside the existing borrowed environment set. The native wrapper packs each batch's float32 observation rows into one buffer and NumPy reads it in Python. One native call steps the active slots in order. Python owns the Gymnasium spaces and explicit reset and mask contract. [Python interface and setup](PYTHON_RL.md), [PyO3 distribution guide](https://pyo3.rs/v0.28.2/building-and-distribution.html), [maturin project layout](https://www.maturin.rs/project_layout.html).

## Optional policy heading control — implemented in M6a2

Keep the fixed-heading v1 controls for existing callers and straight-jump
training. Add a categorical heading component in v2 that can replay all M5b1
input headings at native precision. The options depend only on course geometry
and the spawn pose and share the M5b1 angle calculation. This keeps the action
space compatible with categorical PPO, while limiting yaw to seven choices.
[Policy action specification](PYTHON_RL.md#policy-action-v2).

## Optional approach potential — implemented in M6a3

Keep the native reward and outcome as the evaluation reference. The PPO
configuration can add a discounted potential difference using exact feet
coordinates from batch info. The launch direction points horizontally from
spawn toward the nearest point of the goal footprint. The first gap in the
level runway along this ray sets the distance scale. Let `d(s)` be the
projection of horizontal displacement from spawn onto that direction, and
`L` the distance from spawn to the edge. Then `p(s) = clip(d(s)/L, 0, 1)`
and the potential is `Φ(s) = α p(s)`. The PPO reward is
`native_reward + gamma * next_potential - current_potential`. The spawn,
terminated states, and truncated states have zero potential. The
configuration key `approach_reward_scale` defaults to zero. M6a3 uses
α = 0.10 and PPO's existing γ = 0.99. A shaping term is bounded in
absolute value by α. The complete discounted shaping sum telescopes to
zero from spawn, even for oscillations. SB3 still bootstraps from the
terminal observation at a timeout, as it did in M6a2. The telescoping
identity applies to rewards returned by the environment.

## M6a4 grounded runway approach task

The optional `grounded_runway_approach_v1` task tests directed movement on
the original seed-17 training course. It uses the same Horizon ticks, spawn,
421 features, v1 controls, 40-tick limit and fall threshold Y = 60. The default
task still uses native landing and sparse rewards.

Use the M6a3 runway ray and length L. A scoring position requires Horizon's
grounded flag, feet within 1e-6 blocks of the spawn-height top face, and the
feet center inside an exposed level block connected to spawn by horizontal
block faces. Progress is the along-ray displacement divided by L. Each
grounded crossing of 25%, 50% and 75% pays +0.10 once per episode. A scoring
position with along-ray displacement in `[max(0.75 × L, L − 1), L)` pays
an additional +1.00 and terminates as success. The lower bound keeps all three
milestones attainable before termination. For seed 17, the ray points +Z
from Z = 0.5, L is 3.5 blocks, and the target is Z in [3.125, 4.0) on the
starting platform at Y = 64. A completed episode earns +1.30 in total.
Horizon still detects falls and invalid states and ends those episodes with
zero reward on that tick. A native goal landing reached without the approach
terminates as `missed_approach` and pays zero. A valid approach takes precedence
on the time-limit tick. The time limit itself pays zero, and earned rewards
remain in the return.

## M6a5 forward takeoff task

The optional `forward_takeoff_v1` task uses the existing level starting
platform and the projection from spawn toward the nearest goal point.
The launch region is the final 2.5 blocks of that projection before the
runway edge, clipped at spawn, with the feet center over the connected
starting surface at spawn height and Horizon reporting ground contact.
On the seed-17 course this is Z in [1.5, 4), X in [0, 5) and Y = 64
(with a 1e-6 contact tolerance). The final block alone would exclude the
known sprint jump, which launches at Z = 1.67150038 and lands at Z =
5.25701988. Rounding the witness's 2.3285-block distance back from the
lip to a half-block boundary includes that trajectory and leaves room
for later timings and different speeds. Scripted sprint jumps at ticks
10 through 13 also land. A separate walk-speed jump at tick 14 satisfies
the takeoff task. The region describes where a grounded launch is valid
for this diagnostic. Native landing still depends on speed and alignment.

The task inspects Horizon's `MotionWorld::controlled_simulation_tick`
outputs and the `MotionEvent::Health(HealthEvent::Statistic { name: "jump", .. })`
emitted by `jump_from_ground` in the pinned build. The pre-tick state must
be grounded in the region. The post-tick state must be airborne, with both
upward displacement and positive vertical velocity. Horizontal displacement
and post-tick velocity must both project positively toward the gap.
Optional native movement telemetry reports the event and full-precision
velocity outside the policy observation. The policy still sees the original
421 features and uses the same four discrete controls.

The first grounded arrival in the launch region earns +0.10. The first
valid takeoff earns +1.00 and ends the episode immediately, including on
the tick limit. All other transitions earn zero beyond the one-time
arrival payment. A native landing without a qualifying departure ends as
`missed_takeoff`. The task and its reward state reset per slot. The original
approach and landing tasks retain their own rewards and outcomes.

## M6a6 native landing fine-tuning

Use the original sparse landing task as the sole training objective. Restore
the M6a5 policy and Adam state into a new native environment with the same
course, observation encoder, actions and PPO settings. Preserve the cumulative
timestep counter and derive the new segment seed as for checkpoint resume.
Measure valid launches and clearance from native movement telemetry outside
the training objective. A takeoff payment could reward departures that miss the
goal and, without a one-time guard, could favor repeated hops. Frozen sampled
rollouts already produced native landings with the sparse reward, so M6a6 used
that reward for its entire budget. [Protocol and results](M6A6_LANDING.md).

## M6b2 fixed course slots and continuation budget

Use one synchronous slot per predeclared v1-witnessed course. The
geometry and witness filter fixes the roster before policy inference.
Keeping the original 128 rollout steps per slot and 256-example
minibatches gives 1,024 transitions per rollout with eight slots.
The 131,072-tick budget then permits 128 complete rollouts and equal
allocation of 16,384 ticks per course. This changes the number of
PPO updates relative to M6a6's 16-slot configuration. Restore the
M6a6 Adam state and the cumulative counters, and derive the seed
using the prior continuation rule. Evaluate the fixed final
checkpoint with the M6b1 seeds and repeat the original M6a6
retention protocol. [Protocol and results](M6B2_MULTI_COURSE_PPO.md).

## M6b3 restore rollout size with steps per slot

Keep the ordered eight-course M6b2 batch and set `n_steps` to 256
when loading the original M6a6 checkpoint. This restores the 2,048
transitions per rollout of M6a6's 16 slots at 128 steps each. The
checkpoint loader builds the buffer at the requested size and restores
the policy and Adam state. Keep the 256-transition minibatch, four
epochs, and 131,072 applied ticks. This changes the number of collection
and optimization cycles from 128 to 64, with eight minibatches per
epoch instead of four. Each course contributes exactly 256 transitions
to each rollout and 16,384 to the continuation.

## M6b4 balance applied ticks at episode boundaries

Keep eight stable PPO slots. Give each slot four disjoint, resident native
worlds and step one world per slot through the existing masked batch API.
Start with the M6b3 assignment. A seeded shuffle assigns the added worlds
so each slot has two straight and two diagonal courses. On each terminal
reset, choose the course in that slot with the fewest applied ticks over
the whole continuation. Break ties by the frozen pool order. This limits
exposure differences from variable episode lengths to at most one episode
within a slot. The pool restriction keeps slot ordering and RNG seed offsets
stable without changing Horizon or the native batch API. Training windows
count actual steps and completions and preserve the active episodes and
cumulative scheduling counters.
[Selection and verification plan](../experiments/m6b4-plan/README.md).

## M6b5 resume from an archived optimizer checkpoint

Restore M6b4 policy, Adam and SB3 counters. The archive preserves course
tick totals, so initialize each unchanged slot pool from those totals.
Start fresh native episodes on the least-exposed course in each pool and
seed the new segment with the same seed derivation used in M6b4. The old
RNG streams and in-flight native episodes cannot be restored from this
archive. Preserve the new episodes and exposure counters across reporting
and PPO rollout boundaries.
[Frozen continuation protocol](../experiments/m6b5-plan/README.md).

## M7b keep camera and diagnostics separate from replay state

Use Horizon gizmos for the path and markers and the shared HUD atlas for
the player skin and diagnostic text. Build the path from adjacent
recorded feet positions and mark each native jump event at the preceding
recorded feet position. This matches the headless takeoff summaries.
Draw the path and markers over terrain so the final position stays
visible during a fall. The goal outline uses the M1 block bounds with a
small vertical display offset. Camera settings and the overlay toggle
live beside the replay cursor. The renderer reads the selected sample
and each arrow press or playback advance changes only the cursor.
[Viewer design and verification](M7B_REPLAY_DEBUGGING.md).

## M8 shape progress within one full-course objective

Use native airborne landing contacts for individual block rewards and retain
the native finish predicate. A segment's route high-water mark bounds the
shaping reward. The furthest genuine landing updates the route observation
while the original spawn and episode lifecycle apply to the whole course.
Use authored-course observation v2 and keyboard action v3 to expose
direction and diagonal heading without altering archived policies. Resume
creates an independent run using the selected checkpoint and fresh native
episodes. [Reward, interfaces and lifecycle](SIX_JUMP_OVERNIGHT.md).

## M8a0 link the Parkour AI trait mod into a staged client

Use Horizon's generated `Hooks` and `Host` API and the same
`entry::main_with` registration used by the native launcher. Stage the
pinned commit in ignored local storage and overlay its small executable
entry point with ours. This keeps Horizon's own workspace, lockfile,
Cargo patches and game library in the build. It also avoids installing
a native package into the user's launcher instance. The local build
uses the HUD hook and retains the same integrated-server lifecycle.

Keep the simulator, PPO runner and standalone viewer as separate
processes. Course v1, recorded trajectories and experiment metadata are
the boundaries for sharing data.
[Native API assessment](M8A0_NATIVE_MOD.md).

## M8a read on the integrated server and publish through the M1 writer

Use explicit integer marker commands and a spawn marker from the
authoritative player pose. Read the bounded cuboid during the command,
after checking resident chunks. This preserves the exact selected
geometry and keeps the world read coherent within a server turn.
Send the snapshot to a course-only process off the server thread so
the staged client can keep Horizon's lockfile. Reuse the M1 writer
and publish atomically with an exclusive destination.
[Workflow and evidence](M8A_COURSE_AUTHORING.md).

## M8b render recorded poses through the native world canvas

Use the pinned world's submission hook and baked player layer to draw
a tinted model independently of the entity registry. The integrated
server owns geometry validation. It checks a bounded volume including
the recorded path and clears the replay when the volume changes or
unloads. Client ticks select immutable replay rows. Use the original M1
file beside the M7 trace to preserve the course's coordinates and let
existing archives keep their format.
[API, file conventions and evidence](M8B_NATIVE_REPLAY.md).

## M8c1 publish saved evaluation history outside the client

Publish a versioned index of archived evaluation representatives using
relative file references. Read completed journal rows within the captured
heartbeat's tick counts. Use the archived completion denominators and
route progress. Bind the index to the exact M1 and M7 files with SHA-256
and leave reports and checkpoints in place. The native mod reads only
the index and selected trace contents, then uses the existing
integrated-server geometry check and recorded-pose cursor.
[Archive formats and browser workflow](M8C1_TRAINING_HISTORY.md).

## M8c2 hand off training to the existing detached worker

Limit launch to the integrated Creative owner over the in-memory
connection and validate allowlisted course fixtures before handoff.
Use the overnight worker's durable heartbeat, journals and stop file.
Hold a managed-worker lock in the detached process for its full
lifetime so duplicate protection survives game exit and a missing
experiment directory. Publish the latest run identity before spawning
and refresh the bounded managed catalog on request. Keep the offline
index and original Horizon checkout read-only.
[Controls and verification](M8C2_TRAINING_CONTROLS.md).

## M8c3 rank actual training episodes and publish them independently of checkpoints

Reuse the rollout's native episode capture before reset. Promote runs
by native success and task progress. Keep the highest training reward
and fixed-seed evaluation results separate. For an arbitrary export,
a grounded goal-distance record gives bounded progress credit without
assuming ordered platforms. Preserve the complete M1 export and bind
the live manifest to its geometry, course bytes and immutable trace.
The native client reads durable metrics and stages newer recordings
in the background, then validates and swaps poses at a replay boundary.
[Course, reward and playback contract](M8C3_CUSTOM_COURSE_TRAINING.md).
## Native Windows migration (M9w)

Keep WSL repositories and all historical evidence unchanged. Clone real remotes,
then import every source ref under `refs/migration/source`; retain bundles and
original Git databases for local objects and reflogs. The baseline directory
had no repository, so its first Windows commit records its original evidence.

Use Windows MSVC Rust 1.99.1 and the existing pinned Python 3.12 PPO stack.
Keep the SDK local through checksum-pinned Microsoft packages. Archive the exact
Horizon pin into a disposable build stage, preserving the established native mod
and local-owner patch. Add only the Windows guarded reader and its small handle
query helper; retain the client's `forbid(unsafe_code)` policy.

Windows byte-range lifetime locks cannot use Unix descriptor handoff. Hold the
controller transaction until the detached Windows child acknowledges ownership
of both lifetime locks. Continue using cooperative stop files and durable
journals; never trust a reused PID for liveness. Publish with `ReplaceFileW` on
Windows so a reader can retain the previous manifest handle. Keep exclusive
immutable replay names, hashes, and replay-boundary adoption unchanged.

New scientific text uses UTF-8 with LF on every platform. This reproduces frozen
selection and checkpoint-evaluation evidence without editing historical files.
Map only explicitly known historical Linux roots; preserve archive provenance
and the strict resume compatibility gate. Record Windows runs separately.

## R2a — Bind historical evaluation protocols (Audit 3 A03-04)

Bind the historical evaluator to its checkpoint digest, task, course geometry,
episode settings, semantic implementations and evaluation settings before loading
models. Preserve trusted M6a archives through a reviewed compatibility catalog;
require named protocols for intentional transfer. New bindings include native
binary and package identity. This is a consistency gate for trusted artifacts,
not a checkpoint sandbox. [Compatibility and evidence](R2A_EVALUATION_INTEGRITY.md).

## R1a — Bound optional replay failure separately from required persistence

Keep existing complete-episode validation, immutable records and independent
Latest/Best heads. Verify exact bytes before adopting an existing immutable
name. Retry only identified transient Windows errors, at most three attempts;
exhaustion disables optional training recordings for the run with a durable
diagnostic. This preserves sequential-feed integrity without an unbounded
backlog. Required journals, state and checkpoints remain fail-visible.

Use ReplaceFileW with a unique backup for live heads to preserve shared-reader
semantics and recover the documented 1177 partial state. Do not blindly retry
1176/1177 or treat all I/O failures as transient. A background writer and
retention are separate work. See [R1a evidence and limitations](R1A_REPLAY_RECOVERY.md).
