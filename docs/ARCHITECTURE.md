# Architecture

**Existing reference.** Horizon's `MotionWorld::controlled_simulation_tick` combines player input, movement and collision with other systems. The separate baseline invokes it directly using a mutable scene and prepared 26.3 resources.

**Implemented in M1**. The Rust `course` module describes static geometry independently of rendering and simulation and provides validated JSON I/O. See the [course format](COURSE_FORMAT.md).

**Implemented in M2a.** The feature-gated movement test links pinned Horizon crates and uses the same public tick and resource loaders as the baseline. It steps one player on an in-memory stone platform and inspects player state after each tick. See the [integration guide](HORIZON_INTEGRATION.md).

**Implemented in M2b.** The feature-gated environment builds a static Horizon world from an M1 course, borrows prepared resource tables, and owns the player and world RNG state used by the controlled tick. Reset restores the player and RNG snapshots and clears the episode state. Step applies keyboard input and optional yaw, advances one controlled tick, and reports the observation, status and reward. See the [environment API](ENVIRONMENT.md).

**Implemented in M4a.** `ParkourEnvironmentSet` builds a separate world and player for each slot using one prepared resource bundle. It steps or resets the selected slot synchronously. The original single-environment constructor still uses world seed 42. See the [ownership audit and scaling measurements](INDEPENDENT_ENVIRONMENTS.md).

**Implemented in M4b.** The set also accepts one action per slot and returns one result per slot in construction order. It preflights the entire batch, then invokes the same controlled tick path as individual stepping. Episode resets remain explicit. See the [batch contract](ENVIRONMENT.md#synchronous-batch-stepping).

**Implemented in M5a.** The Rust `generator` module builds bounded, seeded platform layouts directly as v1 courses. The CLI saves the complete course through the existing writer, and the environment loads generated and authored courses through the same adapter. [Generation and validation](GENERATION.md).

**Implemented in M5b1.** The feature-gated reachability harness enumerates scripted controls, runs each attempt through the existing environment, and records successful landings as self-contained JSON witnesses. Replay rebuilds the course and compares every controlled tick. A future Horizon visualization will reconstruct courses and trajectories. [Reachability harness](REACHABILITY.md).

**Implemented in M5b2.** The feature-gated benchmark uses the existing generator and reachability controller to sweep single-jump geometry and replay successful actions from perturbed spawns. Its versioned archive separates the course manifest, replay inputs and measurements. Course export produces v1 definitions for the existing environment. [Calibration and benchmark](CALIBRATION.md).

**Implemented in M6a1.** An optional PyO3 extension wraps the synchronous native set. Python exposes Gymnasium single episodes and masked batches, with fixed policy observations, keyboard actions and explicit resets. [Python interface](PYTHON_RL.md).

**Implemented in M7a.** The opt-in offline viewer builds the M1 course with the shared Horizon world adapter. It feeds static chunks and a recorded player pose to Horizon's native mesher, player model and renderer through a separate window entry point. Its playback cursor only reads the archived samples. [Integration decision and launch instructions](M7A_REPLAY.md).

**Implemented in M7b.** The viewer derives its path, launch markers and terminal marker from immutable replay samples. The current sample drives the model and diagnostic HUD. Camera mode, orbit, zoom and overlay visibility are presentation state. Horizon's gizmo passes and shared HUD atlas draw the guides and readout. [Replay diagnostics and verification](M7B_REPLAY_DEBUGGING.md).

Horizon currently binds the tick to a concrete mutable world and resource tables. Its client library brings rendering and network dependencies at build time even when no renderer or server runs. No standalone physics crate is currently assumed. See [decisions](DECISIONS.md) for acquisition and pinning.

**Implemented in M8a0.** The full Horizon graphical client can start
with the Parkour AI native trait mod registered in its process-wide
hook list. Its HUD reads the window's local player from the typed host.
This client and the existing headless and replay programs build
independently. [Native mod assessment and verification](M8A0_NATIVE_MOD.md).

**Implemented in M8a.** Integrated-server Creative commands mark an
inclusive cuboid, a spawn pose and a one-block goal. A bounded read of
resident authoritative chunks produces an owned snapshot for a
course-only process. The process uses the existing M1 writer, and
the resulting JSON is the input to the existing simulator and viewer.
[Course authoring workflow](M8A_COURSE_AUTHORING.md).

**Implemented in M8b.** The native client reuses M1 and M7 parsing to
load an archived attempt. The integrated server verifies its bounded
world volume, and the window's client ticks advance a cursor over the
stored frames. A render hook submits the tinted native player model at
the selected pose. [Ghost workflow and API](M8B_NATIVE_REPLAY.md).

**Implemented in M8c1.** A read-only Python indexer joins the overnight
heartbeat, checkpoint and evaluation records into a compact v1 catalog.
The native mod refreshes the catalog and reads selected traces on a
worker. The integrated server validates live geometry and passes the
recording to the existing ghost session. Training statistics stay in
chat and the selected attempt and playback cursor appear in the HUD.
[Browser workflow and archive formats](M8C1_TRAINING_HISTORY.md).
## Native Windows implementation (M9w)

The same controlled-tick Rust environment, Python PPO implementation, native mod,
and immutable replay protocol run on Windows. PowerShell scripts provision the
native toolchain, stage the pinned client, launch its existing executable, and
verify the system. The process manager uses Windows-owned lifetime locks with
an acknowledged detached-child handoff. A Windows archive reader rejects
reparse points and hard links while allowing atomic manifest replacement.
Historical path adaptation is read-only. See [Windows use](WINDOWS.md) and the
[migration report](WINDOWS_MIGRATION_REPORT.md).

## M9a custom-course training

The Rust environment keeps requested keys per slot for action v5 and applies
them through the pinned Horizon tick. The Python custom-course batch scores
requested transitions and records actual native jump and sprint observations.
The detached worker records the action, observation and reward versions with
checkpoints and sends complete versioned traces through the existing publisher.
[Control contract, compatibility and comparison](M9A_CONTROLS_REWARDS.md).

## Versioned RL environment Milestone 2

The opt-in Guided and Autonomous tasks share a dictionary observation
with native control state, local block occupancy, finish geometry and a
canonical padded block set. An SB3 PPO extractor combines masked map
attention with player and local geometry features. See
[the schema and worker integration](research/HELD_CONTROLS_FULL_MAP.md).

## Versioned RL experimental rewards

The opt-in G0/G1/G2/A0/A1 declarations reuse the Guided and Autonomous
full-map batch and PPO v2. A pure Python module owns immutable constants,
fixed objective normalizers and per-episode potential/order state. Rust owns
physics, landing eligibility and native outcomes. An independently versioned
scored-deadline setting controls PPO's timeout continuation for the new
rewards. Historical paths retain their contracts.
See [reward contracts and evidence](research/EXPERIMENTAL_REWARDS.md).
