# Architecture Decisions & Reasoning

This document records the core technical and scientific decisions behind Horizon Parkour RL and why each tradeoff was chosen.

## 1. Physics & Simulation

### Reuse Horizon's controlled tick instead of reimplementing physics
- **Decision:** Link `horizon-client-lib`, `horizon-core`, and `horizon-world` at pinned commit `41f822b659789780f58d32c63ddfb6887ea1b8bf` and step episodes directly via `MotionWorld::controlled_simulation_tick_with_sprint_window`.
- **Reasoning:** Reimplementing Minecraft movement, slip, collision shapes, jump delay, sprint, and crouch physics introduces subtle parity bugs that invalidate trained policies when played back in the real game. Reusing Horizon's native tick gives real Minecraft 26.3 movement at hundreds of thousands of ticks/s on a single CPU core.
- **Tradeoff:** Cold builds compile Horizon's client library dependencies even for headless targets. We accept this build cost for exact physics fidelity and zero duplicate physics maintenance.

### Static world retention with player & RNG snapshots on reset
- **Decision:** Keep course chunks resident across resets and snapshot only `PlayerMotion` and `world.random` (`LegacyRandom`).
- **Reasoning:** Static stone and cobblestone courses do not mutate world blocks during ticks. Cloning the player and RNG captures movement attributes and private tick state cleanly while keeping resets near-instant and deterministic.

### Independent worlds per batch slot sharing one resource bundle
- **Decision:** `ParkourEnvironmentSet` allocates one `World` and `PlayerMotion` per slot while borrowing one loaded `HorizonResources` bundle.
- **Reasoning:** Horizon's controlled tick mutates the scene's RNG and reads collision tables. Giving each slot its own world guarantees strict isolation across interleaved resets and masked steps, while Horizon's uniform section interning keeps per-slot memory small (~18 KiB/slot on small courses).

### Atomic batch preflight without rollback cloning
- **Decision:** Validate every active slot's action and running status before advancing any slot; on a native physics error, return the completed prefix and require reset on the failed slot.
- **Reasoning:** Rejects bad inputs atomically without paying the memory cost of snapshotting every world before each step.

## 2. Course Representation & Generation

### Strict, self-contained v1 JSON courses
- **Decision:** Store explicit sorted block placements (`minecraft:stone`, `minecraft:cobblestone`), exact spawn pose, half-open landing goal bounds, and optional ordered intermediate `route.targets` in canonical v1 JSON.
- **Reasoning:** Explicit geometry lets simulation, training, and in-game ghost playback reconstruct any authored or generated course identically without depending on generator code or live world chunks.

### Bounded procedural generation
- **Decision:** Generate single-layer rectangular platforms separated by gaps from explicit seeds, checking block budgets against worst-case dimensions before sampling.
- **Reasoning:** Guarantees non-overlapping geometry and unobstructed spawns structurally, and exports directly through the same v1 validator as Creative-authored courses.

## 3. RL Interface, Controls, Observations & Policy

### In-process PyO3 bindings over synchronous masked batches
- **Decision:** Wrap `ParkourEnvironmentSet` directly in a PyO3 native module (`horizon_parkour._native`) that packs observations into contiguous little-endian float32 buffers for NumPy.
- **Reasoning:** Avoids IPC/serialization overhead on every 20 Hz decision while keeping world ownership and validation in Rust.

### Held controls (Action v7) with relative yaw turns
- **Decision:** Expose 6 discrete controls: longitudinal (`none/W/S`), lateral (`none/A/D`), jump (`0/1`), sprint (`0/1`), crouch (`0/1`), and relative yaw (`[-15°, -6°, -2°, 0°, +2°, +6°, +15°]`). Start each episode with sprint off, force sprint off immediately when sprint=0, disable double-tap W sprint, and pass level-triggered jump directly to Horizon.
- **Reasoning:** Earlier fixed-heading and toggle/edge-gated control schemes hid native jump cooldowns, created spurious control-transition artifacts, and couldn't steer cleanly around corners. Direct held-key semantics match what a real player does each tick while removing hidden state traps (like Minecraft's sticky sprint-on-release and W double-tap).

### Full-map dict observation (Observation v6) with integer-relative coordinates
- **Decision:** Combine 18 ego-frame player/control scalars, a `7×9×9` local occupancy grid, near+wide+exact-bounds finish and route-hint vectors, and a canonical sorted padded list of up to 8,192 course blocks (`int32`). Subtract `player_cell` in integer space inside `FullMapExtractorV2` before casting to float32.
- **Reasoning:** Local grids alone blind the agent to distant jumps and multi-platform layouts. Subtracting integer coordinates before float32 conversion preserves exact sub-block precision even near Minecraft's ±30,000,000 world border. Trailing canonical padding allows trimming to the batch's max valid block count so small courses stay fast.

### Masked multi-head attention policy (`FullMapPolicyV2`)
- **Decision:** Pool variable-length valid map blocks with 8 learned query tokens conditioned on player+finish context via `nn.MultiheadAttention`, concatenated with local occupancy and state MLPs, feeding SB3's shared actor/critic `[128, 128]` MLP.
- **Reasoning:** Permutation-invariant over arbitrary course layouts up to 8,192 blocks while keeping masked padding tokens strictly zero-influence in softmax.

## 4. Rewards, Termination & Reproducibility

### Baseline experiment profiles (`A0`, `A1`, `G0`, `G1`, `G2`)
- The baseline profiles defined these shared reward defaults.
  - Finish `+10.0`, fall `-0.2`, deadline `-0.2`, discount `gamma = 0.995`.
  - **Autonomous (`A0` sparse, `A1` goal potential):** Never reads `course.route`, even if present.
  - **Guided (`G0` sparse, `G1` guided potential, `G2` ordered landings):** Reads authored intermediate `course.route.targets` and advances strictly on native airborne landing contacts.
  - Potentials normalize each stage by the fixed distance from its authored anchor to its target top rectangle, scaled by `0.5`, and drop to `0.0` on terminal ticks so shaping telescopes cleanly without reward hacking.
- **Reasoning:** Separates scientific questions (autonomous vs. guided; sparse vs. potential vs. ordered-landing) under identical physics, controls, observations, and PPO architecture, preventing accidental drift across runs.

### Scored deadlines (`scored_deadline_v1`)
- **Decision:** Preserve native truncation and `terminal_observation`, but set `TimeLimit.truncated = False` for SB3 so PPO does **not** bootstrap future value past an episode deadline.
- **Reasoning:** When an episode timeout carries a real `-0.2` deadline penalty, bootstrapping value past the deadline contradicts the scored objective and lets policies stall safely instead of attempting risky jumps. External training wall-time/step stops remain non-terminal segment boundaries.

### Canonical SHA-256-bound configurations (`rl-config`)
- **Decision:** Compose YAML profiles with Hydra into canonical JSON validated by a standalone Rust binary (`parkour-config`) and bind every run, provenance record, and SB3 checkpoint to the SHA-256 digest.
- **Reasoning:** Both the Python worker and the Rust Parkour Studio mod validate the exact same schema and reject silent tampering, drift, or cross-task checkpoint resumes before loading weights.

Studio allows per-run reward overrides in the canonical `reward.coefficients` map. The validator and reward engine share the default values and coefficient names from `reward_parameters.json`. Training and evaluation use the same parameters for the entire run.

## 5. Parkour Studio Native Mod & Detached Windows Worker

### Stage pinned Horizon with the native mod; keep training in a separate process
- **Decision:** Archive pinned Horizon into `.local/windows/`, apply the local-owner/studio patches, embed the Parkour AI mod into `horizon-client`, and run PPO in a completely separate detached Python worker process.
- **Reasoning:** Never blocks rendering or server ticks, survives closing/reopening Minecraft, and keeps the reference Horizon checkout completely untouched.

### Windows-owned lifetime locks and atomic immutable replays
- **Decision:** Hand off worker/controller locks via an acknowledged startup handshake (`worker.ready`), use cooperative `stop.requested` files instead of PIDs, write immutable episode traces once with SHA-256 digests, and swap `latest-best.json`/`latest-attempt.json` heads via `ReplaceFileW` with bounded retry/degradation for optional live replays.
- **Reasoning:** Windows locks cannot be inherited across detached processes and NTFS fails plain renames while a reader holds a file open. `ReplaceFileW` lets the live 20 Hz ghost reader finish reading the prior manifest cleanly, while bounding optional replay I/O failures ensures a transient sharing error never aborts PPO training or checkpointing.

### Warm stdio Python evaluation worker for Studio `/parkour eval`
- **Decision:** Serve interactive `/parkour eval` requests through a lazily spawned, persistent `horizon_training.py eval-server` child process communicating over JSON-lines on piped `stdin`/`stdout` (with protocol `stdout` fd isolated from diagnostics), caching `Resources` and `JointPolicy` checkpoints (keyed by `(mtime_ns, size)`) and publishing only the single selected ghost (`first-finish` or `best`).
- **Reasoning:** Spawning a fresh Python process per evaluation paid ~9s of cold-start overhead (`torch`, `multicourse_policy`, and Minecraft 26.3 `Resources`) even when a greedy rollout took ~0.3–0.6s. A direct piped child avoids both duplicating Python observation pipelines in Rust/ONNX and Windows detached-process lock management, exits automatically on `stdin` EOF when the client closes, and transparently respawns once on unexpected disconnect.

## 6. Fixed-course landing curriculum

- Train a compact goal-conditioned PPO policy (`[128, 128]` MLP, `n_steps=64`,
  `batch_size=256`) on ordered native contacts with ego-frame target features
  (`ego_left`, `dy`, `ego_forward` vectors and rotated top-face bounds). Each new
  landing pays one point, bounded monotonic closest-approach shaping (`0.15` per
  meter by default) bridges multi-block gaps, and crouching incurs a small
  per-tick penalty (`0.02` by default) to prevent crouch-walking collapse while
  preserving ceiling crouches. A fall or scored deadline pays zero, and each
  landing refreshes the hop deadline subject to the native course limit.
- Adapt PPO entropy across discovery and sharpening (`0.015` before a stage's
  first landing or below `15%` rollout success, `0.006` in `[15%, 50%)`, and
  `0.002` at `>= 50%`) so policies explore turns on new stages without sacrificing
  multi-jump precision.
- Compare one-tick decisions with learned holds of one, four, or eight ticks.
  Sample the duration as part of the PPO action. Apply yaw once, stop at
  landings or terminal events, discount reward and value by elapsed physics
  ticks, and use per-tick GAE decay. The two arms share the same physics and
  episode rules.
- Save up to 16 distinct native arrivals per stage, grouped by feet position,
  velocity, and heading. Replay the actual native inputs and seed to restore an
  arrival. Charge those ticks to the budget and exclude them from PPO samples.
  Mix prefix practice with ordinary starts. Evaluation and in-game ghosts always
  come from continuous policy attempts from the original spawn.
- Keep the standalone pilot/course runner (`research/run.py staged_training`)
  available for paired hold-vs-tick comparisons, and also expose the Phase 1
  one-tick curriculum (`variable_holds=False`, `fixed_opening_yaw=False`,
  `progress_weight=0.15`, `crouch_penalty=0.02`, `hop_ticks=80`) as the
  SHA-256-bound Studio profile `S1` (`observation v7`, `staged_v1`,
  `staged_parkour_v1`, `sb3_ppo_staged_v1`). The Studio worker gates `S1` on
  authored `course.route.targets`, runs `StagedBatch` + `TimedPPO` +
  `NativeTickBuffer` + `RecordDurations(adaptive_entropy=True)`, advances
  `depth` on evaluation boundaries (`greedy == 1.0` and `sampled >= 0.8`), and
  publishes only continuous from-spawn attempts to `latest-best.json` and
  `latest-attempt.json`.
- Allow unlimited Studio training runs (`DURATIONS` option `0` / chat `unlimited`,
  resolved as `training.seconds = null` and `training.steps = null`) that run
  until cooperative `/parkour train stop`, and update Guided `G2` to
  `ordered_landing_v2` (retaining `ordered_landing_v1` in `experimental_rewards.py`
  and `rl-config` for archived runs) so non-staged `FullMapBatch` /
  `sb3_ppo_full_map_v2` can use staged-like rewards (`+1.0` per ordered landing
  and finish, `0.0` fall/deadline, `0.15` monotonic closest-approach shaping,
  `-0.02` crouch penalty per tick).

## Managed training and research tools

Managed CLI training and Studio read their evaluation defaults from the same YAML profiles. Studio keeps its own launch duration choices and a tick limit for bounded runs. Research commands run through `research/run.py`. Their existing fixture paths and evidence remain valid.

Resume binds the managed Python source files, reward parameter definitions and native config validator sources to the recorded run. Discovering those files by directory keeps file renames from leaving a broken path list. Resume across source changes requires the checkout recorded by the original run. Archive viewing uses the stored canonical configuration.

## Matched shared-policy campaign

- Preserve the original 44 clearance features and append 45 native full-block
  probes for the body, standing head, jump headroom, and target corridor. The
  ordered target, movement, and nearby block geometry are policy inputs.
- Expand both actors from the same overnight weights and Action v7 vocabulary.
  Reproduce mirrored witness actions through Horizon to collect mirrored
  labels. Use one tensor archive for both arms and give each unusual family
  explicit sampling mass. Challenge timing can weight imitation examples.
- Train with fixed-tick native PPO, continuous original-spawn episodes,
  perturbed-spawn episodes, and replayed native arrivals. Rehearse the same
  verified data throughout PPO. Track applied PPO controls separately from
  restoration ticks and report full-course successes separately from practice.
- Compare an optional reflection-averaged actor on the development suite.
  Folding a reflection into a checkpoint preserves the original observation
  contract and uses the same learned weights for both views.
- Freeze the selected development-audited candidate and matched actors before
  generating reserved final layouts. Bind each sealed suite and each replay
  audit to the exact freeze bytes and checkpoint digests.

## Diverse splits and prioritized level replay

- Freeze native Course v1 definitions, Action v7 witnesses and certification
  metadata from complete V1 and V2 batches. Give each split its own generator
  seed and resolve any Course v1 fingerprint collision with the next certified
  attempt for the same seed and quota slot. Replay every exported witness and
  commit the freeze receipt with hashes for all three manifests. The existing
  Course v1 fingerprint includes the palette, so also audit canonical block
  occupancy and report evaluation results on the subset with unseen occupancy.
- Draw only from the hash-checked training manifest. Hold each draw for one
  complete PPO rollout and restart at the serialized spawn. A group may finish
  several episodes during a rollout. PPO bootstraps its final nonterminal
  transition before the next window gets a fresh batch. Each draw consumes the
  same number of native ticks, so the draw share is also the control budget share.
  The diverse runner opts into goal-only drills as one-stage courses. The
  campaign and Studio retain their authored-route requirement.
- Rank levels by their smoothed mean absolute GAE, multiplied by
  `1 - 0.9 * solve_rate` before smoothing. Give certified frontier levels a
  fixed prior multiplier in the score distribution. Mix the normalized score
  distribution with age-weighted rehearsal over the entire training pool.
  Save sampler state beside the PPO weights and optimizer and log every draw and
  its rollout feedback. The matched uniform arm uses the same budget, seed,
  observations, Action v7 vocabulary and initialization. See
  [diverse PLR results](DIVERSE_PLR_RESULTS.md) for the comparison.

### Scaled diverse PLR

- Keep live-observation KL at zero in the scaled recipe. Rehearse the warm-start
  actor on the certified archived V3 train states and imitate certified diverse
  train witnesses. Preserve the older recipe flags for replaying prior runs.
- Mix from-spawn resets with pre-takeoff and intermediate states replayed from
  immutable train witnesses. Restore the exact native action prefix, including
  player and world state. Count restoration separately from the PPO policy tick
  budget. Evaluation always starts at the serialized spawn.
- For scaling, filter the original and new generator candidates against all
  evaluation fingerprints and palette-independent occupancies, then replay
  every accepted witness. Add independently certified wider approaches where
  the occupancy filter removes every standard template for a mechanic. Keep
  the historical unseen-occupancy evaluation subset fixed to the original
  train manifest so the actor comparisons use the same cases.
- Checkpoint at PPO window boundaries. Bind the policy, optimizers, sampler,
  random-number generator states and rollout log prefix to that boundary. A
  continuation writes to a new run directory and retains the previous run's
  receipts. Compare trajectory sources with the recorded training commit
  before resuming. Use a separate seeded, from-spawn dev log for learning curves.
