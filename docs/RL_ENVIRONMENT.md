# RL Environment, Rewards & Configuration

## Action Space (Action v7 — Held Controls)

`MultiDiscrete([3, 3, 2, 2, 2, 7])`, applied once per 20 Hz Horizon tick:

| Index | Control | Values |
| --- | --- | --- |
| 0 | Longitudinal | `0` neutral, `1` forward (`W`), `2` backward (`S`) |
| 1 | Lateral | `0` neutral, `1` left (`A`), `2` right (`D`) |
| 2 | Jump | `0` released, `1` held (level-triggered into Horizon) |
| 3 | Sprint | `0` off (forces sprint off), `1` held (no double-tap W) |
| 4 | Crouch | `0` standing, `1` sneak held |
| 5 | Relative yaw | `[-15°, -6°, -2°, 0°, +2°, +6°, +15°]` (neutral = `3`) |

At reset, all held controls start released (`sprint=False`, `crouch=False`, `jump=False`).

## Observation Space (Observation v6 — Full Map)

`Dict` observation returned by `FullMapBatch`:

- `player` (`float32[18]`): ego-frame velocity `(vx, vy, vz)`, `grounded`, `sprinting`, `sin(yaw)`, `cos(yaw)`, `crouching`, `jump_ready`, `supported`, `no_jump_delay / 10`, requested `(jump, sprint, crouch)`, remaining episode time fraction, and fractional feet position `(x - floor(x), y - floor(y), z - floor(z))`.
- `player_cell` (`int32[3]`): `floor(feet)` integer world block coordinates.
- `local` (`uint8[7, 9, 9]`): binary block occupancy centered on `player_cell` covering `dy ∈ [-3, +3]` and `dx, dz ∈ [-4, +4]`.
- `finish` (`float64[11]`): near center vector (`clip(offset / 16)`), wide log center vector, and exact relative top-face rectangle bounds `(x_min, x_max, y, z_min, z_max)`.
- `blocks` (`int32[8192, 4]`): sorted course blocks `(x, y, z, material_id)` with `material_id ∈ {1: stone, 2: cobblestone}`, zero-padded at the tail.
- `valid_blocks` (`uint8[8192]`): binary mask marking real blocks vs. padding.
- `route_hint` (`float64[13]`): `[active, fraction_completed, *target_landing_features]` for Guided tasks; all zeros for Autonomous tasks.

## Experimental Route Policy Layout `clearance_3d`

Use [the research runner](../research/README.md) to run the campaign commands in this section.

`RoutePolicyBatch(layout="clearance_3d")` returns `float32[89]`. Channels 0–43 are the original `clearance` vector. Channels 44–88 are binary course-block overlaps with horizontal footprints sized using Horizon's player width. An overlap requires positive volume, so supporting floor and exact face contact are clear of a probe's interior.

- **Local probes, channels 44–70.** For each vertical band, sample the current feet center, then forward, left, back, and right at 0.45 blocks and again at 0.90 blocks. Directions follow the player's yaw.
- **Target corridor, channels 71–88.** Sample the ray toward the active landing center at one-third and two-thirds of its horizontal length, capped at six blocks before taking those fractions. Interpolate feet height along the ray. At each depth, sample the center and positions 0.65 blocks to the left and right of the ray in each vertical band.
- **Vertical bands.** Each sample covers three adjacent intervals above the sampled feet height, from feet to crouching height, from crouching to standing height, and from standing height to 1.25 blocks above it. The upper interval exposes obstacles near the expected jump arc.

The analysis uses indexed stone and cobblestone placements already present in course JSON. To compare paired environment throughput with `clearance`, set `HORIZON_RESOURCES` and run `.venv\Scripts\python.exe tests/ppo/measure_clearance_3d.py`.

`clearance_3d_route` adds 14 channels to the original 89. Channels 89–100 are the same geometry as the `transition` layout's last 12 channels. They describe the ego-frame departure from the active landing to the following landing, whether a following landing exists, and eight coplanar floor probes at the active landing. Channels 101–102 describe the component of the native supporting block while grounded. The first bit identifies a straight, one-block-wide component at least three blocks long. The second identifies a component with missing cells inside its bounding rectangle. Components join coplanar cells across edges and include cells with two unobstructed blocks above their own top faces.

Compare the route ablation with the 89-channel layout using `tests/ppo/measure_clearance_3d.py --base-layout clearance_3d --compare-layout clearance_3d_route`.

`clearance_3d_runway` appends 94 channels to the 103-channel layout. Probe distances are in blocks. The forward axis points toward the active target, with yaw as a fallback when the horizontal positions coincide.

| Channels | Measurements |
| --- | --- |
| 103–150 | At depths 0, 0.45, 0.90, 1.35, 1.80 and 2.70, sample floor overlap and headroom in the center and ±0.65 lanes, then the left and right standing-body clearance. Headroom is divided by 1.25 and body clearance by 0.95. A value of 1 indicates a clear reach. |
| 151–154 | Continuous floor overlap from the feet along yaw, target bearing, and the target bearing's left and right directions. Distances are divided by 2.70. Sampling brackets the first unsupported position and refines the bracket. |
| 155–184 | At depths 0.45, 0.90, 1.35, 1.80 and 2.70 behind the feet, sample center support and headroom in each lane. Center support distinguishes a narrow beam from a runway that still overlaps the player's footprint on both sides. |
| 185–196 | At forward depths 2.10, 2.90, 3.70 and 4.50, sample each lane for floor at the active target's landing height. |

The runway probes read the same indexed full-block course geometry. They use no template metadata or solver actions. Run `research/run.py audit_runway_observations --manifest <verified-witnesses.jsonl> --out <audit-dir>` to compare quantized terrain signatures at launch, leading approach ticks and opening spawns. The audit also re-encodes the recorded pose after removing an annotated obstacle or widening a bare beam. Equal signatures on the compared poses indicate an alias at the audit's resolution.

`clearance_3d_flanks` adds 72 channels for wider detours around a post or wall. It samples six target-bearing depths from 0 to 3.0 blocks in 0.6-block increments. Each depth reports center support, standing clearance and headroom at +1.2, −1.2, +1.8 and −1.8 blocks across the corridor. The first 197 channels match the runway layout.

### Voxel Route Layout

`RoutePolicyBatch(layout="voxel")` returns 1,513 float32 values. The first 17 contain ego velocity, grounded/sprint/crouch/jump readiness and held-control state, and ego-frame vectors from the feet to the current and following target centers. Target offsets are divided by eight and clipped to the observation bounds. The following vector is zero after the last intermediate landing.

The remaining values form an `[8, 17, 11]` binary occupancy grid in height, depth, lateral order. Samples sit at heights `-2.25..3.0` in 0.75-block steps, depths `-2.5..5.5` in 0.5-block steps, and lateral offsets `-2.5..2.5` in 0.5-block steps from the feet. The grid points toward the current target in the horizontal plane and falls back to player yaw when that bearing vanishes. An exact horizontal cell face queries both neighbors. This preserves the convention under mirror reflection and keeps points between blocks from picking a preferred side. The grid reads full-block occupancy from the course geometry. Native collision and ordered landing logic remain in Horizon.

`research/run.py campaign_training clone --layout voxel --voxel-encoder {compact,deep}` uses height as input channels to a depth/lateral CNN. Both encoders use a stride-two spatial layer followed by learned fusion with a proprioception MLP. The deep variant adds a second convolution. Voxel actors use the existing packet vocabulary, reflection loss, weighted logit folding and native PPO. Folded convolution kernels and the spatial projection reverse the lateral axis. Both CNN arms can train from the same `research/run.py reencode_voxel_archive` output. The re-encoding verifies the original and retained mirrored packet labels on the pinned physics and stores occupancy as bytes until minibatch assembly.

### Reflected Route Actor

The clearance and voxel layouts support `research/run.py reflect_joint_policy`, which exports a separate joint-action checkpoint that averages original and geometrically reflected logits before sampling. The action list must include the mirrored strafing and yaw packet for every entry. The export doubles the actor's hidden width and preserves packet order, observation width, and sampling temperature. It loads through the ordinary `JointPolicy` interface and requires a separate development evaluation.

`calibrate_campaign.py --reflect --mirror-weight` can adjust the reflected share on development when equal weighting improves sampled play at the expense of greedy finishes.

```powershell
.\.venv\Scripts\python.exe research/run.py reflect_joint_policy trained.pt reflected.pt
```

`research/run.py campaign_training clone` accepts `--hidden-width` and `--residual-blocks` to expand an inherited actor. New blocks start as the identity and the expanded network preserves inherited packet logits before optimization. Both native PPO and folded reflection support the resulting checkpoint.

`--obstacle-encoder` adds a shared 16-value embedding at each of the six forward profile depths. The actor keeps the original linear input and adds a learned projection of the ordered depth embeddings. The new projection starts at zero so the actor begins with its inherited decisions. This option supports the 197- and 269-channel layouts.

For an optional PPO reward ablation, `research/run.py campaign_ppo --flank-weight` measures progress toward the verified witness crossing beside an annotated wall or Neo post. The reward pays only when the actor improves its closest horizontal distance within the current stage. It starts from the actual reset pose, including restored practice prefixes, and starts a fresh measurement after each ordered landing. Evaluation and policy observations use no witness crossing points.

`research/run.py merge_campaign_data --input <base> --input <recovery> --out <merged>` combines prepared archives with identical observation, development, and physics contracts. Use `--last-archive-share` during cloning or PPO rehearsal to set the recovery share within each family represented in both archives. Families exclusive to one archive keep their existing sampling weights.

`--reflection-weight` adds a Jensen–Shannon penalty to disagreement between the original and mirrored action distributions during cloning or PPO rehearsal. It uses the same observation and action transforms as folded reflection. The actor still runs a single forward pass at inference unless exported as a reflection fold.

`--arrival-disturbance` optionally replaces one yaw or sprint control for two native ticks shortly after a seeded, nonterminal ordered landing in PPO. The physics receives the changed packet and the policy continues from the resulting pose. Practice resets select landings beyond the restored prefix. Evaluation stays on its independent, declared control and perturbation protocol.

`--contact-penalty` charges the first native horizontal movement clip at an annotated wall or Neo stage, excluding the tick of a successful ordered landing. Horizon supplies the horizontal flag independently from ground and ceiling contacts. The flag identifies movement clipping and omits the block identity. `--track-contacts` counts contacts and stage visits with zero penalty for matched controls. Use `--contact-scope wall` to leave Neo approach contacts unpenalized. No contact reward applies during restored teacher prefixes or normal evaluation.

`--rollout-steps` sets the number of native policy steps per PPO slot and window. `--gae-lambda` controls how quickly native-tick advantages decay. When comparing rollout lengths, scale the window, rotation, evaluation, and rehearsal schedules so each arm receives the same live ticks and rehearsal samples.

`--priority-manifest` and `--priority-fraction` reserve a share of group rotations within each eligible family for a training-only worklist. The worklist refers to canonical geometries already present in the prepared training deck. The configured family mix and separate two- and three-jump drill schedule are preserved.

## Experiment Profiles (`configs/`)

Full-map profiles share Action v7, Observation v6, `sb3_ppo_full_map_v2`, `scored_deadline_v1`, and `gamma = 0.995`. Sparse and potential-based profiles default to `+10.0` at the finish and `-0.2` on a fall or deadline.

| Profile | Task | Reward | Needs `course.route`? | Shaping |
| --- | --- | --- | --- | --- |
| `A0` | `autonomous_parkour_v1` | `experimental_sparse_v1` | No | None (sparse terminal only) |
| `A1` | `autonomous_parkour_v1` | `goal_potential_v1` | No | Discounted potential (`scale = 0.5`) toward finish |
| `A1Forward` | `autonomous_parkour_v1` | `goal_potential_v1` | No | Same as A1 with forward held |
| `G0` | `guided_parkour_v1` | `experimental_sparse_v1` | Yes | None (route hint in observation only) |
| `G1` | `guided_parkour_v1` | `guided_potential_v1` | Yes | Discounted potential (`scale = 0.5`) across ordered route objectives |
| `G2` | `guided_parkour_v1` | `ordered_landing_v2` | Yes | `+1` per ordered landing or finish, `+0.15` per block of new closest approach, `-0.02` per crouched tick, and zero fall and deadline penalties |
| `S1` | `staged_parkour_v1` | `staged_v1` | Yes | Staged ordered landings (`+1` per landing, `+0.15/m` closest-approach shaping, `-0.02/tick` crouch penalty, `Observation v7`, `sb3_ppo_staged_v1`, `80` ticks/hop) |

Existing commands can still use `A1Z` as an alias for `A1Forward`.

Open **Train AI → Reward settings** to edit the coefficients for the selected mode before starting a run. Enter penalties as positive magnitudes. Zero disables the corresponding term. **Reset defaults** restores that mode's starting values. The launch confirmation shows the overrides and **Effective config** shows the values used by the run.

## Resolving and Running Configs

Compose a canonical SHA-256-bound config:

```powershell
.\.venv\Scripts\python.exe scripts/resolve-config.py A1 --output resolved.json task.fall_below_y=59 training.seconds=120
```

Or launch directly via the CLI controller:

```powershell
.\scripts\training-windows.ps1 start --profile A1 --course-file fixtures/courses/diagonal-jump.json --seconds 60 --steps 16384 --root artifacts/cli-smoke
```
