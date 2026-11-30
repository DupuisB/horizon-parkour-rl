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

## Experiment Profiles (`configs/`)

Full-map profiles share Action v7, Observation v6, `sb3_ppo_full_map_v2`, `scored_deadline_v1`, and `gamma = 0.995`. Sparse and potential-based profiles default to `+10.0` at the finish and `-0.2` on a fall or deadline.

| Profile | Task | Reward | Needs `course.route`? | Shaping |
| --- | --- | --- | --- | --- |
| `A0` | `autonomous_parkour_v1` | `experimental_sparse_v1` | No | None (sparse terminal only) |
| `A1` | `autonomous_parkour_v1` | `goal_potential_v1` | No | Discounted potential (`scale = 0.5`) toward finish |
| `G0` | `guided_parkour_v1` | `experimental_sparse_v1` | Yes | None (route hint in observation only) |
| `G1` | `guided_parkour_v1` | `guided_potential_v1` | Yes | Discounted potential (`scale = 0.5`) across ordered route objectives |
| `G2` | `guided_parkour_v1` | `ordered_landing_v2` | Yes | `+1` per ordered landing or finish, `+0.15` per block of new closest approach, `-0.02` per crouched tick, and zero fall and deadline penalties |
| `S1` | `staged_parkour_v1` | `staged_v1` | Yes | Staged ordered landings (`+1` per landing, `+0.15/m` closest-approach shaping, `-0.02/tick` crouch penalty, `Observation v7`, `sb3_ppo_staged_v1`, `80` ticks/hop) |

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
