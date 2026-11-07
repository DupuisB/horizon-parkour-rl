# Python reinforcement learning interface

M6a1 exposes v1 courses through `horizon_parkour.ParkourEnv`, a Gymnasium environment, and `ParkourBatch`, a synchronous batch with explicit slot masks. Both use the same pinned Horizon controlled tick, episode outcomes and native reward rules. [Rust environment contract](ENVIRONMENT.md).

## Setup and checks

Use the pinned Rust toolchain and a working C compiler from the [repository setup](../README.md). Prepare the Minecraft Java 26.3 bundle as described in the [Horizon integration guide](HORIZON_INTEGRATION.md). From the repository root, use uv (verified with 0.12.11) and the pinned CPython 3.12.14 in `.python-version`.

```sh
./scripts/setup.sh
uv python install 3.12.14
uv sync --locked --no-install-project
. .venv/bin/activate
maturin develop --release --locked
export HORIZON_RESOURCES=/absolute/path/to/prepared/26.3
./scripts/verify.sh
./scripts/verify.sh --horizon
./scripts/verify-python.sh
```

`uv.lock` pins all Python dependencies, including Gymnasium 1.2.3, NumPy 2.4.2 and maturin 1.12.6. `Cargo.lock` pins PyO3 0.28.2, self_cell 1.3.0 and Horizon. Rebuild the editable extension after Rust changes. The Python verification script checks the Python Cargo feature, induces a native tick error in a Rust test and runs Python tests against a separate Rust trace executable. The frozen-benchmark baseline evaluation is opt-in. [Evaluation commands and results](M6A1_BASELINES.md).

## Construction and stepping

```python
import os
from pathlib import Path

from horizon_parkour import ParkourBatch, ParkourEnv, Resources

gap = Path("fixtures/courses/two-platform-gap.json").read_text()
diagonal = Path("fixtures/courses/diagonal-jump.json").read_text()
resources = Resources(os.environ["HORIZON_RESOURCES"])

with ParkourEnv(gap, resources=resources, max_ticks=40, fall_below_y=60) as env:
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step([1, 0, 0, 1])

batch = ParkourBatch([gap, diagonal], resources=resources, max_ticks=40, fall_below_y=60)
try:
    obs, info = batch.reset(seed=42)
    obs, rewards, terminated, truncated, info = batch.step([[1, 0, 0, 1], [1, 1, 0, 1]])
    done = terminated | truncated
    obs, info = batch.reset(mask=done)
finally:
    batch.close()
```

Pass v1 course JSON text. Construction validates the course and spawn through Rust. If `resources` is omitted, the constructor loads a bundle from `HORIZON_RESOURCES`. Share one `Resources` instance across environments to reuse the prepared tables. The extension uses one calling thread. The episode defaults are 200 ticks and fall threshold Y = −64. Limits are shared across the slots in a batch.

`ParkourBatch(..., track_position=True)` includes a float64 `position` array
of feet coordinates in reset and step info. Rows follow slot order and
retain the last coordinates of inactive slots. Before reset they contain
NaN. The policy observation and the default info contract are unchanged.

Reset is required before the first step and after every terminal or truncated episode. An explicit nonnegative integer seed initializes Gymnasium's RNG in the single environment and initializes the native world RNG with that seed's low 64 bits interpreted as a signed integer. A batch seeds slot `i` from `seed + i`, including in a partial reset. `seed=None` replays the current world seed, initially 42 in each slot. Course spawn is fixed. The policy and action-space RNGs are independently seeded by their callers.

Batch outputs always have one row per slot in construction order. Use a boolean `mask` of length `num_envs` to reset selected slots and an `active` mask of the same shape to step selected slots. Omitting either mask selects every slot. Supply a full `(num_envs, action_width)` action array even with a mask. Skipped rows retain their last observation and outcome flags and return zero reward. An unreset row has a zero observation and `needs_reset` status. Batch info includes arrays of completed `tick` counts, `status` and, on step, a `stepped` mask. Single info contains scalar `tick` and `status`. Returned arrays are independent snapshots.

The batch validates input before advancing any slot. A malformed action or mask raises an input error, and selecting a finished or unreset slot raises Gymnasium's `ResetNeeded`. If Horizon fails during a tick, Python raises `PhysicsError` with the failed `slot` and a `completed` batch result. Its `info["stepped"]` marks the active prefix that actually advanced. The failed slot retains its last confirmed observation and tick, reports `physics_error` and requires reset. Slots later in the batch stay unchanged. The caller decides how to handle the applied prefix.

## Policy observation v1

The observation is a flat `float32` vector of length 421 in a Gymnasium `Box(-1, 1)`. World-aligned axes are +X east, +Y up and +Z south. Spatial features are relative to the player feet or the voxel containing them. Finite continuous features are clipped to the declared bounds. Nonfinite scalar inputs map to zero and a nonfinite feet position clears the fractions and occupancy.

| Indices | Feature | Units and normalization |
| --- | --- | --- |
| 0–2 | Native post-tick velocity X, Y, Z | Blocks per tick divided by 1 |
| 3 | Grounded | Native boolean as 0 or 1 |
| 4 | Sprinting | Native boolean as 0 or 1 |
| 5–6 | Sine and cosine of native yaw | Angle converted from degrees to radians before trig. Zero faces +Z, +90° faces −X |
| 7–9 | Goal top-face center minus feet X, Y, Z | Blocks divided by 16 |
| 10–11 | Goal width X and depth Z | Inclusive block extents divided by 8 |
| 12–14 | Feet fraction X, Y, Z within the containing voxel | Feet coordinate minus its floor, in blocks divided by 1 |
| 15 | Time remaining | `1 - completed_ticks / max_ticks`, using float32 arithmetic |
| 16–420 | Local solid occupancy | 0 for air, 1 for a v1 course block. Cell origin is `floor(feet)`. Offsets span Y = −3…+1 and Z, X = −4…+4. Flatten in ascending Y, then Z, then X, with X varying fastest |

The grid captures runway edges, side offsets, holes and nearby obstacles with sub-block position from the fractional channels. Goal extent and offset distinguish the landing rectangles even when the target is beyond the grid. Occupancy merges stone and cobblestone, which are both full solid v1 blocks. The representation is a local view. Geometry outside the window and native timers and key history beyond these features are outside the policy state.

## Policy action v1

Use four integers in `MultiDiscrete([3, 3, 2, 2])`. All 36 combinations are valid.

| Index | Input | Values |
| --- | --- | --- |
| 0 | Longitudinal | 0 neutral, 1 forward (W), 2 backward (S) |
| 1 | Lateral | 0 neutral, 1 left (A), 2 right (D) |
| 2 | Jump | 0 released, 1 held (Space) |
| 3 | Sprint | 0 released, 1 held (sprint key) |

Controls in the same vector are simultaneous. Horizon handles diagonal keyboard movement, sprint gating and its native forward double-tap window. Releasing the sprint key can leave an active sprint in progress under native rules. The jump input is a held key for that tick. A single press uses 1 for one tick, then 0. Holding it across ticks lets Horizon evaluate jumping each tick, including a subsequent grounded jump after the native cooldown. A jump input received in the air does not force lift. The policy leaves yaw at the course spawn value throughout the episode. Each applied action advances exactly one controlled physics tick. The policy has keyboard controls only.

Native success terminates with +1, ordinary failure terminates with −1, and running and time-limit truncation return 0. Termination takes precedence when an outcome occurs on the limit tick. [Outcome and landing rules](ENVIRONMENT.md#outcome-and-reward).

## Policy action v2

Pass `action_version=2` to either Python environment to use
`MultiDiscrete([3, 3, 2, 2, 7])`. The fifth component selects a heading
before the tick. The first four controls retain their v1 meanings. Batch
action width follows the selected version. The default is v1.

| Heading index | Absolute yaw |
| --- | --- |
| 0 | Hold the current yaw |
| 1 | 0°, facing +Z |
| 2 | Aim from spawn feet to the nearest X in the goal's range of block centers, at the goal's Z center |
| 3 | Heading 2 minus 10° |
| 4 | Heading 2 plus 10° |
| 5 | Aim from spawn feet to the goal's horizontal center |
| 6 | Course spawn yaw |

The setpoints are derived from the course definition at construction and
wrapped to `[-180, 180)` at native precision. Multiple choices can give the
same angle. The selected heading persists until changed or reset. Neither
version exposes sneak or both opposing keys on the same axis. V2 supports the
entire M5b1 search action vocabulary, including distinct approach and takeoff
headings. Arbitrary yaw outside these setpoints remains outside the policy
contract. No actions, outcomes, or timings are read from a witness to construct
the action space.

The Python tests regenerate the M5b1 straight fixture, diagonal fixture and
generated diagonal seed 34 witnesses. They encode the recorded inputs as normal
`ParkourEnv.step` actions and compare all 421 policy features, ticks, rewards,
and outcomes at every step. The straight fixture replays in v1 because its
explicit yaw inputs equal spawn yaw. The diagonal cases change yaw and replay
in v2. The existing native parity test also exercises simultaneous forward or
backward, lateral, sprint and held jump inputs. [M5b1 witness protocol](REACHABILITY.md).

## Policy action v5

Pass `action_version=5` to `ParkourEnv` or `ParkourBatch` for requested
sprint and crouch modes, edge-triggered jump and the seven relative turns.
Use `env.neutral_action` or `batch.neutral_action` for one row with sprint
requested, movement, crouch and jump released, and yaw held. The underlying
native observation adds three control channels, for 424 floats. Reset and step
info expose `sprint_requested`, `crouch_requested` and `jump_held`.
The custom-course scorer adds three relative goal channels and supplies its
own rewards. The generic Python constructors still default to action v1.
[M9a action and reward details](M9A_CONTROLS_REWARDS.md).
