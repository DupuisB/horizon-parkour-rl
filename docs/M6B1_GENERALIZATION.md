# M6b1 parkour policy generalization

Fine-tuning improved landing on the original course and carried over to
some unseen layouts. M6a6 landed **7/20 greedy and 53/160 sampled**
validation episodes, compared with **4/20 and 33/160** for M6a5.
Greedy straight-course landings improved from 1/7 to 4/7. Greedy diagonal
landings stayed at 3/13, with three gains and three regressions on
different layouts. Every validation episode still started with a tick-3
hop, and every second jump occurred at tick 15 when it occurred.
[Archived episode metrics](../experiments/m6b1-evidence/episodes.jsonl),
[full trajectories](../experiments/m6b1-evidence/trajectories.jsonl.gz).

## Protocol

The M6a5 checkpoint at 131,072 applied ticks and the M6a6 checkpoint at
262,144 ran through the same native landing task. Both used the archived
421-feature v1 observation encoder, v1 controls, a 40-tick cap and a
fall threshold of Y = 60. The evaluator exported each course by ID
through the frozen benchmark CLI, which checks its geometry hash.
It checked the full manifest and the original 20 validation lines
against their pinned digests. Both checkpoints ran those 20 courses in
manifest order, at their original spawn and yaw. Each course ran once
greedily and once per action seed 20261107–20261114. The single-slot
world reset seed was 20261107 in every episode. Sampling draws therefore
depend on the seed and the policy's own trajectory, independently of
termination on other courses.

The evaluator loads the archived checkpoint on CPU without a training
environment and calls `predict` in inference mode. It sends the returned
actions through `ParkourBatch.step` on every tick from spawn through
native termination. It checks the policy tensor digest, timestep
counter and caller Torch RNG before and after evaluation. Diagnostic
telemetry stays outside the policy input. Native success requires
arrival from the air, goal support and the feet center inside the goal.
The evaluator ran neither checkpoint on the final evaluation split.
It inspected existing validation witness inputs separately, with no
witness controls supplied to a policy or environment by the evaluator.
[Protocol, checkpoint hashes and witness audit](../experiments/m6b1-evidence/protocol.json),
[evaluator](../scripts/evaluate-generalization.py),
[native outcome implementation](../src/environment.rs).

A **valid takeoff** is a native grounded-to-airborne jump with upward
and forward displacement and velocity, initiated with the feet center
inside the last 2.5 blocks of the starting platform, bounded by spawn
Z. All courses use world +Z forward and +X lateral, including shifted
goals. Native support can persist beyond the platform's feet-center
bounds. The archive records these jumps separately from qualifying
takeoffs. **Clearance** uses an interpolated forward feet-center
crossing of the goal's near Z lip at or above platform height and
within its X span. The archive also records lip crossings at height
outside that span. A trajectory can cross outside the span and then
steer into a native landing, or cross within the span and drift out
before contact. Approach progress records the maximum forward advance
above the starting footprint and the grounded maximum separately.
Launch positions are pre-tick feet positions, and launch velocities
are post-tick native values in blocks per tick.

## Native landing results

The archived original-course assessment reproduced independently.
M6a5 landed 0/64 greedy and 60/64 sampled under full policy control.
M6a6 landed 64/64 in both modes, with 128 valid launches at tick 15
and 128 native landings at tick 26. Each episode hopped at tick 3.
The evidence comes from one training course, one training seed and
repeated deterministic initial conditions.
[Accepted M6a6 evidence](M6A6_LANDING.md).

| Validation family | M6a5 greedy | M6a5 sampled | M6a6 greedy | M6a6 sampled |
| --- | ---: | ---: | ---: | ---: |
| All | 4/20 | 33/160 | 7/20 | 53/160 |
| Straight | 1/7 | 16/56 | 4/7 | 22/56 |
| Basic straight | 1/4 | 16/32 | 4/4 | 22/32 |
| Long straight | 0/3 | 0/24 | 0/3 | 0/24 |
| Diagonal | 3/13 | 17/104 | 3/13 | 31/104 |
| Basic diagonal | 3/6 | 17/48 | 2/6 | 23/48 |
| Extended diagonal | 0/7 | 0/56 | 1/7 | 8/56 |

On matched course/seed pairs, fine-tuning converted 23 sampled failures
to successes and three sampled successes to failures. All sampled
regressions were lateral misses on V08 or V09. V09, V12 and V13
regressed greedily. Of the six new greedy successes, three were
straight and three were diagonal. M6a6 landed in at least one mode on
nine courses. M6a5 did so on eight.

The larger gaps remained difficult. M6a6 landed 31/48 sampled attempts
at gap 1, 14/48 at gap 2, 8/48 at gap 3 and 0/16 at gap 4. All gap-3
landings came from V16. On 0.5-block runways, greedy landings fell from
4/9 to 2/9 and sampled landings stayed at 23/72. With 3.5 or 4.5 blocks
of runway, M6a6 reached 3/6 greedy and 14/48 sampled, up from 0/6 and
5/48. For one-block-wide goals, M6a6 reached 1/5 greedy and 8/40
sampled versus 0/5 and 4/40. Neither checkpoint landed on either
+3-block lateral shift. These are descriptive groups with overlapping
geometric characteristics and few distinct layouts.

### Per-course results

Sampled columns count native landings out of eight. T/C/F/O counts
valid takeoff, strict clearance, fall and timeout across all nine
episodes per checkpoint. A check denotes greedy native landing.
Platform dimensions are X × Z. Full course IDs are in manifest order
in the protocol. The episode JSONL contains takeoff ticks, positions,
forward and lateral velocities, approach progress and landing or
failure positions for every greedy and sampled run.

| Course | Generator seed | Gap | X shift | Runway | Start | Goal | M6a5 greedy | Sampled | T/C/F/O | M6a6 greedy | Sampled | T/C/F/O |
| --- | ---: | ---: | ---: | ---: | --- | --- | :-: | ---: | --- | :-: | ---: | --- |
| V01 | 21 | 2 | +0 | 4.5 | 4×5 | 2×1 | — | 0 | 9/0/8/1 | ✓ | 2 | 9/4/5/1 |
| V02 | 19 | 1 | +0 | 0.5 | 2×1 | 2×3 | — | 8 | 9/9/1/0 | ✓ | 8 | 9/9/0/0 |
| V03 | 18 | 1 | +0 | 3.5 | 1×4 | 2×4 | — | 1 | 0/1/8/0 | ✓ | 4 | 2/8/2/2 |
| V04 | 11 | 2 | +0 | 0.5 | 4×1 | 3×2 | ✓ | 7 | 9/9/1/0 | ✓ | 8 | 9/9/0/0 |
| V05 | 10 | 3 | +0 | 4.5 | 2×5 | 5×5 | — | 0 | 8/0/9/0 | — | 0 | 9/0/9/0 |
| V06 | 26 | 4 | +0 | 2.5 | 5×3 | 1×1 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V07 | 4 | 3 | +0 | 4.5 | 4×5 | 1×5 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V08 | 7 | 1 | +2 | 4.5 | 3×5 | 1×4 | — | 4 | 9/5/2/3 | — | 4 | 9/2/3/2 |
| V09 | 19 | 1 | +1 | 0.5 | 2×1 | 2×3 | ✓ | 8 | 9/8/0/0 | — | 7 | 9/2/2/0 |
| V10 | 2 | 1 | −2 | 1.5 | 1×2 | 5×3 | — | 5 | 9/6/3/1 | ✓ | 8 | 9/9/0/0 |
| V11 | 7 | 2 | +1 | 4.5 | 3×5 | 1×4 | — | 0 | 9/0/8/1 | ✓ | 4 | 9/5/2/2 |
| V12 | 19 | 2 | +2 | 0.5 | 2×1 | 2×3 | ✓ | 0 | 9/1/6/2 | — | 0 | 9/0/9/0 |
| V13 | 19 | 1 | +2 | 0.5 | 2×1 | 2×3 | ✓ | 0 | 9/0/8/0 | — | 0 | 9/0/9/0 |
| V14 | 13 | 3 | +1 | 1.5 | 1×2 | 4×4 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V15 | 11 | 3 | −3 | 0.5 | 4×1 | 3×2 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V16 | 20 | 3 | −3 | 2.5 | 5×3 | 5×2 | — | 0 | 9/0/9/0 | ✓ | 8 | 9/7/0/0 |
| V17 | 26 | 4 | −1 | 2.5 | 5×3 | 1×1 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V18 | 24 | 2 | +3 | 0.5 | 4×1 | 5×4 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V19 | 19 | 2 | +3 | 0.5 | 2×1 | 2×3 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |
| V20 | 19 | 3 | +2 | 0.5 | 2×1 | 2×3 | — | 0 | 9/0/9/0 | — | 0 | 9/0/9/0 |

## Training-course spawn robustness

The six single-factor perturbations moved the seed-17 spawn by
±0.2 blocks in X or Z or rotated initial yaw by ±10°. Each standing
footprint fit over a full starting block at the original feet height.
The native reset initializes its contact flag as false even at a
supported spawn. Every variant established native ground contact at
the spawn surface by tick 2 using policy actions from tick 1. The
geometry, input mapping and native movement were identical across
variants. The control trace matched the original archive exactly.

| Spawn change | Greedy landing | Sampled landings | Greedy launch X, Y, Z | Sampled launch Z range |
| --- | :-: | ---: | --- | --- |
| Control | ✓ | 8/8 | 1.294, 64, 3.361 | 3.214–3.460 |
| X −0.2 | ✓ | 8/8 | 1.094, 64, 3.361 | 3.214–3.460 |
| X +0.2 | ✓ | 8/8 | 1.494, 64, 3.361 | 3.214–3.467 |
| Z −0.2 | ✓ | 8/8 | 1.419, 64, 3.113 | 3.014–3.260 |
| Z +0.2 | ✓ | 8/8 | 1.163, 64, 3.612 | 3.465–3.660 |
| Yaw −10° | ✓ | 8/8 | 1.779, 64, 3.180 | 2.997–3.331 |
| Yaw +10° | ✓ | 8/8 | 0.805, 64, 3.452 | 3.377–3.508 |

All 54 perturbed episodes landed. Including the nine controls, all 63
hopped at tick 3. The only second launch that moved off tick 15 was
yaw −10° with action seed 20261114. It launched from (2.279, 64, 3.276)
at tick 16 and landed at (3.519, 64, 6.005). Lateral translations
shifted the greedy launch X by exactly the spawn offset and left
its launch Z unchanged to the precision shown.

## Action-space compatibility

- V1 can press forward/back and strafe together, combine sprint and
  jump, and change keyboard inputs every tick on the ground or in the
  air. The pinned Horizon movement code interprets simultaneous keys
  and applies the jump and sprint rules. V1 retains the initial yaw.
  A strafe can add lateral movement and can reproduce some landings
  using different velocities from a yaw-aimed sprint jump.
- The stored witnesses for V02, V03, V04 and V10 fit v1 exactly up to
  no-op yaw assignments. Every witness uses simultaneous sprint and
  jump, with jump input on ticks 4–19. None needs strafe, sneak or
  more than the 40-tick cap. The remaining 16 use nonzero yaw during
  the approach or launch, which v1 cannot reproduce. The nine yaw
  cases where neither checkpoint landed in either mode are V05–V07,
  V14–V15 and V17–V20. They are candidates for a control-interface
  limitation. The stored witness only establishes that one route
  works. V12 and V13 demonstrate that a yaw-aimed witness can also
  have a successful fixed-yaw alternative, since M6a5 landed greedily
  on both.
- Fine-tuning sharply reduced use of available air steering. In
  greedy validation, M6a5 pressed a lateral key on 450/455 ticks
  selected while airborne, compared with 43/448 for M6a6. Those
  counts include the pre-contact ticks selected from the native reset
  observations. M6a6 requested sprint plus jump on all 30 observed
  greedy takeoffs and 226/242 sampled takeoffs. V16 provides a
  concrete example of effective air steering. Its greedy rollout
  used D on the final two ticks and landed at X = 1.387 inside
  the goal's upper X bound of 2.
  [V1 action mapping](../src/python.rs), [stored witness audit](../experiments/m6b1-evidence/protocol.json).

## Failure signatures and timing

The table assigns one primary signature per failed episode, pooling
greedy and sampled runs. Native outcome is tracked separately. The
classifier prioritizes a strict clearance with a missed landing,
then a high lip crossing outside the target X span, then timeout if
neither crossing explains it. For falls with neither crossing, it
checks grounded progress (25% of the runway), native launch and whether the feet reached
the far lip by platform height. A low crossing establishes a forward
range shortfall. The trace can show speed and launch location, but
the shortfall alone cannot attribute the miss to momentum or timing.

| Primary signature | M6a5 failures | M6a6 failures |
| --- | ---: | ---: |
| Insufficient forward reach at platform height | 99 | 70 |
| Incorrect lateral movement at the far lip | 30 | 44 |
| Clearance without native landing | 5 | 5 |
| No meaningful grounded approach and no valid takeoff | 9 | 1 |
| Total | 143 | 120 |

M6a5 ended in 135 falls and eight timeouts. M6a6 ended in 113 falls
and seven timeouts. Crossing evidence accounted for the timeouts
in the primary labels. No residual failures were assigned to
departure without a native jump, launch outside the approach window,
collision, a demonstrated action-space limit or unresolved causes.
The archive separately records takeoff validity, grounded contact
positions and all terminal locations. For example, V06 and V17
supported a second native jump beyond the runway lip. That support
alone is neither a valid feet-center takeoff nor evidence of a
physics fault. The unresolved vanilla local-player wall-contact and
sprint parity limitation still applies.

On V05 and V07, M6a6's greedy tick-15 jumps began 1.51 and 1.69
blocks from the lip, respectively. They had post-jump forward
speeds of 0.305 and 0.301 blocks/tick, but still fell 0.71 and
1.03 blocks short of the far lip at height. Both stored witnesses
jumped on tick 19, 0.54 blocks from the lip, using yaw. V08 shows a
different failure. M6a6 crossed its far lip at Y = 65.14 and X = 1.14
against a target of X in [2, 3), with enough forward range and too
little lateral movement.

Across 180 validation episodes per checkpoint, both policies hopped
at tick 3 every time. M6a5 jumped a second time in 81 episodes,
always at tick 15. M6a6 did so in 82, also always at tick 15.
M6a5's nine greedy second launches started at the same coordinates
across layouts. M6a6's ten greedy second launches varied between
Z = 3.313 and 3.493, spanning takeoffs before and beyond the lip.
Occasional third jumps also shared a tick, 27. This regularity and
the narrow training-spawn perturbation response support a learned
timing pattern that transfers when the geometry fits it. Native
contact timing after the initial hop also constrains when the next
jump can occur. Changes in approach and steering, including V16's
late D inputs, show some state-dependent control. The evidence
supports partial movement transfer with weak adaptation of launch
timing to geometry.

## Next experiment

After review, run one predeclared 131,072-tick PPO continuation from
M6a6 on eight courses from the frozen training split, with two of the
existing 16 slots per course. Choose layouts with v1-compatible
stored witnesses, spanning short and long runways, different gaps
and both straight and shifted goals. Use the existing observations,
actions, sparse landing reward and PPO settings. Evaluate only the
fixed end checkpoint on the same validation protocol, with the
original training course as a retention check. Compare launch
distance to the lip, timing across runway lengths and native
landing by family. Reserve the final evaluation split.

## Reproduction and verification

M6a6 evidence was accepted at `05d08b5285fe209e50b31c0e1fa0d4726790abe3`
and recorded in `6a74c49`. The M6b1 evaluator is at
`f98c1471750d4d98d51dc3f3361a1dd0b42223bc`. The Horizon reference was
clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. Run from the
repository root with the prepared bundle and available CPU indices.

```bash
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features horizon --bin parkour-benchmark

taskset -c 6-9 ./scripts/verify.sh
taskset -c 6-9 ./scripts/verify.sh --horizon
taskset -c 2-5 ./scripts/verify-python.sh
taskset -c 2-5 ./scripts/verify-python.sh --ppo
taskset -c 10 ./scripts/benchmark.sh 1 1
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short

# Use fresh output paths.
taskset -c 0 python scripts/evaluate-generalization.py artifacts/m6b1-verified
taskset -c 0 python scripts/evaluate-generalization.py artifacts/m6b1-repeat
diff -qr artifacts/m6b1-verified artifacts/m6b1-repeat
for file in protocol.json episodes.jsonl trajectories.jsonl.gz; do
    cmp "experiments/m6b1-evidence/$file" "artifacts/m6b1-repeat/$file"
done

taskset -c 0 python scripts/evaluate-landing.py experiments/m6a5-evidence 131072 artifacts/m6b1-verification/m6a5-original --fixed-script
taskset -c 0 python scripts/evaluate-landing.py experiments/m6a6-evidence 262144 artifacts/m6b1-verification/m6a6-original
diff -qr experiments/m6a6-evidence/frozen artifacts/m6b1-verification/m6a5-original
diff -qr experiments/m6a6-evidence/final artifacts/m6b1-verification/m6a6-original

(cd experiments/m6a5-evidence && sha256sum -c SHA256SUMS)
(cd experiments/m6a6-evidence && sha256sum -c SHA256SUMS)
(cd experiments/m6b1-evidence && sha256sum -c SHA256SUMS)
git diff --exit-code 05d08b5 -- benchmark experiments/m6a5-evidence experiments/m6a6-evidence
git diff --check
```

Setup and both locked builds passed on Rust 1.99.1 and Python 3.12.14.
The existing release linker warning concerned a deprecated optimization
setting. The Rust suites passed 24 default and 59 Horizon correctness
tests, with three opt-in throughput tests skipped. The existing Horizon
suite includes archive integrity checks and replay of previously stored
benchmark witnesses across the frozen manifest. The final split received
no policy rollouts. Both Python modes passed seven interface tests and
one native fault test. PPO mode passed all 20 PPO tests. The reference
smoke passed its two-player isolation and 64-tick replay checks using
the pre-existing binary. All six resource hashes and archive hashes
matched. The independent M6b1 runs matched byte for byte, and the
original-course assessments matched the archived JSON and trajectories.
A separate trace cross-check matched all 423 summaries to their
terminal frames and matched the M6b1 greedy spawn control to the
archived trace frame by frame.

The trace cross-check can be rerun against the checked-in evidence.

```bash
python - <<'PYTRACE'
import gzip
import json
from pathlib import Path

root = Path("experiments/m6b1-evidence")
keys = ("checkpoint", "suite", "variant", "course", "mode", "action_seed")
with (root / "episodes.jsonl").open() as summaries, gzip.open(root / "trajectories.jsonl.gz", "rt") as traces:
    rows = [(json.loads(a), json.loads(b)) for a, b in zip(summaries, traces, strict=True)]
assert len(rows) == len({tuple(a[k] for k in keys) for a, _ in rows}) == 423
for a, b in rows:
    assert all(a[k] == b[k] for k in keys)
    frames = b["frames"]
    assert [f["tick"] for f in frames] == list(range(a["end_tick"] + 1))
    assert a["end_position"] == frames[-1]["position"]
    end = frames[-1]
    assert a["native_landing"] == (end["status"] == "success" and end["grounded"] and end["reward"] == 1)
control = next(b["frames"] for a, b in rows if a["variant"] == "control" and a["mode"] == "greedy")
with gzip.open("experiments/m6a6-evidence/final/movement-traces.json.gz", "rt") as archive:
    original = json.load(archive)["greedy"][0]
assert control == [original["initial"], *original["steps"]]
PYTRACE
```

The first diagnostic run stopped when its spawn assertion expected a
grounded flag on tick 1. The check now verifies support by tick 2,
matching Horizon's native reset behavior and preserving the policy's
original pre-tick observations. Results measure two related checkpoints
from one training seed on 20 level two-platform layouts in one
prepared build. Cross-build reproducibility, additional training seeds,
multi-jump courses and fixed-yaw reachability on the nine candidate
layouts remain open. M6b1 is ready for user review.
