# Wave 2F · M9b controls, observations and rewards

M9b is an opt-in headless research profile on `wave2/learning`, based on
`6d8eba5d028614687b91b9f0400a9c7f8f6118d9`. It is available through
`scripts/m9b-ablation.py --profile m9b` or `ExperimentalGoalBatch`. The managed
custom profile remains M9a. Horizon movement stays at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`.

The archived 65,536-tick comparison on the frozen custom course produced
103/192 legacy, 136/192 reward-only and 23/192 M9a sampled completions. Per-seed
counts were respectively 27/35/41, 46/41/49 and 4/2/17. These are three paired
trained policies per arm. The M9a change bundled control timing, sprint, crouch,
costs and input/output changes. The deterministic tests establish feasibility
and specific mechanisms. The effect on learning remains unmeasured.
[Audit 2](../audits/AUDIT_02_PHYSICS_CONTROLS_REWARDS.md) ·
[Audit 3](../audits/AUDIT_03_PPO_SCIENTIFIC_VALIDITY.md) ·
[Archived comparison](../evidence/m9a-comparison.json)

## Action v6

The six categorical heads use `[3,3,2,2,2,7]`, in order longitudinal, lateral,
jump held, sprint disabled, crouch held and relative turn. The v5 decoding of
direction, sprint polarity, crouch and turn is retained. Default M9b requests
sprint on and crouch off at reset, clears native sprint when requested off, and
disables the forward double-tap shortcut. Native sprint, pose and physics
remain under Horizon's control.

- A fresh jump press can deliver one native jump input on the press tick or
  any of the next three applied ticks. Delivery requires native ground at
  input time and a native jump delay of at most one, because Horizon decrements
  the timer before attempting the dry ground jump.
- A release cancels any pending press before delivery and re-arms a fresh edge.
  Delivery consumes the press. Expiry also clears the buffer. Holding after
  delivery or expiry cannot schedule another jump. No adapter cooldown is added.
- Every waiting tick supplies false to native jump input. A press on the
  collision tick can therefore take off on the following tick if still held.
  A masked slot neither advances nor ages the buffer. A selected reset clears it.
- The four-tick window covers the two archived inputs that begin three ticks
  ahead of takeoff. Its duration is a research choice, with no training
  optimization or comparative search over buffer lengths.

The comparison below uses identical flat-platform movement and sprint
semantics across the three gates. The first jump takes off at 3 and lands at 14.

| Second jump request | Level held | M9a edge | M9b buffered |
| --- | ---: | ---: | ---: |
| Hold the original press across landing | 15 | — | — |
| Press airborne at 8 and hold | 15 | — | — |
| Press airborne at 12 and hold | 15 | — | 15 |
| Press on landing tick 14 and hold | 15 | — | 15 |
| Press at 12, release at 14 | — | — | — |
| Fresh press at 15 | 15 | 15 | 15 |
| Press at 14, release at 15, press at 16 | 16 | 16 | 16 |

The archived reward-only v4 run reproduced all 39 frames including reset.
Using v4's observed actual sprint flag to translate the sprint request, M9a
missed takeoff 3 and failed to finish. Retiming its jump input alone to pulses
at 3, 15 and 27 reproduced the trajectory. M9b with the original jump requests
and the same translated sprint reproduced the trajectory without retiming.
The sprint translation uses the recorded trajectory as an offline
counterfactual and establishes no online policy result.

## Observation v5

The raw v6 batch has 434 float32 channels. The experimental goal wrapper
appends five channels for 439 total. The first 421 native channels and the next
three request channels follow v5's raw layout. All existing versions keep their
original order and width.

| Zero-based channels | Encoding |
| --- | --- |
| 3, 4, 15 | Native ground, actual sprint, remaining fraction of the tick cap |
| 421–423 | Previous sprint disabled, requested crouch, jump held |
| 424–427 | Native jump readiness for the next tick, jump delay / 10, pending lifetime / 4, native support present |
| 428–430 | Native crouching, swimming and other non-standing pose flags. All zero means standing. |
| 431–433 | Goal-center XYZ, each signed `log1p(abs(offset)) / log(2^32)`. The old clipped vectors are also available. |
| 434–436 | Existing wrapper goal-center XYZ divided by 8 and clipped |
| 437–438 | Last grounded and highest grounded goal proximity, in [0,1] |

The tests reproduce three alias classes. The ceiling hop and idle history
have identical 421-float v4 rows at tick 5 but yield different jumps on tick 6.
V6 exposes both readiness and delay. Two buffered histories can share
kinematics and held state on landing while only one has time left in its queue.
Two wall histories yield identical M9a rows at tick 50 and identical following
motion, yet tick 52 rewards are +0.001314515 and −0.0001. The recreated wall
schedule produces the same reward split with a different earlier closest
distance than the audit. The experimental high-water field separates the
histories. Goals at (20,63,20) and (40,63,20) clip to the same M9a reset row,
while the signed-log X channel separates them.

Readiness describes dry ground and the timer. Other state, including native
motion internals, support geometry beyond the local occupancy grid and
far-distance float32 quantization, still limits what the policy can infer.
Requested crouch and native pose are separate fields. Requested sprint can
be on while native sprint is off.

## Reward and deadline

The experimental reward version is `m1_goal_experiment_v5`. By default it pays
+10 for the native goal landing and −0.2 for a fall or deadline. Time,
progress, away, jump and mode-transition payments are zero. The sparse
configuration makes the objective explicit and provides a control for the
grounded-shaping ablation.

- Last grounded proximity uses the latest non-fall grounded distance to the
  closed goal top rectangle. Before any grounded measurement it uses spawn
  distance. Highest grounded proximity retains the closest such approach.
  Proximity is `max(0, 1 - distance / spawn_distance)`, with zero for
  zero-distance spawns. Both are diagnostics.
- Intermediate achievement counts native qualifying contacts on non-goal
  support cells, with distinct support coordinates listed separately.
  Revisits can increase the contact count. Geometry has no authored
  waypoint ordering, and a support cell is only a contact location.
- Native `success` is the only source of `native_complete`, `goal_landings=1`
  and `route_progress=1` in the experimental summaries. The flat walk-in
  reproduced M9a's 0.99 progress, +0.099 progress reward and zero native
  finishes. M9b recorded proximity 1.0, completion 0.0 and zero progress
  reward for that walk.
- The optional grounded-shaping arm pays the historical positive increments
  of the grounded high-water mark capped at 0.99. It pays no extra shaping on
  success. Revisiting the same ground cannot renew the reward. A legitimate
  detour can earn nothing until it sets another grounded record. An approach
  into the goal without landing can still earn the entire shaping budget in
  that arm. M9a's −0.0001 time cost made early retreat pay −0.2017 versus
  −0.2600 for 600 idle ticks. Both paths pay −0.2 undiscounted with the sparse
  configuration. With discounting, the timing of a penalty still affects return.

A state-local discounted potential could use
`gamma * Phi(next) - Phi(current)` with a common zero terminal potential.
It telescopes in discounted return and avoids the hidden record state.
A straight-line potential still biases local feedback on winding courses,
and setting a nonzero terminal potential would change the objective.
First-contact credit on an authored route would need ordered, validated
waypoints and a revisit rule. This wave records contacts without assigning
credit or inventing waypoints.

M9b treats the cap as a finite scored deadline. The native status remains
`truncated` for outcome reporting and replay, but the experimental wrapper
returns learner `terminated=True, truncated=False` on expiry. Remaining time
is visible. Native success wins at the exact cap. Raw native batches and
historical wrappers retain their bootstrap-through-expiry behavior. The
`bootstrap` ablation deliberately recreates the continuation surrogate with
the same cap and boundary charge.

The SB3 collector probe fixes current value at 0, final-state value at 2,
reset value at 7 and gamma at 0.995. It separately checks raw reward,
the terminal observation copy and the returned reset row.

| Native outcome | M9b raw / target | Bootstrap arm raw / target | Historical M9a raw / target |
| --- | --- | --- | --- |
| Success at tick 26 before cap | +10 / +10 | +10 / +10 | +9.9999 / +9.9999 |
| Fall | −0.2 / −0.2 | −0.2 / −0.2 | −0.2001 / −0.2001 |
| Expiry | −0.2 / −0.2 | −0.2 / +1.79 | −0.2001 / +1.7899 |
| Success exactly at cap 26 | +10 / +10 | +10 / +10 | +9.9999 / +9.9999 |

## Deterministic witness gate

| Course | Takeoffs | Native contact and outcome |
| --- | --- | --- |
| Frozen 33-block custom course | 3, 15, 27 | Intermediate ticks 14 and 26, success at 38. Positions, velocities, yaw, sprint, takeoff and contact events match the v4 reference. |
| Raised sequential one-block supports | 6, 15 | (0,64,2) at 14 and goal (0,64,5) at 26. The second press starts at 12 and delivers on the first post-landing tick. |
| Winding route with a right-angle turn | 6, 24 | (0,63,3) at 17 and goal (4,63,4) at 35. The input turns east between jumps. |
| Restricted jump under low ceiling | 6 | Takeoff clips at feet Y 64.2 and lands on the goal across the gap at (0,63,2) on tick 8. |

The focused suite contains all four action schedules. The frozen witness
always runs against the tracked geometry and extracted v4 request sequence.
Set `M9B_ARCHIVED_TRACE` to the read-only archived greedy trace for frame-by-frame
comparison against its original bytes. That check ran in Wave 2F. The other
three witnesses are fixed synthetic layouts in the test source.
[Witnesses and probes](../../tests/ppo/test_m9b.py)

## Later quiet-machine comparison

Use the frozen course SHA-256
`a54cc9dce46a7eb91e8a64ea3c75477d4fae8e1065c46e0c4051ac4a5c2809a8`,
unchanged spawn, horizon 600 and fall cutoff Y 106. Use the same verified
worktree revision, rebuilt native extension, prepared resource snapshot and
locked Python environment across all arms. The runner records the native,
course and selected physics input digests, full factors, reward settings,
runtime versions, and an initialization digest. Preserve the exact prepared
resource bundle used for the comparison. The selected digests are not a
complete inventory of every file loaded by Horizon.

| Contrast | Controlled change |
| --- | --- |
| `level`, `edge` vs `m9b` | Jump gate only |
| `reset-sprint-off` vs `m9b` | Initial requested sprint and first transition baseline |
| `sprint-release` vs `m9b` | Sprint key release instead of clearing native sprint |
| `double-tap` vs `sprint-release` | Re-enable the seven-tick forward shortcut with key-release semantics |
| `no-crouch` vs `m9b` | Remap the sampled crouch action to release before applying it |
| `sprint-cost`, `crouch-cost` vs `m9b` | −0.002 per transition for the named request only |
| `no-history` vs `m9b` | Zero channels 421–423, 425–426 and 437–438. Keep instantaneous readiness, support, pose and geometry. |
| `grounded-shaping`, `tick-cost` vs `m9b` | Add high-water scale +0.1 or tick cost −0.0001 separately |
| `bootstrap` vs `m9b` | Same native deadline and raw rewards, different learner flag |
| `legacy`, `reward-only`, `m9a` | Original environment contracts as external anchors |

All v6 arms keep the same input and output dimensions. At a common seed their
initial weights should hash identically. All six heads still sample and
contribute to joint log probability and entropy in the remapped crouch arm.
The rollout buffer retains the sampled action, while the simulator and replay
record the applied request. Zeroed observation channels preserve the shape
and initialization while removing input signals. These choices keep the
head count and number of draws the same in a fixed-width prediction. Once
states or parameters diverge, sampled actions can diverge. The unused crouch
head can still contribute gradients through entropy and the joint PPO ratio.
A head removed or masked in the probability distribution would measure a
different intervention. Historical references differ in dimensions and
categorical heads, so their equal seeds do not imply paired initial weights
or categorical draws.

Run sequentially after the witness gate passes. The runner also reruns the
focused suite and requires a clean tree before each comparison beyond one
rollout. Use a fresh output root.

```powershell
. ./scripts/windows-common.ps1
$env:PYTHONPATH = "$PWD/python"
$env:TMP = (New-Item -ItemType Directory -Force .local/m9b-tmp).FullName
$env:TEMP = $env:TMP
$py = "$PWD/.venv/Scripts/python.exe"
& $py -m unittest discover -s tests/ppo -p test_m9b.py -v
if ($LASTEXITCODE) { throw 'Witness gate failed' }
$arms = @('m9b','level','edge','reset-sprint-off','sprint-release','double-tap',
          'no-crouch','sprint-cost','crouch-cost','no-history','grounded-shaping',
          'tick-cost','bootstrap','legacy','reward-only','m9a')
foreach ($seed in 20261107,20261108,20261109) {
    foreach ($arm in $arms) {
        & $py scripts/m9b-ablation.py --profile $arm --seed $seed --ticks 65536 --samples 64 `
            --output ".local/m9b-comparison/$seed/$arm"
        if ($LASTEXITCODE) { throw "Failed $seed/$arm" }
    }
}
```

Use 32 complete rollouts of eight slots × 256 with minibatches of 256, four
epochs, 1,024 Adam steps, separate 128×128 Tanh MLPs, LR 0.0003, gamma 0.995,
GAE 0.95, clip 0.2, entropy 0.015 and one Torch CPU thread. The endpoint is
the fixed final policy. Sample 64 episodes at world seeds 92612–92675 and
policy seed 61337, with predictions at fixed width even when some slots
finish. Record the single greedy episode at world seed 92611 separately.

The primary endpoint is per-training-seed native sampled completion rate.
Report all paired differences in counts and percentage points, their mean
and uncertainty at the training-seed level. Three seeds have weak power
for inference and cannot support per-episode significance tests. Report
falls, timeouts, qualifying intermediate contacts, returns and reward
components, and control use per applied tick. For v6, also report actual
takeoffs and missed eligible-held ticks per eligible-held tick. That
diagnostic includes deliberate holds after a press was consumed or expired.
The historical anchors lack this denominator. Check the config, checkpoint
and initialization hashes before comparing runs. Interpret each contrast
conditional on its baseline. Interactions, training across unseen layouts
and the completion guardrail for a managed default need separate evidence.
Keep the frozen M5b2 reserved split out of iterative selection.

## Compatibility boundary

Historical actions 1–5, observations, reward classes, and native step/timeout
flags retain their contracts. The standalone v6 pose trace uses the existing
frame shape with action prefix, heading, yaw, crouch and native outcomes.
The shared Rust reader accepts and validates it, and retains v4/v5 and
untagged playback. Pair an experimental trace with the saved run config to
recover the v6 ablation factors. The managed archive validator and publisher
would need an explicit v6 allowlist and factor/config binding before ingesting
these runs. A managed display would need to use native completion separately
from experimental proximity and contact diagnostics.

The historical evaluator's catalog deliberately binds exact source hashes.
Wave 2F changes those hashes, so catalog-bound runs must use the trusted
baseline revision/build. The two positive catalog tests reject the Wave 2F
source before deserialization. This is a compatibility limit of the current
gate. The catalog, checkpoint bytes and validation policy are preserved.
The standalone runner starts fresh policies and has no resume route.

## Verification

All work used private `.venv`, `target` and `.local` paths in the Wave 2F
checkout. The prepared resources, frozen course and original trace were read
from their existing locations.

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:TMP = (New-Item -ItemType Directory -Force .local/tmp).FullName
$env:TEMP = $env:TMP
$env:VIRTUAL_ENV = "$PWD/.venv"
$env:PYO3_PYTHON = "$PWD/.venv/Scripts/python.exe"
$env:PYTHONPATH = "$PWD/python"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv sync --locked --no-install-project --group ppo --python 3.12.14
& $env:PYO3_PYTHON -m maturin develop --uv --locked
$env:M9B_ARCHIVED_TRACE = (Get-ChildItem `
    ../horizon-parkour-rl/artifacts/m9a/comparison/reward-only/20261107 `
    -Recurse -Filter eval-000000065536-greedy-00.json)[0].FullName
& $env:PYO3_PYTHON -m unittest discover -s tests/ppo -p test_m9b.py -v
```

| Verification command | Result |
| --- | --- |
| Git for Windows Bash `scripts/verify.sh` | Passed the nested `scripts/setup.sh`, 33 base tests and tooling failure paths. An initial Bash invocation picked Git's `link.exe`. The passing run used a local MSVC `CC` probe adapter and set `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER` to the path from `Get-Command link.exe` in the native build shell. |
| `cargo fmt --all -- --check` and `cargo clippy --locked --all-targets --features python -- -D warnings` | Passed. |
| `cargo test --locked --features horizon` | Passed 70 existing tests, with one opt-in throughput test ignored. The later `cargo test --locked --features horizon replay::tests` passed the new v6 playback and v4/v5 compatibility test. |
| `cargo test --locked --features python --lib python::tests` and `cargo test --locked --features viewer --bin replay-viewer` | Passed one native fault-prefix test and eight offline viewer tests. |
| `python -m unittest discover -s tests/python -v` | Passed 19 existing interface tests. |
| `python -m unittest discover -s tests/ppo -p test_m9b.py -v` | Passed all 10 focused tests, including the 39-frame archive comparison. The original trace SHA-256 was `fc5b6255844dc96c30d8e4679ed0b468e2d90f0650f9bb1263dba0f7510aec66`. |
| `python -m unittest discover -s tests/ppo -v` | Initial run had 57 passing tests, two exact-source rejections and four worker-test setup failures because the manually copied extension had no installed package metadata. `maturin develop --uv --locked` installed the editable distribution and rebuilt the extension. All four passed with `-p test_replay_recovery.py` after that install. The two exact-source rejections remain on this branch. |
| `python -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v` under the baseline | All 10 passed in a private `git archive` extraction of `6d8eba5`, with a copy of the trusted Wave 1 `_native.cp312-win_amd64.pyd`, the locked Wave 2F Python environment and `PARKOUR_EXPORTER` pointing to the isolated benchmark binary. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | Passed 1,140 cases, 200 stored witnesses and their perturbation sample. Git found zero changes under `benchmark`, `fixtures`, `experiments` and `docs/evidence` versus `6d8eba5`, and zero diff in the pinned Horizon tree. |

The bounded runner check used `--seed 20261107 --ticks 2048 --samples 2`
with `--profile m9b` and `--profile no-crouch` sequentially, each writing to
its own `.local/m9b-smoke` output. Both applied and optimized one complete
rollout with 32 Adam steps. The policy initialization hash matched
(`a468eaeb3066a2c2b2eb13b4ec53d120ed902f8c3b029100789c441e473316d3`).
One final M9b rerun with the rebuilt editable package verified the v6 replay
and expanded resource metadata. Greedy and sampled outcomes all fell in these
one-rollout checks. They provide pipeline coverage only.

The full multi-seed experiment, aggregate Windows verifier and client launch
were outside this verification. All tests were headless. The next research
step is the fixed-final, paired screen above, followed by unseen-layout
replication before any managed-default decision.
