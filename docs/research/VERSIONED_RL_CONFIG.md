# Versioned RL configuration, Milestone 1

The additional Milestone 2 registry entries and their runtime contracts are
documented in [Held controls, full-map observations and PPO](HELD_CONTROLS_FULL_MAP.md).
Milestone 3 activates G0/G1/G2/A0/A1 and adds the optional, independently
versioned termination contract; see [experimental rewards](EXPERIMENTAL_REWARDS.md).

The registry defines five independent semantic identifiers. An identifier
continues to mean the same thing after a new version is added. Changes to
action decoding, observation order or meaning, reward rules, task behavior,
or policy architecture require a new identifier for the affected component.
A portable file also has a separate format version, `schema: 1`.

This is the first milestone of the **versioned RL environment**. The course
representation milestone in [MILESTONES.md](../MILESTONES.md) describes the
earlier M1 course format used for the frozen course input.

## Compose and run

From the repository root, build the native validator and compose a
configuration. The example is a one-rollout lifecycle smoke using the existing
six-jump fixture and reward. On Windows, use the MSVC environment from
`scripts/windows-common.ps1` and the installed Python 3.12 PPO environment
for the worker.

```powershell
cargo build --locked --manifest-path rl-config/Cargo.toml
New-Item -ItemType Directory -Force .local | Out-Null
uv run --project configs --locked --python 3.12.14 python scripts/resolve-config.py managed_named_route --output .local/smoke.json training.envs=2 policy.n_steps=4 policy.batch_size=8 training.steps=8 training.seconds=30 task.max_ticks=4 training.evaluation.sampled_episodes=1
$identity = (Get-FileHash .local/smoke.json).Hash.ToLowerInvariant()
$run = & .venv/Scripts/python.exe scripts/overnight.py start-config .local/smoke.json $identity --root .local/versioned-runs
& .venv/Scripts/python.exe scripts/overnight.py status $run
```

The resolver prints the
lowercase SHA-256 and permits repeated publication of identical bytes to the
same output file. Use individual Hydra overrides or swap config groups, for
example `action=v4`. Always resolve again after editing YAML or overrides.
The `config_sha256` argument to `start-config` is the expected identity from
resolution or a trusted manifest. `start-config` takes the seed, PPO settings,
episode limits and budgets from the JSON. It takes a named course fixture
(default `six-jump`) or a validated existing M1 course with `--course-file`
according to the selected task. For custom tasks set `task.fall_below_y`
explicitly. The stock custom CLI derives that value from geometry.

Hydra 1.3.8 and OmegaConf 2.3.0 are pinned in `configs/uv.lock` and were tested
on CPython 3.12.14. The PPO environment and its historical lockfile are separate.
Both the controller and detached worker validate JSON with the same
`parkour-config` binary. They locate it in `rl-config/target/debug` or
`rl-config/target/release`. Set `PARKOUR_CONFIG_BIN` to use another trusted build.
Rust callers can depend on the standalone `parkour-config` crate and call
`ResolvedConfig::load(&bytes, expected_sha256)` directly. The CLI equivalent
is `parkour-config check SHA256`, reading the exact bytes on standard input.

## Schema and compatibility

Every original field is required; the Milestone 3 `termination` group is
optional for historical configurations and required for experimental rewards.
Unknown or duplicate keys, invalid JSON
types, nonfinite numbers, unsupported schemas and incompatible combinations
are errors. Identifiers are exact and case-sensitive.

| Group | Fields |
| --- | --- |
| Root | `schema` = integer 1 and the six groups below |
| `action`, `observation` | Each contains its integer `version` |
| `reward` | String `version` and a `coefficients` object |
| `task` | String `version`, u32 `max_ticks` in 1–2,147,483,647 (`i32::MAX`), capped at 1,200 for custom courses, finite `fall_below_y` |
| `termination` | Milestone 3 only: string `version` = `scored_deadline_v1`; omitted for historical rewards |
| `policy` | String `version`, `net_arch`, `n_steps`, `batch_size`, `n_epochs`, `learning_rate`, `gamma`, `gae_lambda`, `clip_range`, `ent_coef` |
| `training` | u32 `seed`, positive u32 `envs`, positive u64 `seconds`, `steps` (null or u64 at least `envs`), Boolean `record_attempts`, `evaluation` |
| `training.evaluation` | Positive u64 `every_ticks` and `every_seconds`, positive u32 `sampled_episodes`, u32 `policy_seed` and `world_seed` |

`sb3_ppo_mlp_v1` is the existing managed SB3 2.7.1 CPU MLP policy with two
128-wide hidden layers, Tanh, Adam, and the runner's existing SB3 defaults for
settings absent from `policy`. Rollout ticks must cover at least one
minibatch and divide evenly into minibatches of at least two ticks. Training
epochs and learning rate are positive. Discount and GAE lambda are in
[0, 1], clipping is in (0, 1], and entropy cost is nonnegative.

| Task | Action | Observation | Reward |
| --- | --- | --- | --- |
| `named_route_v1` | 3 | 2 | `six_jump_route_v1` |
| `marked_route_v1` | 3 | 2 | `m1_ordered_route_v1` |
| `custom_goal_v1` | 3 or 4 | 3 | `m1_goal_distance_v1`, `m1_goal_distance_v2`, `m1_goal_distance_v3` |
| `custom_goal_v1` | 5 | 4 | `m1_goal_distance_v4` |

All four rows use `sb3_ppo_mlp_v1`. The registry also recognizes action
versions 1, 2 and 6, observation versions 1 and 5, `native_sparse_v1`,
`m1_goal_experiment_v5`, and the historical landing, runway approach and
takeoff task IDs. Their original entry points continue to own their
compatibility and restore rules. See
[the controls and rewards audit](../audits/AUDIT_02_PHYSICS_CONTROLS_REWARDS.md)
and [the PPO audit](../audits/AUDIT_03_PPO_SCIENTIFIC_VALIDITY.md).

All reward sets contain `finish`, `progress`, `fell` and `timeout`. Finish
is positive and fall and timeout costs are nonpositive. Route rewards also
require `landing`, below finish, with progress between zero and 10% of
landing. Goal rewards require nonpositive `tick` and `away`, with progress
between zero and 10% of finish. V4 adds `jump`, `sprint_transition` and
`crouch_transition`. V4 requires zero jump and away coefficients and
nonpositive transition costs. For goal v1–3 supply zeros for omitted
historical terms when authoring a portable file. Old archives still apply
the original defaults for omitted terms.

G0, G1, G2, A0 and A1 were gated drafts during Milestone 1. The explicit
Milestone 3 request supplies their mapping and reward equations. Their
declarations now resolve with action v7, observation v6, full-map PPO v2,
the new immutable reward IDs and `termination.version=scored_deadline_v1`.
They require an explicit fall cutoff and retain existing managed training
defaults. Resolving a declaration does not authorize a learning experiment.

## Canonical bytes and provenance

The Rust schema is the serializer. It emits UTF-8 with struct field order,
lexicographic reward coefficient keys, typed u32/u64 integers, the locked
Serde JSON f64 representation, compact separators and no trailing newline.
SHA-256 covers the literal file bytes. Consumers refuse noncanonical bytes
even if a digest matches. Effective values determine the digest regardless
of YAML ordering, declaration name or override order. Keep the codec for
schema 1 stable and add a new schema version for an incompatible format.

Each `start-config` run stores the original canonical bytes as
`resolved-config.json`. `config.json` records the complete worker
projection, the frozen course and geometry hashes, the resource path,
replay policy, and resume selector. Launch pins both config hashes across
the worker handoff. `provenance.json` records those identities, all five
versions, project and source hashes, native extension and validator hashes,
runtime and package versions, and the effective Horizon physics manifest.
Course and physics fingerprints identify inputs outside the portable
configuration. Existing replay and checkpoint journal formats still apply.

Each versioned PPO checkpoint embeds the resolved config SHA-256 alongside
the existing semantic tags. Restore verifies the parent sidecars and
checkpoint bytes under the existing `--trust-local-archive` contract.
It compares the embedded tag to the **parent** identity before attaching
the environment. The validated settings must agree across segments except
for the resumed seed and segment budgets. A child records its own identity
and writes it into its checkpoints. Resume starts a fresh world/RNG stream
using the existing PPO and Adam restoration semantics.

Parkour Studio composes one of eight bundled profiles through the same locked
authoring environment and launches it through the same `start-config` contract.
The Action, Observation and Reward selectors apply a complete compatible profile
after the player chooses it. Standard (M9a) is selected when opening a new course.
Guided and Ordered objectives require validated authored targets. Autonomous
uses the course finish and ignores route hints. The six-jump smoke uses its
original built-in fixture and fixed budget.

Custom Studio runs offer 30, 60, 180 or 600 seconds with a 600-tick episode cap.
The fall cutoff is four blocks below the lowest exported block or the floored
spawn height, whichever is lower. The original M9a, ordered-route and six-jump
smoke PPO and reward settings match the former Studio launch path. The five
experimental profiles use their published semantic contracts and PPO defaults.
The confirmation shows the selected source digest. When Studio materializes an
import or bundled course as a save-owned export, the archive binds the verified
export bytes and Training Status shows that digest and the config digest.
The native status reader checks the archived canonical bytes with the same
Rust validator and compares the worker projection before displaying the
versions. It reports unavailable metadata on verification failure while the
replay reader continues applying its existing course and recording checks.
Runs from before the resolved-config format display historical metadata.

Ordinary `start`, archived replay and earlier research scripts retain their
existing defaults and formats. Managed resume
recognizes the reviewed pre-registry controller and worker hashes at
`c1b9a5a`, with the existing source, physics, package and checkpoint checks.
The older partial-physics opt-in and historical evaluation catalog also
remain in force.

## Verification

The worktree branched from GitHub `main` at
`c1b9a5ae04a47da6ec3ddaf98a2cf0edb6be1b55`. Verification used native Windows,
Rust 1.99.1, CPython 3.12.14, MSVC and the prepared Minecraft 26.3 resources.
The Bash tools ran under Git Bash with an MSVC compiler probe adapter in
the isolated worktree. Python tests used the locked PPO environment,
`PYTHONPATH` pointing to `python`, a private `TEMP` and `TMP`, and
`PARKOUR_EXPORTER` pointing to `target/debug/parkour-benchmark.exe`.

| Command | Observed result |
| --- | --- |
| `uv lock --project configs --check` | Passed. The lock resolved the authoring pins. |
| `cargo build --locked --manifest-path rl-config/Cargo.toml` and `cargo clippy --locked --manifest-path rl-config/Cargo.toml --all-targets -- -D warnings` | Passed. |
| `uv run --project configs --locked --python 3.12.14 python -m unittest discover -s tests/config -v` | 8 passed. Includes canonical byte and digest stability across processes, all five draft gates, malformed values and schemas, duplicates, same-shape incompatibility and tamper rejection. |
| `bash scripts/setup.sh` | Passed. The Horizon reference was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. |
| `bash scripts/verify.sh` | 36 Rust tests passed and tooling failure paths passed. |
| `bash scripts/verify.sh --horizon` | 73 Rust tests passed and one opt-in throughput test was ignored. Tooling failure paths passed. |
| `uv sync --locked --no-install-project --group ppo --python 3.12.14` and `.venv/Scripts/python.exe -m maturin develop --release --locked` | Passed. A separate check showed Hydra and OmegaConf absent in the worker interpreter. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | 67 passed. Includes Windows worker handoff, source selection and archive behavior. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | 24 passed. Includes the original six-jump and existing action and observation variants. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | 82 passed. The historical evaluation protocol tests preserve the source gate inherited from main. Other historical checkpoint suites reproduced recorded evaluations. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_resume.py -v` | 16 passed. Includes reviewed predecessor hashes, versioned resume and a wrong checkpoint config tag even after updating the scratch ZIP checksum. |
| `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml` then `.venv/Scripts/python.exe tests/integration/replay_contract.py .local/reader-target/debug/wave1-replay-contract.exe` | Passed with `CARGO_TARGET_DIR=.local/reader-target`. Covers legacy, managed, damaged-archive and ordered-route replay. |
| `overnight.py start-config` with the named-route smoke above, then `overnight.py resume $run --trust-local-archive --checkpoint-ticks 8 --seconds 30 --steps 8` | Both completed at eight optimized segment ticks. Cumulative model ticks were eight and sixteen. The archived JSON hashes matched provenance. |
| `overnight.py start-config` with `managed_m9a` and `--course-file fixtures/courses/diagonal-jump.json` | Completed at eight optimized ticks with action 5, observation 4 and `m1_goal_distance_v4`. Resolved with the same smoke overrides, `task.fall_below_y=59` and `training.seconds=60`. |

The first smoke ran before the editable Python package installation had
completed and failed at package provenance lookup. The installed-package
runs above passed. The default named-route declaration produced SHA-256
`675afa4d6e6f572b66a1c3aa99d8fa5a1f8b636a876f73c071c71344c2c9a953`.

No graphical client or personal save was opened for verification. Native
execution was verified on Windows. Cross-platform runtime and canonical
byte equivalence remain unmeasured. Research runners with older archive
formats retain their existing interfaces. Each new versioned run uses the
opt-in managed launcher documented here.

The configuration and provenance infrastructure is ready for review.
Proceed with Milestone 2 after approving the experiment-to-component
mapping and the scientific settings for G0, G1, G2, A0 and A1.
