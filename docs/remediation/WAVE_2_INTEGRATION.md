# Wave 2 integration and headless verification

November 7, 2026 (America/Toronto). Review branch `integration/wave2`, based on
`6d8eba5d028614687b91b9f0400a9c7f8f6118d9` in the dedicated
`horizon-parkour-rl-wave2-integration` worktree. Automated verification is
for review. Graphical acceptance and milestone approval remain pending.

## Inventory and merge history

All four source tips had the exact Wave 1 base as merge-base and were clean
at entry. All other registered worktrees were clean. Each source history
is reachable through a two-parent merge. The five [audits](../audits),
[Wave 1 report](WAVE_1_INTEGRATION.md), and all four source reports are
preserved. The source reports describe branch-local results. The matrix
below is the combined verification. The original branch tips and worktree
HEADs and statuses match the entry inventory. This integration is local
and has not been merged into main or pushed.

| Source branch and report | Exact tip | Integration merge | Reviewed areas and reported tests |
| --- | --- | --- | --- |
| [`wave2/resume`](WAVE_2E_RESUME_PROVENANCE.md) | `03efeb5d25b121377a0b0c0c35b2b5e7b8564f56` | `ba9073d0cfd8472e6e734ab67e987414c659bedf` | Five commits. Checkpoint paths and byte snapshots, complete physics inputs, PPO restore, archive security and compatibility tests. Branch reported 45 archive, 67 PPO and 19 Python tests, and bounded trusted CLI resume. |
| [`wave2/learning`](WAVE_2F_M9B_CONTROLS_REWARDS.md) | `2724663b24223bddecc8ca8296ed48d353ce8dd1` | `d7a367e726f58078a6a0240778b8673b3583ec17` | Three commits. Rust/Python v6, observation and finite-horizon wrapper, ablation runner and deterministic tests. Branch reported 10 M9b tests, 19 Python tests and one-rollout smokes, with two exact historical source rejections on Wave 2F. |
| [`wave2/ux`](WAVE_2G_WORLD_HUD_UX.md) | `fbbc5f2c052e71fcf425a3a5cc27e0df364f542b` | `74d4ffc89df5d86f792b7c2d3a72b71618e324f7` | Four commits. Native overlays, save and controller ownership, HUD and launch recovery. Branch reported 43 archive and 30 native tests. Its Windows worker coverage used stand-ins. |
| [`wave2/retention`](WAVE_2H_RETENTION_STORAGE.md) | `11a8ab54157a1de8183459d404dcec32ebb940d3` | `ac3d81794d2d341b1e922cd547283602a67dd029` | Three commits. Replay budget, bounded readers and summaries, reconciliation and recovery. Branch reported 46 archive, six PPO recovery and 10 native reader tests. |

The first three merges were clean. Retention touched the same controller
launch path as resume, the same native live reader as world scoping, and
both M8c3 graphical fixtures. The auto-merged controller keeps authenticated
Windows readiness, explicit resume trust, frozen course hashes and the
retention policy for fresh and child runs. The native reader keeps the
verified save association before interpreting retention metadata. The
fixture conflicts preserve the save pointer and association, copy a
protected Best trace, and give the isolated fixture the old publisher's
matching config. The Windows fixture filters short source attempts by
actual retained files and keeps the current status labels.

Review found a merge-resolution error in `overnight_train.py`. The frozen
config advertised retention while training instantiated the old publisher.
The integration fix selects the managed publisher when the policy is
present, after freezing and validating physics. The complete-manifest
source map binds the retention implementation. The separate legacy source
key set remains exactly the historical set. The producer/reader regression
is committed at `e7ab806`. The overlay test portability fix is `b862da5`,
the historical gate regression is `c59722b`, and the worker fix and
regression are `94416a1`. The replay probe passes actual Python-published
bytes through
the production Rust discovery and replay modules. The detached regression
uses real PPO and the existing Windows readiness path, with probes at
rollout boundaries and a targeted optional-write failure.

## Historical evaluation and managed resume

The catalog, its protocol digests and evaluator are unchanged. The approved
`6d8eba5` source was extracted into integration-local scratch and imported
with the trusted Wave 1 extension and locked Python packages. All ten
original tests passed, including the exact metric reproduction for the
M6a2 step-131072 checkpoint and the distinctly named one-tick transfer.

The Wave 2 Rust/Python sources change six executable-input paths in that
protocol. The integration regression independently compares all other
protocol fields against the trusted catalog, then checks the exact mismatch
and asserts that the loader is untouched for both original and labeled
transfer requests. Historical success is a baseline result. The integrated
source rejects these requests by design. No new cross-source transfer
protocol was introduced. The synthetic new-protocol checks still exercise
same-shaped semantics, digest and exact native binary binding.

Baseline reproduction used `git archive 6d8eba5 --output=.local/wave2/baseline/source.tar`,
`$py -m tarfile -e .local/wave2/baseline/source.tar .local/wave2/baseline`,
then copied the Wave 1 extension into that extraction. From the extracted
root, `PYTHONPATH` pointed at its `python` directory and `PARKOUR_EXPORTER`
pointed at the Wave 1 benchmark binary. The test copies trusted checkpoints
to disposable directories.

Managed resume is separate. It requires explicit local-archive trust and
checks the source checkpoint journal, sidecars and frozen bytes. The
verified ZIP snapshot reaches SB3 only after metadata and effective physics
agreement. The restored model is checked for policy, PPO and Adam settings
before evaluation. The full-manifest source and native-binary gates also
apply to earlier managed archives. Wave 1 managed checkpoints belong to
their approved source and binary environment even when the caller
explicitly permits partial physics provenance. A child resumes learned
weights and optimizer state with new episode and RNG streams.

## Combined replay and world behavior

The retention policy keeps a 32-episode rolling window, independently pinned
Best/Latest heads, four selected successes and up to 256 evaluation
representatives. Its ceilings are 295 traces, 338 replay-related files and
311,050,240 logical bytes. The 512 MiB reserve with 2 MiB admission headroom
gates optional writes. The required physics snapshot is loaded into owned
tables and removed before replay publication. The reserve is a free-space
check on the destination volume and gives no guarantee under real sustained
volume exhaustion. Required checkpoints, metrics and journals have
independent lifetimes.

The native cross-language probe used distinct diagonal-jump and flat-platform
courses. A run with no save association stayed separate. Switching to the
other save with a high cursor reset discovery to that save's episode 2.
Reopening the first save selected its own pinned Best. The 2,000-attempt
managed run retired episode 1968, retained episode 1 for Best, and read
episode 2000 for Latest. Swarm issued seven reads from cursor 1, skipped 1,992
retired, coalesced or intentionally absent references and reported no damage.
After removing an advertised manifest and corrupting another trace, it still
reached episode 2000, skipped 1,994 and reported the checksum failure. The
legacy producer also passed its 32-attempt case. The frozen v4 archive opened
through the native reader, reached success at tick 38, and sought back to
tick zero. Replay boundaries and geometry checks are exercised by the probe
and the staged native suite. A reader holding already-loaded frames can
finish them across retirement. An older poll that has yet to open a retired
file can report it missing and continue on the next poll.

## M9b contract

Managed custom training keeps M9a, with action v5, observation v4 and reward
`m1_goal_distance_v4`. Experimental M9b is opt-in. Action v6 has heads
`[3,3,2,2,2,7]`. Observation v5 has 434 native float32 channels and 439
after the goal wrapper. The four-tick held-press buffer, expiry/release,
masked slots, reset, native jump timing and requested/native mode state are
covered by the Rust/Python witnesses. The frozen 38-tick witness and raised,
winding and low-ceiling courses exercise trajectory feasibility. Native
completion and proximity are reported separately. M9b's finite scored
deadline returns a terminal learner boundary, while the explicit bootstrap
arm and historical wrappers preserve continuation targets. The fixed-critic
probe yielded a −0.2 deadline target for M9b and +1.79 for the bootstrap arm.
Native success at the cap kept the +10 target. The standalone
runner uses the same v6 replay decoder as the offline viewer. Managed
archive readers reject unsupported v6, and the managed CLI does not offer
that profile. These bounded and deterministic results measure pipeline
behavior and feasibility. Comparative PPO learning remains unmeasured.

## Verification matrix

Commands run from the integration root unless specified. Logs and
disposable outputs are under `.local/wave2`. The Windows venv, targets,
staged Horizon and temporary files are private to this worktree. Some
dependency build outputs were copied as cache seeds. The integrated
extension was built from the integrated Rust sources.

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:TEMP = "$PWD/.local/wave2/tmp"
$env:TMP = $env:TEMP
$env:PYTHONPATH = "$PWD/python"
$env:VIRTUAL_ENV = "$PWD/.venv"
$env:PYO3_PYTHON = "$PWD/.venv/Scripts/python.exe"
$env:UV_CACHE_DIR = "$PWD/.local/wave2/uv-cache"
$env:PARKOUR_EXPORTER = "$PWD/target/debug/parkour-benchmark.exe"
$env:M9B_ARCHIVED_TRACE = (Get-ChildItem `
  ../horizon-parkour-rl/artifacts/m9a/comparison/reward-only/20261107 `
  -Recurse -Filter eval-000000065536-greedy-00.json | Select-Object -First 1).FullName
$py = $env:PYO3_PYTHON
$bash = 'C:/Program Files/Git/bin/bash.exe'
```

Shell setup and both shell verifiers used the Wave 1 MSVC probe adapter
copied to `.local/wave2/msvc-cc` and assigned to `CC`. Cargo used
`CC_x86_64_pc_windows_msvc=(Get-Command cl.exe).Source` and
`CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=(Get-Command link.exe).Source`.
Clear the probe adapter from `CC` after the shell runs.

| Command or check | Classification and result |
| --- | --- |
| `../resources/python/cpython-3.12.14-windows-x86_64-none/python.exe -m venv --without-pip .venv`, then `uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14` | PASS. 27 locked packages. |
| `& $bash scripts/setup.sh` and `& $bash scripts/verify.sh` | PASS. Compiler/link probe, base format, build, strict Clippy, 34 tests and tooling paths. |
| `& $bash scripts/verify.sh --horizon` | PASS. Integrated Rust format, build, strict Clippy, 71 tests and tooling. One opt-in throughput test ignored. |
| `& $py -m maturin develop --uv --release --locked` | PASS. Rebuilt and installed the Windows CPython 3.12 extension. |
| `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark` | PASS. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` and `cargo test --locked --features python --lib python::tests` | PASS. Strict Clippy and one real native fault-prefix test. |
| `cargo test --locked --features viewer --bin replay-viewer` and `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` | PASS. Eight offline viewer tests and strict Clippy. |
| Native staged `m8`, `replay::tests`, `motion::tests` and `sprint::tests` commands below | PASS. 31 mod tests, one standalone replay-schema test in the overlay, 50 movement and one sprint test. |
| `rustfmt --edition 2024 --config skip_children=true --check <native/parkour-ai/*.rs>`, `& $bash -n scripts/native-client.sh`, `& $py -m compileall -q scripts tests` | PASS. 22 staged overlay and fixture files also matched byte for byte. |
| `& $py -m unittest discover -s tests/archive -v` | PASS. 64 tests including Windows worker lifecycle, world-scoped stand-ins, resource and resume archive checks, and recovery and retention. |
| `& $py -m unittest discover -s tests/python -v` | PASS. 19 tests. Existing Gymnasium render/close subchecks were disabled. |
| `& $py -m unittest discover -s tests/ppo -v` | PASS. 80 tests completed, including ten M9b witnesses, six Windows persistence/recovery cases and the two expected historical catalog rejections. |
| `& $py -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v` in the scratch `6d8eba5` extraction | PASS. All ten original tests. |
| Same historical suite under the integrated source | PASS for eight compatibility checks. EXPECTED REJECTION for original and labeled-transfer catalog requests, both before deserialization. |
| `cargo build --locked --offline --manifest-path tests/integration/replay-reader/Cargo.toml` with private `CARGO_TARGET_DIR=.local/wave2/reader-target`, then `& $py tests/integration/replay_contract.py .local/wave2/reader-target/debug/wave1-replay-contract.exe` | PASS. Actual legacy and managed publisher/reader, world routing, geometry and 2,000-attempt retention. |
| Reader `cargo clippy --locked --offline --manifest-path tests/integration/replay-reader/Cargo.toml -- -D warnings -A clippy::manual_range_patterns` | FAIL. Wave 2G source imported by the probe raises `large_enum_variant` and `too_many_arguments`. |
| Same reader Clippy command with `-A clippy::large_enum_variant -A clippy::too_many_arguments` added | PASS. The allowances are limited to the standalone probe invocation. |
| Reader `archived COURSE TRACE` using the trusted reward-only M9a comparison archive | PASS. Actual v4 trace parsed, replayed and rewound through the native reader. |
| `& $py scripts/m9b-ablation.py --profile m9b --seed 20261107 --ticks 2048 --samples 2 --output .local/wave2/m9b-final`, then reader `experimental .local/wave2/m9b-final/course.json .local/wave2/m9b-final/greedy-replay.json` | PASS. 2,048 optimized ticks and 32 Adam steps. Two sampled and one greedy fall. Standalone v6 replay decoded. EXPECTED REJECTION by the managed replay reader. |
| `& $py tests/integration/wave1_worker.py .local/wave2/worker-rebuilt` | PASS. Detached start, two optimized rollouts, world-scoped cooperative stop, optional fault survival, exact policy and Adam resume, third rollout and archive reconciliation. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | PASS. 1,140 cases, 200 stored witnesses and their perturbation sample. |
| Frozen files, archive checks and original worktree status | PASS. 39,576 original historical and benchmark file SHA-256 values and file set match the Wave 1 capture. Tracked frozen benchmark, fixtures, experiments, evidence and audit reports match the integration base. The pinned Horizon checkout is clean. |
| `& $py -m unittest discover -s tests/ppo -p test_resume.py -v` | PASS. 14 focused resume regressions. Incompatible PPO/Adam, checkpoint identity, changed physics and unsupported experimental reward cases are rejected. |
| `& $py scripts/overnight.py start --root .local/wave2/experimental-managed-refused --custom-profile m9b` | EXPECTED REJECTION. Exit 2 before run allocation. |
| Initial staged `m8` test build | FAIL, corrected. The shared v6 test referenced a flat-platform fixture outside the overlay. The test now carries its minimal geometry and passed in both build layouts. |
| Concurrent repeat of `maturin develop` while running Python verification | FAIL, corrected. Windows denied replacement of the loaded extension with error 32. Installation passed after the Python readers exited. |
| Minecraft/Horizon graphical client, desktop and input acceptance | NOT RUN. Desktop restriction. |
| Full Windows setup/build/verification wrappers, cold resource preparation, and full upstream Horizon suite | NOT RUN. Isolated headless constituent checks above are the verification scope. |
| Real volume exhaustion, power loss, sleep/logoff, live frame pacing, multi-hour endurance, optional throughput, and multi-seed M9b learning | NOT RUN. |

The staged overlay was created from a Git archive of Horizon
`41f822b659789780f58d32c63ddfb6887ea1b8bf` by a scratch copy of
`scripts/stage-windows.py` with `ROOT` set to the integration root and
`WORK=ROOT / ".local/wave2/stg"`. Both overlay patches were applied.
The native correctness profile uses lower optimization for the client
library and renderer, with no performance conclusion.

```powershell
$manifest = '.local/wave2/stg/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml'
$env:HORIZON_TEST_RESOURCES = $env:HORIZON_RESOURCES
$env:CARGO_BUILD_JOBS = '2'
$native = @('--locked', '--profile', 'fast', '--manifest-path', $manifest,
  '--target-dir', "$PWD/.local/wave2/native-target", '--no-default-features',
  '--features', 'serde_json/float_roundtrip',
  '--config', 'profile.fast.package.horizon-client-render.opt-level=0',
  '--config', 'profile.fast.package.horizon-client-lib.opt-level=0')
cargo test @native -p horizon-client --bin horizon-client m8 -- --test-threads=1
cargo test @native -p horizon-client --bin horizon-client replay::tests -- --test-threads=1
cargo test @native -p horizon-client-lib --lib motion::tests -- --test-threads=1
cargo test @native -p horizon-client-lib --lib sprint::tests -- --test-threads=1
```

## Detached Windows PPO and rebuilt identities

The final worker ran from clean commit `94416a12d013103220562132d3a8d88af803e2d1`.
The authenticated ready PID **42724** matched the retained process handle
and launch nonce. The OS image was the base CPython 3.12.14 executable with
flags `0x01000208`. The child used the private venv and reported zero console
processes and a zero console-window handle. The controller had exited before
optimization. A duplicate launch and a stop from the foreign save were
rejected. Reopening the same save retained its association and allowed the
owning save to stop the worker.

| Phase | Run ID (UTC filename) | Checkpoint and optimizer evidence |
| --- | --- | --- |
| Fresh and stopped | `run-20261108T035905.247467Z-6qy9gf11` | 2,048 then 4,096 optimized ticks, Adam steps 32 then 64. Exit 0, locks released. Final ZIP SHA-256 `d427c0da579de6dcc00d5e2273bb048d651d3bf2b8c1a0d65d10688978663ca6`. |
| Trusted CLI resume | `run-20261108T035928.435308Z-3ef6hqv4` | Initial checkpoint inherited 4,096 model ticks and exactly equal policy tensors and optimizer state. It completed 2,048 additional ticks, reaching 6,144 model ticks and Adam step 96. Final ZIP SHA-256 `942164a0dd7b4d064c78b83e82c2bab2ed8dc346a575acfbb86be3b18a1b8569`. |

Both runs used the same 99-file effective physics manifest. The fresh
snapshot directory was already gone at the first rollout gate. At that
gate the rolling cutoff was episode 96. Best 53 and Latest 128 remained
valid, while unpinned episode 96's manifest and trace had been removed.
The worker hit WinError 1175 three times for the next eligible Latest
replacement at applied tick 2,176. The optional feed disabled itself,
preserved both verified heads and allowed PPO to reach tick 4,096.
The detached stop completed with zero discarded ticks. The no-trust
resume attempt exited 1 before allocating a child.

Reconciliation verified both heads and both journaled checkpoints in each
run and identified one unpromoted orphan manifest from the injected parent
write. Reports and `parkour-runs.json` represented the stopped parent and
completed child. The index included one archived evaluation snapshot for
the parent, where the fault disabled final capture, and two for the child.
The separate fault suite verified `failed / required_persistence` on
required checkpoint replacement failure and `failed / worker_failure` on
required state or update-journal failure. It also exercised interruption
at checkpoint save and journal boundaries. Raw output is in
`.local/wave2/worker-rebuilt/result.json` and `.local/wave2/logs`.

| Artifact | SHA-256 |
| --- | --- |
| Integrated `python/horizon_parkour/_native.cp312-win_amd64.pyd` | `faa12c45879f3051c0c5adda834ce1d5ff3d8c4d628bc4cc95e0a9c4e80fe209` |
| Trusted baseline extension, used only with approved historical source | `176536e6690e556d80a3466bb2a98cd9886670c90d1d4803ff9d98618fe994df` |
| `target/debug/parkour-benchmark.exe` | `25270425385c4b4a106a93c3e9970134ac30d00a921c39abb57e35aa74018927` |
| `target/debug/examples/python-oracle.exe` | `1385532d8b4f7970077c3dbef72586eb4cfdff268fdaa4040b0514b34c916bfe` |
| Staged native test executable `horizon_client-8e36983da5554540.exe` | `2a61a85b862b65eeedfa483e06a84fde3428e4bae9b8d20b8ce7ae906bf9aee7` |
| Standalone native replay probe `wave1-replay-contract.exe` | `ade22e47fd5d22367493c6d44b3a6d5a69d5998b1210f0919c94a1eddf71db35` |

## Findings and training decision

| Disposition | Audit findings and remaining boundary |
| --- | --- |
| Closed in tested scope | A01-01/A03-01 checkpoint trust and selection, A01-02/A03-02 effective headless physics inputs, A03-03 actual PPO/Adam restore, A03-04 historical evaluation identity. Wave 1 optional error recovery, Windows readiness/lock ownership and bounded Swarm remain verified. |
| Headless coverage, graphical acceptance pending | A04-02 world association and stop ownership, A04-03 HUD/toast bounds, A04-04 harness lifecycle and artifact verdicts, A04-06 explicit profile and metrics, A04-07 launcher recovery, A04-08 authoring feedback. No client frame or input behavior was measured. |
| Partially addressed | A05-02/A05-06/A03-09 bounded optional replay storage, bounded report/index memory and artifact reconciliation. Checkpoints and required journals can grow, full scans are linear, I/O remains synchronous, and persistence spans independent files. A05-07 torn journal tails are handled. A05-09 cooperative phase and long-tail stop latency remain unqualified. |
| Experimental coverage only | A02-01 through A02-05 and A03-07 have M9b controls, observations and horizon regressions. M9a keeps its original semantics. Deterministic completion has no bearing on relative PPO learning. |
| Open | A01-07/A02-07 default-profile scientific validation, A03-05 managed accounting on native partial failure, broader A01-05/A03-06 live or archive semantic identity across same-course data, A03-08 independent evaluation selection and scope, A05-08 throughput scaling, and endurance or real NTFS exhaustion. Wave 1's platform and tooling follow-ups remain outside this integration. |

The headless checks support short supervised M9a training in a disposable
run. Graphical acceptance is still required for the in-game workflow.
Longer unattended training requires staged supervised endurance with
required-storage growth, stop latency, restart and archive recovery
measured under realistic contention. Before changing the M9a default,
complete the preregistered paired fixed-final M9b comparison and replication
on held-out layouts, then obtain separate approval for the managed schema,
resume and replay support and the default decision.
