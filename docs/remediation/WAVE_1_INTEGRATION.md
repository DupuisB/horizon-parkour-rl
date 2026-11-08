# Wave 1 integration and verification

Date: November 7, 2026 (America/Toronto). Automated integration evidence is for
user review; milestone acceptance remains pending. Scope is integration and
verification of four existing fixes, with narrowly scoped integration regressions.
No Wave 2 implementation, client launch, desktop control or overnight training.

## Revisions and repository inventory

At entry the clean Windows `main` was already
`253e3796dcb3337d3814196fbaf81f62adf9b2c0`. The earlier chat **Merge all branches
into main** had merged and published all four fixes and Audit 5. This reviewed
development HEAD contains Audit 4 and the authoritative `codex/native-windows`
tip, so it is the integration base. Repeating the cherry-picks would duplicate
changes: `integration/wave1` inherits these explicit merges and source histories.
This task did not merge into or push `main` or `codex/native-windows`.

| Component | Exact source commit | Existing integration merge |
| --- | --- | --- |
| Audit 4 | `dbf06924de662bf086ae2b59318b8dcb925ecb41` | Ancestor of development HEAD |
| Audit 5, report only | `54e4b03eb464017cbce9e7427d19132df7d9f46a` | `d607aa05183fb2b6fa81859c1aea22e9173d5a36` |
| Historical evaluation | `9652e4b64183d0f0460b58eec1996ed7025c7d2b` | `ff76b9fc091d96a05a9173824c7dc430003146d7` |
| Windows worker | `4b76dcb0d7af7b13be2a70c0042da20891f48e10` | `a05ad42b9c8ed8f4ec5333a68aca670b6546bd8c` |
| Replay publication | `473df08e9df1912c03453d8ef3bde31a92657671` | `9e01b0a4f2d1c3dd04308730d682799ee070fde4` |
| Swarm bounds | `480f3c277191cc0f94bf4d0d2534462c12bf2a0f` | `253e3796dcb3337d3814196fbaf81f62adf9b2c0` |

New integration regression commit: `b62f66fcd8cf57a1858d50ad680c38bf0e4154b2`.
The report's own containing commit is resolved by
`git log -1 --format=%H -- docs/remediation/WAVE_1_INTEGRATION.md` and supplied in
the final handoff. A commit cannot embed its own hash.

All original worktrees were clean, with no uncommitted implementation to recover.
No expected fix was missing. `fix/replay-publication` does not exist: replay work
is on `codex/r1a-replay-recovery`. `codex/native-windows` remains at
`a5f8f8b6e0460bfcc5255b9085380a74e4b002b7` (its final commit changes only README).
Every original branch and worktree was preserved.

Paths below are relative to `C:/Users/benyo/Documents/MinecraftAI/`, except the
explicit Codex path. All listed branches, including the branch without a worktree,
were examined with `git branch -avv`, `git worktree list --porcelain`, ancestry,
commit diffs and status checks.

| Worktree | Branch / initial revision |
| --- | --- |
| `horizon-parkour-rl` | `main`, `253e379` |
| `horizon-parkour-rl-audit5` | `audit/05-performance`, `54e4b03` |
| `horizon-parkour-rl-fix-evaluation` | `fix/evaluation-integrity`, `9652e4b` |
| `horizon-parkour-rl-fix-worker` | `fix/windows-worker`, `4b76dcb` |
| `horizon-parkour-rl-r1a` | `codex/r1a-replay-recovery`, `473df08` |
| `horizon-parkour-rl-fix-swarm` | `fix/swarm-bounds`, `480f3c2` |
| New `horizon-parkour-rl-wave1` | `integration/wave1`, base `253e379` |
| New `C:/Users/benyo/.codex/worktrees/wave1/horizon-parkour-rl` | Detached `253e379`; unused and clean |

The managed worktree request remained pending, so CLI fallback created the requested
location with `git worktree add -b integration/wave1
C:/Users/benyo/Documents/MinecraftAI/horizon-parkour-rl-wave1 253e3796dcb3337d3814196fbaf81f62adf9b2c0`.
The managed request subsequently completed. Both new worktrees remain; none was
deleted. All verification uses the named Windows integration worktree, never the
original WSL checkout or the unused managed checkout.

## Review, merge resolutions and combined behavior

Read `AGENTS.md`, milestone/architecture guidance, all five audit reports, all four
remediation reports and the four agents' final completion messages. Inspected each
source commit's changes, tests, catalog and documentation, ancestry and existing
merge resolutions. At the integration base every nonshared contributed file
matched its source-commit blob. Shared files were `scripts/overnight.py`,
`docs/DECISIONS.md` and `docs/MILESTONES.md` only.

`git show --remerge-diff 9e01b0a` confirms the two documentation conflicts were
resolved by retaining both R1a and R2a entries. There were no implementation
conflicts. The shared `overnight.py` retains both authenticated detached startup
and the worker persistence-error field. No new merge conflicts arose here.

| Fix | Behavior verified on the combination | Limits retained |
| --- | --- | --- |
| Replay | Bounded recovery including error 1175; exact immutable trace/manifest retries; old valid heads; persistent error diagnostics; optimization continues. Partial 1176/1177 and real shared-reader cases pass. | Exhaustion disables optional recording for the run. Heads commit independently. Publication remains synchronous; kernel I/O latency is unbounded. Failed 1177 restoration may retain the old head only in its reported backup. |
| Worker | Base interpreter gets `0x01000208` and correct venv; authenticated ready PID/token; lifetime locks; observer contention retries; duplicate rejection; controller/job-exit survival; crash detection/restart. | Internal CPython 3.12 environment-selection mechanism requires revalidation on upgrades. Restrictive jobs reject breakaway. Ready means locks owned, before Torch/resource initialization. |
| Swarm | At most 8 references/poll, 1 MiB/trace, 16 queued, 8 visible; 16 MiB source accounting and 16,384 frames retained; 8 validations/65,536 block reads per adoption. Bad records advance the examined cursor; geometry remains strict. | Sampling deliberately drops older backlog. Source accounting is not process RSS. Including the one worker gives 24 MiB source accounting/25,992 frames, plus bounded parse/geometry storage. GPU/frame and I/O latency remain unqualified. |
| Evaluation | Original config, canonical geometry, horizon, semantic schema/source, recorded inputs, digest and step must match before deserialization. Named transfer is separate. Unchanged trusted metrics reproduce. | Catalog covers 21 M6a checkpoints/5 protocols. Legacy permits a trusted native build of approved source without historical binary identity; new records bind the exact native binary. Managed resume and hostile SB3 archive trust are separate. |

Launch/stop ownership and replay recovery coexist in the real PPO test. Publication
runs on the worker thread; cooperative shutdown follows the current call rather
than racing a second publisher thread. Disabled optional recording does not stop
final checkpoint, evaluation or report publication. Required checkpoint failure
exits 1 with `failed / required_persistence`. Required state/update-journal failures
exit 1 with `failed / worker_failure`, never optional replay disablement. The latter
classification is generic. If the failure heartbeat itself cannot be written,
prior state plus the released lock remains the recovery signal; sustained total
storage failure and crash reconciliation are not qualified.

The Python v5 producer's bytes pass the actual Rust guarded-file/replay reader.
Best/Latest coalescing, historical playback, geometry edits and chunk behavior are
covered by native tests. Custom-course training uses unchanged M9a action v5,
observation v4/reward v4, eight slots and 256-step rollouts. Rust/Python transport
and legacy schemas pass. Reviewed Windows common/setup/build/verifier, training
wrapper and graphical launcher contracts; these scripts are unchanged. Full setup
writes shared parent launchers, and the graphical launcher opens the game, so
those wrappers were not executed. Applicable headless constituent checks were run.

## Files changed

Inherited implementation: `scripts/{best_recording,overnight,overnight_report,
overnight_train,process_lock,safe_files,train-ppo}.py`, native
`{best_files,best_loop,replay_geometry}.rs`, the historical compatibility catalog,
the agents' tests/reports and milestone/decision entries. Exact source lists:
`git show --stat <source-commit>`. Audit 5 contributes only its report. All five
audit reports are retained unchanged.

New integration work changes only:

- `tests/integration/README.md`: standalone reproduction instructions.
- `tests/integration/wave1_worker.py`, `wave1_worker_fixture.py`: real detached
  controller/PPO chain, process diagnostics, fault injection and bounded phase gates.
- `tests/integration/replay_contract.py`, `replay-reader/{Cargo.toml,Cargo.lock,
  src/main.rs}`: production Python producer to production Rust reader. The isolated
  test crate adds no application runtime dependencies.
- `tests/ppo/test_replay_recovery.py`: required state and journal failure cases.
- `docs/MILESTONES.md`, this report: review status and integration evidence.

This task changes no production implementation, physics, schema/default, launcher,
frozen benchmark, historical archive or original agent worktree.

## Verification and reproduction

Native Windows, Rust 1.99.1, CPython 3.12.14, NumPy 2.4.2, Gymnasium 1.2.3,
SB3 2.7.1, Torch 2.9.1+cpu. Logs: `.local/wave1/logs/`; worker artifacts/results:
`.local/wave1/e2e-*`. These ignored outputs remain locally available but are not
durable Git evidence or historical experiments.

Common environment, from the integration root:

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:TEMP = "$PWD/.local/wave1/tmp"
$env:TMP = $env:TEMP
$env:PYTHONPATH = "$PWD/python"
$env:PYO3_PYTHON = "$PWD/.venv/Scripts/python.exe"
$env:PARKOUR_EXPORTER = "$PWD/target/debug/parkour-benchmark.exe"
# windows-common sets ../resources/26.3, test threads=1, build jobs=4,
# and disables telemetry/Discord.
```

Shell verification uses the installed Git Bash explicitly. After creating the
private adapter described below, the final commands were:

```powershell
$env:CC = "$PWD/.local/wave1/msvc-cc"
$env:CC_x86_64_pc_windows_msvc = (Get-Command cl.exe).Source
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = (Get-Command link.exe).Source
& 'C:/Program Files/Git/bin/bash.exe' scripts/setup.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh --horizon
```

Other native commands run without the probe adapter in `CC`.

The venv and all outputs are private. Build caches were copied with
`robocopy /E /MT:4 /NFL /NDL /NJH /NJS /NP` from original `target` to integration
`target`, and its native target to `.local/wave1/native-target`. No shared writable
targets or hard-linked output trees. The existing unchanged extension/package
metadata were copied for preflight, then Maturin rebuilt the integration extension.
Python suites and the combined worker were rerun on that rebuild. These are seeded
incremental builds, not a cold installation claim.

| Command / check | Result |
| --- | --- |
| `../resources/python/cpython-3.12.14-windows-x86_64-none/python.exe -m venv --without-pip .venv`; `uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14` | PASS; 27 locked packages installed. |
| Git for Windows Bash: `scripts/setup.sh`, then `scripts/verify.sh` with MSVC adapter | PASS; setup C/link probe, metadata, format, check, Clippy, 33 base tests, tooling failures. |
| Bash `scripts/verify.sh --horizon` | PASS; setup, metadata, format, all-target check, Clippy, 70 correctness tests, one opt-in throughput skip, tooling failure paths. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` | PASS. |
| `cargo test --locked --features horizon` | PASS; 70 tests, one opt-in throughput test ignored. |
| `cargo test --locked --features python --lib python::tests` | PASS; one real native fault-prefix test. |
| `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark` | PASS. |
| `.venv/Scripts/python.exe -m maturin develop --uv --release --locked`, `VIRTUAL_ENV=<repo>/.venv` | PASS; native extension rebuilt and installed. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | PASS; 35, including nine Windows lifecycle tests, observer race, spoofed ready, jobs, crash/restart and repeated stop. |
| Same command with `-s tests/python` | PASS; 19. Gymnasium render/close subchecks intentionally disabled. |
| Same command with `-s tests/ppo` | PASS; 54, no failed/skipped tests, on regression commit `b62f66f`; exact historical inference and rejection gates included. |
| Same command with `-s tests/ppo -p test_replay_recovery.py` | PASS; four bounded real worker cases: optional 1175, required checkpoint, required state, required journal. |
| `cargo test --locked --features viewer --bin replay-viewer`; corresponding `cargo clippy ... --tests -- -D warnings` | PASS; eight offline viewer tests and strict Clippy, no window launched. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | PASS; 1,140 cases, 200 stored witnesses and perturbations; no classification search regeneration. |
| Native `m8` command below | PASS; 25 tests, including 10,000-attempt stress, missing/corrupt records, byte/frame/queue/display/geometry-work bounds, stale poll release, Best/Latest and legacy replay. |
| Native upstream movement/sprint commands below | PASS; 50 movement and one sprint test, no failures/ignores; 2,033/2,082 unrelated tests filtered out respectively. |
| `rustfmt --edition 2024 --config skip_children=true --check <native/parkour-ai/*.rs>` and probe `src/main.rs` | PASS. |
| Private reader target: `cargo build --locked --offline --manifest-path tests/integration/replay-reader/Cargo.toml` | PASS. |
| `.venv/Scripts/python.exe tests/integration/replay_contract.py .local/wave1/reader-target/debug/wave1-replay-contract.exe` | PASS; Best=1, Latest=32, Swarm=[25,27,29,30,31,32]; 8 references, 25 skips, no repeated failed range, strict geometry. |
| Reader Clippy with `-- -D warnings -A clippy::manual_range_patterns` | PASS with one documented pre-existing imported-source lint suppressed. |
| `.venv/Scripts/python.exe tests/integration/wave1_worker.py .local/wave1/e2e-committed` | PASS; production detached PPO chain, two optimized rollouts, injected optional failure, valid heads/checkpoint and clean stop. |
| Preservation checks below; `git diff --check` | PASS. |
| Minecraft/Horizon client, desktop automation, graphical and physical-input acceptance | **NOT RUN**, prohibited. |
| Overnight/endurance, GPU/input latency, sleep/logoff/shutdown, volume-quota exhaustion, power-loss recovery | **NOT RUN**. |
| Full setup/aggregate Windows verifier/client-launch wrappers | **NOT RUN** as wrappers; isolated headless constituent checks above ran. |

Native staging used a scratch copy of `scripts/stage-windows.py`, changing only
`ROOT` to this integration root and `WORK` to
`C:/Users/benyo/Documents/MinecraftAI/hpw1`. It extracted `git archive` of the exact
pin and applied the existing overlay. The shorter path avoids the known staging
path-depth problem without changing the production stager or reference checkout.
All 21 staged overlay files match the integration source byte for byte. The newly
built native test executable SHA-256 is
`89a41545d4a800237ac210b999cc4c8551ea0a6388b837d650cc1d8ed19b9271`.
With build jobs=2 and `HORIZON_TEST_RESOURCES=$env:HORIZON_RESOURCES`:

```powershell
$manifest = '../hpw1/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml'
$target = '.local/wave1/native-target'
cargo test --locked --profile fast --manifest-path $manifest --target-dir $target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip m8 -- --test-threads=1
cargo test --locked --profile fast --manifest-path $manifest --target-dir $target -p horizon-client-lib --lib --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0 motion::tests -- --test-threads=1
cargo test --locked --profile fast --manifest-path $manifest --target-dir $target -p horizon-client-lib --lib --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0 sprint::tests -- --test-threads=1
```

The initial upstream movement build used ordinary `fast` optimization, but was
stopped during the test-support renderer compilation; no upstream tests had run
and the chained sprint command had not started. Only that owned Cargo/compiler
pair was stopped. The final two commands above disable optimization for the two
large client packages to avoid another release-cost build for correctness checks.
The completed 25-test native mod suite used ordinary optimized `fast`. No timing
or performance conclusion is drawn from the upstream correctness-test build.

Original agent reports are separate historical claims, not extra current passes:
R1a reported 26 archive/19 interface/42 PPO/33 Rust plus frozen checks, with Unix
verify missing `cc`. R1b reported 25 archive/33 Rust; setup/verify lacked `cc` and
lifecycle training bodies were stand-ins. R4a reported 33 base/25 native/19 logic
tests after compiler/linker corrections. R2a reported 50 PPO/10 focused historical
tests and passing WSL setup/base verify. Their completion messages and reports
agree on these limits. This task supplies the combined real-PPO test.

### Failed invocations and corrections

- Initial combined fixture imported Torch before ready and exceeded the handoff
  deadline. Production canceled its child. Fixture instrumentation now runs after
  production readiness; no production deadline was enlarged. Subsequent runs pass.
- Initial synthetic v5 fixture used integer crouch `0`; production validation
  correctly rejected it. Contract boolean `false` passes both languages.
- Initial Maturin command lacked pip in the uv venv. `develop --uv` succeeds.
- Strict standalone reader Clippy reports unchanged `replay_files.rs:218`
  (`2 | 3 | 4`). A command-line allowance preserves production source and historical
  bindings. Project and viewer Clippy pass with warnings denied.
- Initial shell Horizon verify passed the three-argument setup adapter into
  Cargo's C dependencies, producing OS error 193. Final setup keeps
  `CC=<repo>/.local/wave1/msvc-cc` for the probe, with
  `CC_x86_64_pc_windows_msvc=(Get-Command cl.exe).Source` and
  `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=(Get-Command link.exe).Source`
  for native builds. The complete corrected shell verifier passes.

The ignored `msvc-cc` adapter is copied from R4a: for `input -o output` it invokes
`MSYS_NO_PATHCONV=1 cl.exe /nologo`, converts paths with `cygpath -w`, and sets
explicit `/Fo` and `/Fe`. It is for the shell setup probe only. No production
failure is intentionally hidden by these harness/tooling corrections.

## Bounded detached-worker result

Final run on committed regression code:
`.local/wave1/e2e-committed/result.json`, run
`run-20261108T022107.307321Z-3ny_xcpj`, actual worker PID **3120**. Provenance
records clean commit `b62f66fcd8cf57a1858d50ad680c38bf0e4154b2`, course SHA-256
`8d4e8ed7a018ee12da004d4d2ec926ad6d8f0db5e37275ad890fb95b8e377ff0`, and rebuilt
native SHA-256 `176536e6690e556d80a3466bb2a98cd9886670c90d1d4803ff9d98618fe994df`.
Actual process image was queried through
the retained OS handle and matched the base CPython 3.12.14 executable. The worker
reported the correct private venv, console-process count **0** and console-window
handle **0**. Ready PID and random token matched the launch command/handle. The
controller and its venv launcher had exited before the first rollout; a new
controller rejected a duplicate without allocating another run.

The unchanged eight-slot/256-step M9a custom-course worker optimized **2,048**
ticks, then at applied tick **2,080** encountered three injected WinError **1175**
calls at the optional `latest-attempt.json` replacement boundary. Recording became
disabled with a visible diagnostic. Optimization continued to **4,096** ticks;
Adam steps advanced **32 -> 64**. Best episode **22** and Latest episode **27**
remained byte-for-byte the pre-fault heads, with valid trace hashes and immutable
manifests. Cooperative stop finished with `stopped / stop requested`, process
exit **0**, and released worker/active locks. No temp publication files remained.

The final checkpoint has 4,096 model/applied/optimized ticks and SHA-256
`c05ecf712cb49e31a782eea6d1ea9b1e387b58e8a21b814eb946be79f7d35623`.
Digest agrees with state and checkpoint journal; ZIP CRCs pass; SB3 reload restores
4,096 ticks and nonempty Adam state. Journals are complete newline-terminated JSON:
2 checkpoints, 2 updates, 2 evaluations, 6 evaluation episodes, 66 training episodes,
11 replay-role rows and 3 injected-fault rows. HTML report exists. Durable training
elapsed time was 13.344 s, excluding imports and final process/report cleanup.
Configured ceiling: 60 seconds/6,144 ticks; observation gates have 20-second limits.

The real optional-error test additionally fails at tick 272 and continues to 4,096;
required checkpoint failure instead returns 1 with `required_persistence` after
2,048 optimized ticks and does not advertise a successful final save. Added state
and journal faults are fatal `worker_failure`, with optional diagnostics healthy.
Error injection establishes the mitigation, not the cause of the original
spontaneous 1175. No graphical close event or endurance result is implied.

## Source and data integrity

Ancestry checks pass for every source fix and Audit 5. SHA-256 before/after inventory
covers **39,576** files in the original Windows checkout's `experiments/`,
`artifacts/`, and `benchmark/`, including ignored archives/checkpoints. All hashes
and the complete file set match; other inventoried worktree HEAD/status values
match. Inventory and verification script remain in `.local/wave1/`.

Commands and additional read-only checks actually executed:

```text
git merge-base --is-ancestor <each-source-commit> HEAD
git diff --exit-code dc8548a42f7a8d50fb217dc6235daf78edc0379f -- benchmark/m5b2-v1
git -C ../horizon rev-parse HEAD
git -C ../horizon status --porcelain=v1 --untracked-files=all
git -C ../horizon diff --exit-code 41f822b659789780f58d32c63ddfb6887ea1b8bf --
.venv/Scripts/python.exe .local/wave1/verify-integrity.py
wsl -d FedoraLinux-44 -- git -C /home/ben/experiments/horizon rev-parse HEAD
wsl -d FedoraLinux-44 -- git -C /home/ben/experiments/horizon status --porcelain=v1
wsl -d FedoraLinux-44 -- git -C /home/ben/experiments/horizon-parkour-rl status --porcelain=v1
```

Both Horizon references are clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`;
the original WSL Parkour checkout is clean. Windows baseline is clean at
`afdb9044dfabbe4afb12c4f7927ef9274604857a`. Python SHA-256 sweeps pass **202/202**
tracked experiment manifest entries, **21/21** catalogued historical checkpoint
payloads and all six baseline resource hashes against `../resources/26.3`.
Frozen benchmark bytes match their introducing commit. All five audit report blobs
match their source commits. No original worktree, experiment, checkpoint, reference
or baseline was overwritten. The migration-wide generated-cache checker was not
rerun; its known cache-classification finding remains open.

## Finding disposition and remaining work

Closed means the specified automated defect/regression is addressed, not graphical
acceptance, full simulation parity or unattended safety.

| Audit | Closed within tested scope | Partially addressed | Still open |
| --- | --- | --- | --- |
| 1 | A01-06 | A01-11: startup repaired, stop-phase limits remain | A01-01–05, A01-07–10, A01-12–13 |
| 2 | None | A02-06: historical evaluator semantics only | A02-01–05, A02-07 |
| 3 | A03-04 | A03-05: optional publication no longer aborts, native-prefix accounting remains; A03-09: same-process immutable retries only | A03-01–03, A03-06–08 |
| 4 | A04-01, A04-05 | None | A04-02–04, A04-06–08 |
| 5 | A05-01, A05-03 | A05-02: retries fixed, no storage reserve/retention; A05-04: writer recovery/prior heads, availability windows remain; A05-05: console fixed, original abort/manual close unqualified; A05-06: retries bounded, hot path synchronous | A05-07–09 |

Across 46 finding entries: 6 closed within automated scope, 8 partial, 32 open.
Several audit entries describe the same underlying defect; these are not six
independent newly discovered fixes.

Principal remaining issues: managed-resume checkpoint trust/path containment,
effective resource fingerprint coverage, saved PPO-setting validation, replay
run/schema/checkpoint attribution, failed native-prefix accounting, durable crash
reconciliation, storage capacity/retention, report/index growth and torn UTF-8.
World-specific status/stop routing, HUD/toast layout, staging/line endings and
manual acceptance are unchanged. M9a's measured quality regression and Audit 2's
physics/control/reward questions remain open. Integration adds no learning-quality
or generalization evidence and makes no default change.

For Wave 2, source or package changes also require deliberate review of the
historical compatibility catalog: its identity gate intentionally rejects a
changed implementation. Do not regenerate the catalog merely to bypass a mismatch.

**Supervised training:** evidence supports short, explicitly bounded fresh
headless training from trusted local inputs on this prepared Windows installation,
with adequate disk space and state/log review. Graphical controls and managed
resume from arbitrary archives are not qualified. A failing required filesystem
can still prevent graceful finalization.

**Extended unattended training:** not justified. No retention/reserved checkpoint
capacity, no endurance evidence, incomplete crash/resource/resume protection and
no stop-latency qualification across all phases. Next action: user review of this
branch/report. Wave 2 or graphical acceptance requires a subsequent decision.
No automatic development-branch merge, worktree deletion or endurance run.
