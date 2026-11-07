# Native Windows migration report — 2026-11-07

Installation root: `C:\Users\benyo\Documents\MinecraftAI`.
Normal building, launching, authoring, training, replaying, status, stopping,
and verification use native Windows programs. WSL was used only to read and
transfer the original installation. The original repositories remain the fallback.

## Preservation and repository identity

The discovered distribution is `FedoraLinux-44`. The source main repository
was clean at `93211c5236335f344dd0eae02e924d0e81121b20`, 21 commits ahead of
its recorded remote branch. Its remote is
`https://github.com/DupuisB/horizon-parkour-rl.git`. The Horizon remote is
`https://github.com/ludovic111/horizon.git`; its clean source HEAD was exactly
`41f822b659789780f58d32c63ddfb6887ea1b8bf`.

Fresh Windows clones were made from those real remotes. Bundles created with
`git bundle create <Windows-output> --all` supplied the source refs. Each ref
was imported under `refs/migration/source/`, then checked against the original
object ID: **3 main-project refs and 746 Horizon refs matched**. Main's Windows
`main` branch retains M0–M8c3; the migration uses `codex/native-windows`.
The Windows Horizon reference is clean at the exact pin. The original Git
databases were also archived, preserving reflogs and dangling objects that
ordinary bundles do not cover. No history was pushed or rewritten in WSL.

The baseline folder had no `.git`; Git discovery there fell through to an
unborn parent repository. Its 29 original source/evidence files were preserved
and given an initial Windows evidence commit,
`afdb904` (`chore: preserve original Linux baseline source and evidence`).
Its ELF executables and profile data are inert Linux evidence. The Windows
benchmark compiles the original source in the disposable pinned build stage.

Neither source repository declared submodules or Git LFS-managed files.
The full remote/branch/tag/status audit, bundles, original Git databases,
ref inventories, bundle verification, and final source check are under
`MinecraftAI\migration`. The final source check found the same two HEADs,
empty working-tree status, and unchanged refs.

## Historical data

**57,158 files, 1,795,745,903 bytes** were copied and checked on Windows
against a SHA-256 inventory generated from the source. This includes:

- All meaningful `artifacts` content: PPO ZIPs, overnight archives, metrics,
  immutable trajectories, manifests, indexes, reports, exported courses,
  and M8 graphical outputs.
- Both prepared resource bundles, including the full Minecraft 26.3 client
  resources and the older M7a bundle.
- The historical game directory, including 15 saved worlds. Separate working
  copies of the saves are under `.local/windows/game/saves`.
- Original managed-run control metadata, kept separately under
  `migration/linux-controller`.
- All baseline source, measurements, and profiling evidence.

The original offline catalog is still byte-identical: **3 experiments and
76 snapshots**. All **202** checked-in experiment SHA-256 entries passed.
The six prepared resource fingerprints match `horizon-rl-baseline/resource-hashes.txt`.
The frozen benchmark, fixtures, archived experiments, and previous graphical
evidence were not edited. New Windows evidence and runs are separate.

The manifest is `migration/data-manifest.json`, SHA-256
`46834b5aa6efcedb8ade15bf69405bddef7773aa3dd88b97872ca47b6010e780`.
Its 42 exclusions explicitly identify Linux wheels/extensions, Python caches,
or nonregular runtime entries. Linux `target` directories, virtual environments,
staged build tools, and generated source/build caches were not reused as
Windows software. Portable Python source is already tracked and native
extensions were rebuilt. Transfer TARs remain under `migration` as backups.

Historical records retain their original absolute paths and provenance.
`scripts/migration_paths.py` adapts explicitly known Linux roots without
rewriting archives. Index paths remain relative, and new journal paths use
forward slashes on both systems.

## Native installation and implementation

Verified components:

| Component | Installed/used |
| --- | --- |
| Rust | 1.99.1, `x86_64-pc-windows-msvc`, Cargo, rustfmt, Clippy |
| C++ | Existing Visual Studio Community 2026 x64 MSVC 14.51.36231 |
| Windows SDK | Microsoft SDK NuGet packages 10.0.26100.9457; headers/API version 10.0.26100.0 |
| Python | Native CPython 3.12.14 under `resources/python`; native `.venv` |
| Python packages | Locked Gymnasium 1.2.3, NumPy 2.4.2, Stable-Baselines3 2.7.1, CPU Torch 2.9.1+cpu, maturin 1.12.6 |
| Graphics | Intel Arc 140T GPU, Vulkan, Intel driver 101.8801 |

The SDK ZIPs are SHA-256 pinned in setup. They are official Microsoft NuGet
packages, stored entirely under the requested root. The attempted machine-wide
SDK installer did not finish; the local SDK eliminated the administrator prompt.
No restart or machine-wide environment changes were needed. A real `cl.exe`
compile/link/run probe passed. The explicit `RC_PATH` selects the local SDK's
resource compiler, and the managed Python directory is on the build process's
PATH for the Python DLL needed by Rust embedding tests.

The established native-mod integration is preserved: `git archive` of the pin,
the existing `local-owner.patch`, and copies of the mod/shared course/replay
files in a disposable stage. Only this stage receives platform adaptations.
The clean Horizon reference is never patched. The staged lock adds the local
Windows handle-query helper; original upstream dependency versions remain pinned.

The Windows archive reader pins parent directories, refuses reparse points,
hard links, nonregular files, traversal, and oversized data, and permits atomic
manifest replacement while reading. One documented handle-information query
is isolated in a small helper library; the client still forbids unsafe code.

The worker retains PPO, native observations/actions/rewards, controlled physics,
course validation, checkpoints, and immutable best publication. Windows uses
OS-owned byte-range lifetime locks, an acknowledged child lock handoff, and a
detached process group. The controller transaction protects the startup handoff.
Stopping remains cooperative. Crashes release locks, stale runs become
interrupted, and duplicate launches are rejected. Liveness does not rely on
possibly reused process IDs. `ReplaceFileW` supports retaining an old manifest
handle during publication. No training-control network service was introduced.
Graphical tests use Horizon's existing token-authenticated localhost endpoint.

## Actual commands and results

Commands below ran natively in Windows PowerShell from the main Windows
repository unless otherwise noted. Detailed logs are under `migration`.

| Command | Result |
| --- | --- |
| `rustup toolchain install 1.99.1 --profile minimal --component rustfmt --component clippy` | Installed/verified MSVC toolchain and components. |
| `uv python install 3.12.14` | Installed the native runtime under the project root. |
| `uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14` | Pinned dependencies verified; keeps the maturin editable installation. |
| `scripts/setup-windows.ps1 -SkipBuild` | Passed dependency checks and native C compile/link/run. Root wrappers generated. |
| `python -m maturin develop --release --locked` | Built and installed a real `cp312-win_amd64` extension. |
| Native client `cargo build --locked --profile fast ... -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip` | Passed after configuring local `RC_PATH`. |
| `scripts/verify-windows.ps1` | Final result recorded below. |
| `python -m unittest discover -s tests/archive -v` | 14 passed, including actual detached child lifetime/recovery, duplicate rejection, link/path refusal, and atomic publication. |
| `python -m unittest discover -s tests/python -v` | 13 passed with the native extension and Rust oracle. |
| `python -m unittest discover -s tests/ppo -v` | 33 passed, including bounded optimization and archived M6b2/M6b4 evaluation reproduction. |
| `cargo test --locked --features python --lib python::tests` | Native partial-error propagation test passed. |
| `python scripts/verify-migration.py` | All 57,158 historical files passed. |
| Checked-in experiment checksum verification | All 202 entries passed. |
| `git diff --exit-code 93211c5 -- benchmark experiments fixtures` | Passed. |
| Original `scripts/setup.sh` and `scripts/verify.sh`, run through native Git Bash | Both exited 1 at the Unix `cc` probe. The PowerShell scripts are their Windows replacements; no WSL pass is presented as Windows evidence. |

The first frozen-export Rust test held an open temporary destination, which
NTFS refused to replace. Closing that test handle fixed it without changing
the exporter or course geometry. Four initial PPO checks failed because Windows
translated generated evidence to CRLF. Writers now use explicit UTF-8/LF;
all 33 tests pass without changing historical evidence or numerical assertions.
The first embedded-Python Rust test could not locate `python312.dll`; the
process-local runtime PATH fixed it. These failures are retained in the work
logs and are not counted as successful checks.

The dependency check was also repeated after the editable native installation:
`setup-windows.ps1 -SkipBuild` preserves it. The final full root
`setup-windows.ps1` passed and built every release executable: `generate-course`,
`parkour-export`, `parkour-reachability`, `parkour-benchmark`, and `replay-viewer`,
as well as the modded native client and Python extension.

## Bounded PPO and graphical acceptance

CLI smoke:

```powershell
.\.venv\Scripts\python.exe scripts/overnight.py start --course-file fixtures/courses/diagonal-jump.json --seconds 20 --steps 12288 --eval-samples 2 --root artifacts/windows/cli-smoke
```

Run `run-20261107T190705.855604Z-95l08_d6` completed **12,288 applied and
optimized ticks**, 238 training episodes, zero successes, and 51.03% best
training progress in about 15.45 seconds. Checkpoint, metrics, replay, manifest,
and report exist. This was a plumbing smoke test, not a claim of learning.
All eight shared replay frame sequences matched the equivalent Linux CLI run.
A preserved Linux checkpoint separately loaded with 12 optimizer-state entries
and reproduced its complete 46-frame greedy evaluation on Windows.

The Windows graphical harness command was:

```powershell
.\.venv\Scripts\python.exe tests/graphics/m8c3_windows.py .local/windows/acceptance-control.json artifacts/windows/graphics
```

It passed the complete automated workflow in a real desktop window:

1. Created/loaded a persistent Creative world through the native executable.
2. Built an actual 33-block stone/cobblestone course, marked selection, spawn,
   yaw/pitch, and goal, and exported its live blocks through chat commands.
3. Rejected traversal, changed geometry, Survival ownership, and duplicate launch.
4. Loaded the exact frozen export in Windows headless Horizon and started PPO
   through `/parkour train start` in the game.
5. Observed advancing environment ticks, reward/progress/episode metrics, and
   actual native player-model ghosts. The real player moved independently.
6. Closed Horizon while the Windows worker kept advancing, reopened the same
   world, recovered the same experiment, and restored its best ghost.
7. Stopped cooperatively and verified the final checkpoint hash, replay hash,
   metrics, and HTML report.
8. With a separate deterministic publisher of copied genuine traces, observed
   an unchanged loop, retention after a malformed manifest, and adoption of
   generation 3 only after generation 1 reached terminal tick 34. Generation 2
   was superseded; the new recording began at tick zero.

The real managed run is `horizon-20261107t191632-363021z-q8y_4g16`. It stopped
after **11,208 applied ticks**, 10,240 optimized ticks, 99 training episodes,
and two native successes. Its best was episode 42, recorded at environment tick
4,960, with reward 10.099, 100% actual progress, and 102 replay ticks.
Fixed-seed final policy evaluation still had zero successes; individual rollout
successes do not establish that the final policy reliably solves the course.

The manual check used `scripts/launch-minecraft.ps1` to reopen the real world,
with the stopped experiment's successful ghost looping. The user explicitly
answered **“All listed controls work”** after testing repeated full mouse turns,
WASD, Escape/outside focus/return, F11 fullscreen, Creative flying, breaking and
placing a spare block, and chat `/parkour train status`. Physical mouse capture
and relative first-person movement are therefore user-verified, not inferred
from compilation or the control API. GUI scale 2 was selected for readable HUD
metrics on this high-DPI Windows display.

Screenshots and the full command/lifecycle transcript are in
`artifacts/windows/graphics`. The immutable test-publisher fixture is separate
from the genuine managed run. No overnight training was started.

After the final report/path changes, the root training wrapper completed another
3-second/2,048-tick-limited smoke: 2,048 applied and optimized ticks, 41 episodes,
and a Windows PowerShell replay command in its HTML report. The release offline
viewer also ran natively:

```powershell
.\target\release\replay-viewer.exe --example m6a6 --snapshot 10 artifacts/windows/offline-viewer.png
```

It saved a 1920 × 1280 replay frame at tick 10/26 and exited successfully.

## Throughput

The unmodified baseline source was compiled natively and reran the 64-tick
movement check, four jumps/landings, exact replay, and two interleaved players.
Its terminal position matched the stored Linux value exactly:
`(0.5, 64.49520087700593, 19.449894318810372)`.

`scripts/benchmark-windows.ps1` measures 5,000 episodes × 64 ticks × five
repeats, excluding reset/resource initialization from stepping time. With the
game closed and Windows logical CPU 0 selected, rates were **144,474, 192,655,
207,566, 209,393, and 203,036 ticks/s**: median **203,036 ticks/s**. An earlier
unaffinitized run during other verification work had a 216,769 ticks/s median.
The stored Linux flat-platform headline is 244,531 ticks/s, so the CPU-0 Windows
median is about **17.0% lower**. This is a material observed difference.

The Windows reference build uses Horizon's `fast` profile; the original Linux
evidence used release/thin-LTO. CPU scheduling, thermal state, build settings,
and background verification differ, so this is not an isolated causal estimate
of Windows overhead. The baseline's `/proc` RSS fields are unavailable on
Windows; blank RSS and disabled allocation counters are not memory measurements.
The separate environment benchmark uses the project's existing release
`environment::tests::benchmark::benchmark_environment` harness, matching the
available M2b gap workload. The native Cargo invocation passed; a subsequent
direct invocation of the same release test executable, with Windows CPU 0
affinity and the game closed, also passed all position checks. Five pairs
averaged **250,553 direct-native ticks/s and 238,845 environment ticks/s**.
The stored Linux environment average is **267,145 ticks/s**: the Windows
environment result is **10.6% lower**. The unaffinitized Windows process measured
265,455 environment ticks/s. Processor mapping, scheduling, thermal state,
and one Windows process versus the historical Linux samples limit causal
interpretation. Physics and stored trajectory comparisons still passed.

## Files and operation

Implementation files changed include:

- `native/parkour-ai/replay_files.rs`, `replay_files_windows.rs`, and
  `m8c1_tests.rs`; new `native/parkour-windows-files` helper.
- `scripts/process_lock.py`, `safe_files.py`, `migration_paths.py`, the overnight
  controller/trainer/report and Horizon helper, and canonical experiment writers.
- Windows setup/build/launch/verify/training/benchmark scripts, the common native
  environment, source staging helper, and migration-integrity checker.
- Windows graphical harness, archive/controller tests, and the frozen exporter
  test's temporary-handle lifetime.
- README, architecture, decisions, milestone scope, Windows guide, and this report.

Use `setup-windows.ps1`, `launch-minecraft.ps1`, and `verify-windows.ps1` from
the installation root. Build explicitly with `build-windows.ps1`; launching an
existing client does not build. `training-windows.ps1` provides independent
status/stop/report commands. See [the usage guide](WINDOWS.md).

Remaining limits are scientific rather than migration shortcuts: broad cross-OS
floating-point equivalence is not guaranteed; the existing provenance gate
rejects silently resuming a changed Linux training build; and the existing
native integration builds without audio. No frozen evidence, physics behavior,
reward records, checkpoint provenance, or replay values were rewritten.

Implementation commits and final verification are recorded below. M9w is ready
for user review after these checks; milestone acceptance remains the user's
decision.

## Final verification record

`scripts/verify-windows.ps1` completed successfully on native Windows:

- Cargo metadata, Rust formatting, native-mod formatting, Python-feature Clippy,
  and viewer Clippy passed with warnings denied where specified by the suite.
- 69 Horizon/core correctness tests passed. The ordinary suite skipped the one
  opt-in throughput test, which was subsequently run successfully in release.
  Two existing Linux/GNU allocator/RSS benchmark modules are platform-gated;
  they were not run or represented as Windows memory measurements.
- The native Python fault test, 14 archive/controller tests, 13 Python interface
  tests, 33 PPO tests, eight viewer tests, and 15 native-mod tests all passed.
- The frozen verifier checked 1,140 cases, 200 stored witnesses, and their
  perturbation sample.
- The desktop graphical workflow passed, the standalone viewer captured a
  replay, and the user confirmed every requested physical-input check.
- Full setup passed; repeating dependency-only setup retained the native
  editable package. No training worker remained active after the smoke runs.

Source preservation was checked again after all transfers: both original WSL
working trees were clean, their HEADs unchanged, and all saved refs identical.
The native Horizon reference and baseline evidence repository are clean.

Atomic implementation commits on `codex/native-windows`:

| Commit | Change |
| --- | --- |
| `d5e5876` | Declared M9w migration scope. |
| `3d3b52b` | Windows detached PPO control, safe course reads, path adapter, atomic publication. |
| `e8032eb` | Portable frozen-export test handle lifetime. |
| `4fb91bf` | Canonical experiment text on Windows. |
| `ec2ee83` | Canonical auxiliary research reports. |
| `71ffb3c` | Native PowerShell replay commands in new reports. |
| `8425949` | Guarded Windows native archive reader and helper. |
| `f41f7f59a248b89e85fc85b63da2625bfc8cff2b` | Windows setup/build/launch/verify scripts and graphical acceptance harness. |

The subsequent documentation/evidence commit contains this report. The exact
final repository HEADs and clean-state receipt are saved outside Git in
`MinecraftAI/migration/final-commits.json`, avoiding a self-referential report
hash. No commits were pushed. See the preserved logs and
[Windows graphical/input evidence](evidence/windows/in-game-transcript.json),
[manual confirmation](evidence/windows/manual-input.json),
[checkpoint reproduction](evidence/windows/historical-checkpoint-windows.json),
and [cross-OS replay comparison](evidence/windows/replay-equivalence.json).

Recommended next action: run the root `launch-minecraft.ps1`, build a personal
course in Creative, export it, and use `/parkour train start NAME` followed by
`/parkour best loop`. All training started during migration was short and bounded.
