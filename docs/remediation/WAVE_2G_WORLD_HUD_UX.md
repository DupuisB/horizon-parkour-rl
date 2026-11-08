# Wave 2G · World-specific training status and native HUD

Branch `wave2/ux` starts at `6d8eba5d028614687b91b9f0400a9c7f8f6118d9`. This work addresses Audit 4 findings A04-02, A04-03 and A04-06–08. Automated verification is headless. Graphical acceptance is pending.

## Save, export, run and ghost association

- The staged Horizon overlay exposes the integrated server's actual save root at world-open-ready. Parkour hashes its canonical path with a nonce stored in `parkour-save-id` inside the save. Reopening the same save resolves the same identity. A separate copy or a fresh replacement at the same path gets a different identity.
- New in-game exports go to `PARKOUR_EXPORT_DIR/<save-id>/<course>.json`. A name can be used independently in two saves. Within a save, the exporter rejects duplicates. Training still validates the course ID and current geometry and the launcher verifies the exact course bytes before freezing them.
- A managed launch writes `save-association.json` in the run and publishes `world-<save-id>.json` in the controller directory. The association binds the save ID and run directory name to the frozen course SHA-256. The existing Windows ready handshake and controller transaction govern publication. The worker, config schema and recorded artifacts use their existing interfaces.
- In-game status, logs and stop resolve the per-save pointer and verify its binding. With no association, status identifies a foreign or legacy managed run separately when available. With its own run, a save can also show a separate notice for an active background worker. Foreign notices carry no episode, return, proximity or tick metrics. A foreign or unbound run never receives a stop request from that save.
- Best, Latest and Latest swarm discover the same per-save run as the HUD. They revalidate recordings and live geometry through the existing checks. Switching the associated run clears the old ghost and its episode cursor. Reopening a save restores its metrics and allows the owner to re-enable the live loop.

## Training and command feedback

Start reports the experiment ID, course, startup state, effective profile, action and observation versions, and reward profile. For the default custom launch this is **M9a, Action v5, Observation v4, Reward `m1_goal_distance_v4`**. Status adds lifecycle, heartbeat age, applied and optimized ticks, native training completions, best shaped return, and evaluation success rates at their optimized tick.

The native HUD wraps measured text in a panel left of the pinned tutorial toast's 160-GUI-pixel column. Applied ticks show environment work across all slots. Optimized ticks show work included in completed optimization. The custom-course proximity percentage describes grounded approach to the goal. The native completion count records actual successful outcomes. Presets label their different metric as route progress. The maximum shaped return is independent of the task-ranked Best ghost. Best and Latest identify the recorded episode and playback cursor. Swarm lists the visible episodes and shows the playback cursor for the longest visible trace.

Selection status shows inclusive dimensions. Incomplete selection names the missing markers. Missing and duplicate exports identify the course and action to take. Wrong geometry asks the player to restore or re-export the course and retains the mismatch coordinate when available. Worker startup, stale heartbeat and interrupted training provide a short action in chat. The Horizon log receives diagnostic paths and details. In-game `/parkour train logs` writes the worker log location and recent complete lines to the Horizon log.

On Windows, setup looks for the full prepared Minecraft 26.3 bundle in the workspace's sibling `resources/26.3` directory. Copy the prepared bundle there with `horizon-resources.json` at its root, or use a prepared folder via `--resources` for an already installed client. The launcher checks that folder and passes it to the detached worker. See the prerequisites and bundle preparation command in the [Horizon integration guide](../HORIZON_INTEGRATION.md#resources-and-commands).

```powershell
.\scripts\launch-minecraft.ps1 -World 'Parkour A' -ClientArguments @('--resources','C:\Prepared Minecraft\26.3')
```

The launch banner follows `--player-dir` or `--home`, with the effective game directory as the fallback home. It resolves relative paths from the project directory even when called from elsewhere.

## Compatibility and limits

- A save follows its latest associated managed run. The run's course remains explicit if the owner exports another course in that save. One managed worker can hold the configured controller's lifetime lock at a time. Detached training keeps running across client close.
- Old flat M1 exports remain usable by the explicit CLI. Re-export in the save to use the new in-game start workflow. Legacy or CLI runs without a save binding remain available in the archive browser with its existing geometry checks, and explicit CLI status and stop still work. The unscoped helper retains `latest.json` for CLI callers. The in-game commands do not infer ownership from a filename, matching geometry or a global pointer.
- Moving or renaming the save folder, deleting its marker or changing the path encoding can change the identity. Save-scoped operations fail closed if the marker or association is unreadable. The prior run remains accessible by its explicit CLI path. An unsuccessful Windows launch before readiness does not replace a save's last associated run.
- HUD tests use the pinned GUI scale calculation and a deterministic text measurer. They cover the tutorial toast column at 1× and 2× framebuffer scale. Actual glyph rendering, chat interaction, and other overlays require manual review.
- PPO, resume, resource provenance, training defaults, action and reward behavior, and replay retention use the Wave 1 code. The staged copy is separate from the pinned Horizon reference.

## Headless verification

Commands ran from the Wave 2G worktree on Windows with Rust 1.99.1, MSVC, CPython 3.12.14, and the prepared sibling bundle. Cargo targets, the Python environment, and temporary data were isolated under `.local/w2g`.

| Check | Result |
| --- | --- |
| `./scripts/setup.sh` and `./scripts/verify.sh --horizon` | Passed, including check, Clippy, tooling failure paths and 70 Rust tests. The throughput test was ignored by design. |
| `python -m unittest discover -s tests/archive -v` | 43 passed, including the Windows launcher stubs and detached-worker stand-ins. |
| Staged native mod `cargo test … m8 -- --test-threads=1` | 30 passed against the pinned Horizon sources and the Wave 2G overlay. |
| Native Rust formatting, Bash launcher syntax, Python parsing and `git diff --check` | Passed. The existing graphical harnesses were updated for scoped fixtures and feedback and only syntax-checked. |

Setup and the base verifier used Git Bash with the Windows SDK environment from `windows-common.ps1`. The scratch `msvc-cc` adapter invokes MSVC for the shell setup probe. C dependencies and linking use the actual compiler and linker. The native stage used a scratch copy of `stage-windows.py` with the worktree as `ROOT` and `.local/w2g/stage` as the shorter staging directory.

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$scratch = Join-Path $PWD '.local/w2g'
$env:TEMP = Join-Path $scratch 'tmp'
$env:TMP = $env:TEMP
$env:HORIZON_TEST_RESOURCES = $env:HORIZON_RESOURCES
$env:CARGO_BUILD_JOBS = '2'
$env:CARGO_TARGET_DIR = Join-Path $scratch 'base-target'
$env:CC = './.local/w2g/msvc-cc'
$env:CC_x86_64_pc_windows_msvc = (Get-Command cl.exe).Source
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = (Get-Command link.exe).Source
$bash = 'C:/Program Files/Git/bin/bash.exe'
& $bash ./scripts/setup.sh
& $bash ./scripts/verify.sh --horizon

$env:UV_PROJECT_ENVIRONMENT = Join-Path $scratch 'venv'
uv sync --locked --no-install-project --group ppo --python 3.12.14
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = Join-Path $scratch 'python'
& "$scratch/venv/Scripts/python.exe" -m unittest discover -s tests/archive -v

$env:HORIZON_COMMIT = '41f822b659789780f58d32c63ddfb6887ea1b8bf'
$env:CARGO_BUILD_JOBS = '3'
& '../resources/python/cpython-3.12.14-windows-x86_64-none/python.exe' "$scratch/stage.py"
cargo test --locked --profile fast --manifest-path "$scratch/stage/Cargo.toml" --target-dir "$scratch/native-target" -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0 m8 -- --test-threads=1

$native = @(Get-ChildItem native/parkour-ai/*.rs | ForEach-Object FullName)
rustfmt --edition 2024 --config skip_children=true --check @native
& $bash -n scripts/native-client.sh
git diff --check
```

For the M9a case, the isolated Python import directory used the worktree's Python sources and a read-only copy of the Wave 1 native extension with SHA-256 `176536e6690e556d80a3466bb2a98cd9886670c90d1d4803ff9d98618fe994df`. The real launcher validated the course with the native loader and froze the default config before handing off to a bounded stand-in. The test inspects the frozen profile, start reply and status without optimizing a policy.

The initial native build rejected an unsupported host helper return type. The staged helper now returns a UTF-8 save path. An early Windows archive run also caught a transient missing heartbeat during the newly added start response read. Start now uses the launch state, while status reads the heartbeat. The final suites passed after those corrections. The production Windows setup and build wrappers and graphical acceptance suite were outside this run.

| Regression | Coverage |
| --- | --- |
| Fresh save with historical run, foreign and legacy association | Python controller and native discovery fixtures, including a valid foreign recording and a pointer aimed at the wrong save. |
| Two saves with different exports and same-save reopen | Per-save export byte resolution in Python, save marker copy and replacement in Rust, and controller recreation with the other save as global latest. |
| Stop target | Detached stand-in worker survives a stop from a foreign save, including when that save already has its own stopped run. Its owning save stops it cooperatively. |
| Effective profile and native outcomes | Frozen custom config and formatted start/status checks. Native HUD and chat tests keep proximity, shaped return, native completions and evaluation rates distinct. |
| Best, Latest and Swarm | Mode, episode and cursor assertions, plus existing replay boundary and queue tests. |
| HUD at 800 × 540, 960 × 640 and 1280 × 720 | Deterministic panel and text bounds against the complete tutorial toast column at both framebuffer scales. |
| Stale, interrupted and failed states | Synthetic heartbeat age, released worker lock, failed heartbeat fixture, and compact launch failure output. |
| Windows launcher recovery | Stubbed executable boundary with real scratch paths, missing bundle, alternate cwd, spaces and log overrides. |

## Manual graphical acceptance checklist

- [ ] In a disposable Creative save A, set corners, spawn and goal. Confirm selection dimensions, missing-marker guidance, successful export, and the compact duplicate-name response. Change one block and confirm training reports the wrong geometry. Restore the block.
- [ ] Launch the custom course in A. Confirm the course, experiment ID, M9a, Action v5, Observation v4, and reward profile. Compare the HUD's applied and optimized ticks and native completion count to the worker status. Check evaluation rates separately from training.
- [ ] Show Best, Latest and Latest swarm. Confirm the episode identifiers and playback cursor change independently of training ticks. Confirm an attempt with high proximity and no goal landing leaves native completions unchanged.
- [ ] At 800 × 540, 960 × 640 and 1280 × 720, show a tutorial toast during live playback. Check that the whole HUD sits left of the toast, the text wraps legibly, and training and ghost fields remain readable with chat open and closed.
- [ ] Close A while the worker is active. Open a new save B under the same controller root and export different geometry using the same name. Confirm B shows the foreign-worker notice, has no A metrics or live ghosts, and cannot stop A. Reopen A, check the same experiment and advancing ticks, re-enable its live ghost, then stop it cooperatively.
- [ ] Start B after A stops. Return to A and confirm its stopped run remains associated while B is identified separately. Stop B from B.
- [ ] In a scratch install, verify the missing-bundle recovery text and confirm the launch banner's log path when home or player directory is overridden. Check that a launch failure has short chat feedback and that the diagnostics are in the Horizon log.
