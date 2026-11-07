# Native Windows use

From PowerShell:

```powershell
cd C:\Users\benyo\Documents\MinecraftAI
.\setup-windows.ps1
.\launch-minecraft.ps1
.\verify-windows.ps1
```

Setup installs Python 3.12.14 under `resources/python`, creates the native
`.venv`, installs the locked CPU PPO dependencies, and builds the Python
extension, exporter, and modded client. Rust 1.99.1 uses the MSVC target.
Visual Studio x64 C++ tools are required. The Windows SDK is supplied by
checksum-pinned Microsoft NuGet packages in `resources/windows-sdk`; no
administrator installation or global environment changes are needed for it.
Git, Rustup, and UV use their normal user/system installations.

The root scripts delegate to tracked scripts in this repository. To regenerate
them, run `horizon-parkour-rl/scripts/setup-windows.ps1`. Use `-SkipBuild` to
check dependencies without rebuilding. `build-windows.ps1` explicitly rebuilds;
launching uses existing executables and never invokes Cargo.

The client opens the persistent `Parkour-Windows` Creative world with render
distance four. Use `-World NAME` to open another save. Saves copied from Linux
are in `horizon-parkour-rl/.local/windows/game/saves`. Untouched historical
worlds and their original settings remain in `resources/historical-game`.
F11 toggles borderless fullscreen. Escape opens the menu and releases the
cursor. Double-tap Space to toggle Creative flying, then Space/Shift to move
vertically. Left/right click break/place blocks. T opens chat.

Build a course using stone and cobblestone. Mark opposite selection corners
with explicit coordinates, stand at the start facing the course, then use:

```text
/parkour pos1 X Y Z
/parkour pos2 X Y Z
/parkour spawn
/parkour goal X Y Z
/parkour export my-course
/parkour train start my-course
/parkour train status
/parkour best loop
/parkour latest loop
/parkour latest swarm loop
/parkour train stop
/parkour best stop
```

Exports appear in `horizon-parkour-rl/artifacts/courses`. The normal managed
custom trainer uses the [M9a control and reward schemas](M9A_CONTROLS_REWARDS.md).
Run `./scripts/build-windows.ps1` after updating, then start a fresh experiment.
Old recordings retain their original controls.
The normal managed
custom-course launch is capped at 600 seconds or 1,048,576 environment ticks.
The trainer runs independently of the game. Reopen the same world to recover
the latest experiment, then run `/parkour best loop` to recover its ghost.
Use `/parkour runs refresh`, `/parkour runs`, and the existing snapshot
commands to browse preserved experiments. The catalog retains its original
three experiments and 76 snapshots. New runs receive unique directories.

The cyan ghost uses recorded native poses at 20 Hz. A newer best recording
is adopted at the current episode's terminal boundary. The worker never runs
inside the rendering loop. The HUD reports worker state, ticks, elapsed time,
best reward/progress and episode counts, and the ghost's episode identifier,
recording environment tick, and separate playback cursor.
[Choose a live ghost mode](M8C3_CUSTOM_COURSE_TRAINING.md#choose-a-live-ghost-mode).

For a short run outside Minecraft:

```powershell
.\training-windows.ps1 start --course-file fixtures/courses/diagonal-jump.json --seconds 20 --steps 12288 --eval-samples 2 --root artifacts/windows/cli-smoke
.\training-windows.ps1 status --root artifacts/windows/cli-smoke
.\training-windows.ps1 stop --root artifacts/windows/cli-smoke
.\training-windows.ps1 open --root artifacts/windows/cli-smoke
```

For the run managed by Minecraft:

```powershell
cd C:\Users\benyo\Documents\MinecraftAI\horizon-parkour-rl
.\.venv\Scripts\python.exe -X utf8 scripts/horizon_training.py status
.\.venv\Scripts\python.exe -X utf8 scripts/horizon_training.py stop
```

`verify-windows.ps1 -Integrity` checks every migrated historical file against
the migration manifest. `-Graphics` runs the bounded Creative/export/PPO/ghost
lifecycle harness through Horizon's existing authenticated loopback control
protocol. That harness verifies game integration; physical mouse capture,
relative movement, focus loss, and desktop fullscreen must also be observed.
The Unix shell setup/verification and X11 harness remain Linux tools; the
PowerShell suite is the native Windows equivalent.

The clean `horizon` reference stays at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`. Builds archive that exact revision
into `.local/windows`, apply the established local-owner patch and native mod,
and add a small Windows handle-query helper to the staged client. No reference
physics or original WSL files are edited. The helper preserves rejection of
reparse points, hard links, oversized files, and path traversal. The client
retains its prohibition on unsafe code; one documented Windows handle query
is isolated in the helper library.

Historical archives remain byte-for-byte evidence. Known `/home/ben/experiments`
paths can be resolved through `scripts/migration_paths.py`; manifests and
replays are not rewritten. Linux checkpoint inference can be tested on Windows,
but exact cross-OS floating-point or training equality is not guaranteed.
The existing resume provenance gate intentionally rejects a changed native
binary or training source. It does not silently treat a Windows build as the
same Linux experiment. Windows runs record their own platform and fingerprints.

The original baseline folder had no standalone Git history. Its source and
Linux executable/profile evidence are preserved under `horizon-rl-baseline`;
those executables are evidence, not Windows launch targets. Baseline rebuilds
must use a staging copy with native dependency paths.

See `WINDOWS_MIGRATION_REPORT.md` for actual verification results and outstanding
acceptance items. Microsoft SDK documentation: https://learn.microsoft.com/windows/apps/windows-sdk/downloads
