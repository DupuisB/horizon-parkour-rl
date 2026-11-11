# Parkour Studio implementation

November 8, 2026 · `feature/parkour-studio`

**Graphical acceptance NOT RUN.** The staged Windows client built headlessly.
The manual checklist covers cursor capture, new saves, world placement, training
and replay controls at the three requested resolutions.
[Manual acceptance](PARKOUR_STUDIO_MANUAL_ACCEPTANCE.md)

## Review commits

| Commit | Scope |
| --- | --- |
| `ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0` | Clean main integration base |
| `af7098b82ea4a9e9cb6952f4b8fb87b792675ce8` | Reviewed ordered six-jump dependency, preserved with its original hash |
| `60139336a16146bccf77b5369661c6f413d7ef66` | Native API assessment, navigation and editing design |
| `b2254811ca9210a1f83c541a1cde54f4728b7ab3` | Native menu shell, mouse and keyboard navigation |
| `e2afaf4072388dd9179936dab06b50d65e0fa5b6` | Region and wand editor, marker rendering and ordered export |
| `24dc140ee6e93c17bcfce29eb245721b86096dc2` | Dedicated saves, course library, copies, placement and rollback |
| `2f6403839fc23b7298b89d8c158d46ad3623dcae` | Training and replay integration, staging clearance, visual preview and regression coverage |

## Native workflow

Open `/parkour` or press **J**. The binding is configurable in Options →
Mods. Home leads to My Courses, Course Editor, AI Training, Replays & Ghosts
and Settings. Native mod-screen hooks render Minecraft glyphs and widget
sprites and handle Tab, arrows, Enter, mouse hover and Escape. Horizon
owns cursor capture. Settings stores guidance and marker display preferences
through the native mod settings helper.

The window sends bounded requests to the local integrated Overworld owner at
the end of a server tick. Epoch and owner checks protect the request and draft
on world switches. The GUI and commands share capture, export, training and
replay operations. `/parkour help` lists the entry points. `pos1` and `pos2`
accept a floored current position or three absolute integers. Existing
`spawn`, `goal`, `route`, `status`, `clear`, `export`, `train`, `runs`,
`replay`, `best` and `latest` commands still use their original roles.

The editor guides the player through start, intermediate objectives and
finish, then calculates inclusive bounds. A stick captures attack and use in
the local Creative Overworld unless the player disables the wand for the
session. Client raycasts provide the target and the server checks loaded
blocks, material and clearance. Start centers the feet on the support with the player's yaw and
level pitch. A complete draft opens the editor summary. A click to replace a
dirty draft asks for confirmation. Undo, removal, reordering, independent
start and finish picks, preview and a named immutable export are available in
the editor. Route v1 keeps ordered exact landing cells. Same-height platform
discovery is bounded and visual, with the clicked cell as the reward anchor.
The design describes the separate region schema and reward version.
[Design](PARKOUR_STUDIO_DESIGN.md)

## Dedicated saves and course placement

The Windows launcher accepts `-Title` to reach Singleplayer world creation.
In the native Superflat preset list, **Void Parkour World** generates a stone
pad and **Sandstone Workshop** generates a sandstone pad. Both pads are 5×5
and centered at (0, 0, 0) for new saves. The rest of the Overworld generates
air. The new-world spawn search starts in the pad chunk. Studio validates
course placement against the course footprint and clearance. The staged patch uses the
new save's own settings and the existing flat generator.

My Courses lists built-ins, save-owned exports and files dropped into
`artifacts/courses/_imports`. An entry shows block and objective counts,
spawn, goal, destination bounds and indexed runs for the same course ID.
The world preview draws course bounds and markers, with individual block
outlines for courses up to 256 blocks. Confirming Load / Edit checks the
previewed source digest, the complete bounded geometry and clearance, loaded
chunks and player overlap. It writes only missing stone or cobblestone.
Conflicting occupied cells produce a coordinate error. The same tick verifies
the final geometry and rolls back any observed partial write to the original
air variants if placement fails. The editor adopts the course after successful
verification. Bulk placement cancels active and pending ghost playback.

Loading retains original coordinates and derives selection bounds from the
course's block extents. Copies use the validated M1 writer and exclusive
publication. Remove moves save-owned JSON into a recoverable sibling backup.
Historical archives are read through the existing guarded reader. The
Windows launcher accepts `-ArchiveRoot` for an existing index and its traces.

## Training and playback

The default fresh-run profile is M9a with action v5, observation v4 and
reward `m1_goal_distance_v4`. The Studio offers 30, 60, 180 or 600 seconds
for custom runs within the existing tick cap. Courses with route markers
can use the opt-in ordered route profile with action v3, observation v2 and
reward `m1_ordered_route_v1`. The bundled six-jump also offers the original
60-second smoke preset with `six_jump_route_v1`. Starting from a built-in
or import can create a save-scoped copy for the managed worker. Status and
cooperative stop use the existing save association and Windows detached
worker. The screen reports applied ticks, optimized ticks, native completions,
evaluation success and shaped return as separate values.

Replays provides live Best, Latest and Swarm, then indexed runs with retained
successes first. The reader verifies source identity, checksums, replay
semantics and live geometry before adopting a trace. Pause, resume, step,
reset and clear operate on playback. The cursor holds while Studio is open,
and Watch in World closes the menu. An archive filter by course ID is a
browsing aid. Playback still requires validated geometry.

## Headless verification

| Command or check | Result |
| --- | --- |
| `uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14` and `python -m maturin develop --uv --release --locked` | Pass. Locked Python environment and native CPython extension built. |
| Git Bash `scripts/setup.sh`, `scripts/verify.sh`, and `scripts/verify.sh --horizon` with the MSVC probe adapter | Pass. Strict Rust Clippy, course and copy tests, native movement and frozen benchmark evidence. One opt-in throughput test ignored. |
| `cargo test --locked --test authoring` | 11 passed, including immutable M1 copy and ordered-route serialization. |
| `python scripts/stage-windows.py` then staged `cargo test … m8` and `cargo build` below | 40 tests passed. Windows executable built. |
| Staged native test executable with filter `replay::tests` | Replay schema regression passed. |
| `python -m unittest discover -s tests/python -v` | 24 passed, including original six-jump and ordered route native landing compatibility. |
| `python -m unittest discover -s tests/archive -v` | 67 passed, including Studio duration, stop ownership, title launcher and transient heartbeat retry. |
| `python -m unittest discover -s tests/ppo -v` | 80 passed. The two historical catalog requests on the feature source reject before checkpoint deserialization as expected. |
| Historical evaluation suite from scratch extraction of approved `6d8eba5` with the trusted extension | 10 passed, including original metric reproduction and the separately identified transfer. |
| `cargo build --locked --offline --manifest-path tests/integration/replay-reader/Cargo.toml` and `python tests/integration/replay_contract.py <reader>` | Pass. Legacy and managed publishers, corrupt and retired traces, ordered route and save reopen. The reader separately decoded the archived v4 trace and reached native success at tick 38. |
| `python tests/integration/wave1_worker.py .local/studio-verify/worker` | Pass. Bounded detached worker, two parent rollouts and a one-rollout resume, save-scoped stop and readiness, replay recovery and checkpoint journals. |
| Native Rust formatting, `cargo fmt --all -- --check`, Bash syntax and `git diff --check` | Pass. |

The final native test includes synthetic input and layout checks, actual pinned
flat chunk generation for both pads, exact placement and injected partial
writes through a test world adapter, save epoch changes, controller request
confirmation and geometry-aware replay regressions. Physical clicks, texture
appearance and the live integrated server placement flow require the manual
checklist.

The archive suite exposed a Windows file replacement gap in heartbeat reads
during stop. The controller retries a missing heartbeat up to four reads.
A persistent absence and malformed state still surface as errors. The final
archive suite passed after adding a regression for both transient and persistent
absence.

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:HORIZON_COMMIT = '41f822b659789780f58d32c63ddfb6887ea1b8bf'
$env:HORIZON_TEST_RESOURCES = $env:HORIZON_RESOURCES
$env:PYTHONPATH = "$PWD/python"
$env:PARKOUR_EXPORTER = "$PWD/target/debug/parkour-benchmark.exe"
& .venv/Scripts/python.exe scripts/stage-windows.py
$clientArgs = @(
  '--locked', '--profile', 'fast',
  '--manifest-path', ".local/windows/horizon-$env:HORIZON_COMMIT/Cargo.toml",
  '--target-dir', '.local/windows/target',
  '-p', 'horizon-client', '--bin', 'horizon-client',
  '--no-default-features', '--features', 'serde_json/float_roundtrip',
  '--config', 'profile.fast.package.horizon-client-render.opt-level=0',
  '--config', 'profile.fast.package.horizon-client-lib.opt-level=0'
)
cargo test @clientArgs m8
cargo build @clientArgs
cargo build --locked --bin parkour-export
```

Main stayed at `ecb88ee` and the Horizon reference stayed clean at
`41f822b`. The benchmark tree `4f725ff960ba7a43d227f24b2bbb557deaf6ec89`,
tracked experiments and fixtures match the integration base. The 202 tracked
experiment checksums, 21 catalog checkpoint bindings, six physics resource
checksums and all 39,576 historical inventory hashes match. The older
inventory's strict file-set comparison found 86 additions with timestamps
before Studio work. They belong to one managed run and one test export in
main's ignored artifacts.

## First-launch save identity fix

The first manual test of My Courses found that the integrated server's
chunk storage path did not exist at world-open-ready. Horizon opens
fresh saves before it creates their Overworld chunk directories. Studio
now uses the pinned client's world directory beside level.dat for new
save markers and for the staging-pad settings lookup. An existing single
dimension marker keeps its original hash and associated courses and
runs. Multiple legacy markers with no root marker fail closed so Studio
does not select an arbitrary association.

The staged native suite passed 43 tests after the fix. The three added
regressions cover opening before chunk storage exists, preserving a legacy
identity and rejecting ambiguous markers, and reading staging settings
before the chunk directory exists. The graphical retest is pending.
Restart the client and reopen the same save to exercise My Courses.

## Dashboard, wand and origin-pad revision

J opens Home with the current world, loaded course, draft progress and live
worker metrics. The top tabs stay fixed while the mouse wheel or right
scrollbar moves the list. Page Up and Page Down provide keyboard scrolling.

A stick works directly in local Creative gameplay. Left-click starts a new
draft, with confirmation if a draft has unsaved work. Right-click appends
objectives and Shift+left-click sets the finish or promotes a clicked
objective to finish. With a finish set, Shift+left-click on a new valid
landing block replaces the draft immediately. Studio derives the selection
from the outermost route markers with two blocks of margin on all axes. Editing a completed draft updates those bounds. The pos commands
remain available as explicit overrides.

New Void Parkour World and Sandstone Workshop saves put the 5×5 platform
at block (0, 0, 0). A saved preset without the new layout marker retains
its original pad.

The staged Windows fast build and its m8 suite passed, with 44 tests.
Git Bash ran project setup, the base verifier and the launcher syntax check.
Windows staging succeeded twice on the same directory. Graphical retest
remains pending.

## Spectator playback and placement policy

The placement and export path uses the standard geometry checks for the
selected course. The separate spawn-pad proximity check has been removed.

The local owner can browse archives and use the replay controls in Spectator
mode. Live playback keeps the same owner and save association across a
Creative–Spectator switch. Authoring, placement, and training commands
remain Creative actions. The staged Windows native suite passed 45
tests, including the Spectator mode and request policy regressions.
Graphical retest is pending.

## Remaining scope

- The library accepts external files from the import folder. Placement uses
  source coordinates and rejects overlap with conflicting solids, so two
  courses with overlapping footprints may need separate saves. Studio tracks
  changed cells and unsaved drafts for the open session. Reopen a saved course
  from My Courses to reconstruct its editor state. Managed run association
  persists per save.
- Contiguous platforms are a visual authoring aid. Landing anywhere within a
  target region requires the separately versioned schema and reward profile.
- The managed Studio starts M9a and the existing six-jump profiles.
  Reward-only and M9b experiments remain on their existing external paths.
- Automated verification covers the native hooks and adapters headlessly.
  Graphical acceptance remains **NOT RUN**.
