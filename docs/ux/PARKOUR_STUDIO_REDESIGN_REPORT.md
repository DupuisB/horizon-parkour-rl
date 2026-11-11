# Parkour Studio redesign report

The redesign starts in the course library. A course opens into a workspace
with its placement bounds, a preview in the world, and access to editing,
training, and replays. Studio keeps a separate entry for all replays and
for the run owned by the current save. The original audit compares this
structure with an in-world tool palette and explains why the library is
the stronger entry point.

[Original UX audit](PARKOUR_STUDIO_REDESIGN_AUDIT.md) ·
[Design system](PARKOUR_STUDIO_DESIGN_SYSTEM.md)

## Workflow changes

| Journey | Experience |
| --- | --- |
| Find or import | Built-in, save-owned, and imported courses are grouped in the library. Import explains the drop folder, rescans it on request, and opens an inspected course for placement. |
| Place or edit | Course details keep the primary action in the footer. Preview draws the actual destination in the world. Confirmation shows the course and bounds. A conflicting block returns its coordinate and block type. Successful placement opens the editor. |
| Build a course | The editor and in-world wand name the current step. Ordered markers, automatic or manual bounds, undo, validation, and restart stay available. Save keeps the submitted name and copy context if the write fails. |
| Train | The selected course, standard profile, and duration appear before experimental settings. During a run, optimized ticks, native finishes, evaluation rates, and changes between comparable evaluations each have a distinct role. Cooperative stop stays within the visible action list at the smallest target. |
| Watch | Best, Latest, Swarm, and archived attempts have distinct entry points. Archive browsing shows the course and run. Transport appears once a recording is loaded, and Watch opens the world with the verified ghost. |

The native command handlers, validation, geometry placement and rollback,
and per-save worker and replay services remain the execution boundary.
The Studio reads typed training and playback summaries from those
services. Course and replay formats, checkpoints, profile versions, and
native physics remain compatible with the feature baseline.

## Visual iteration

The first native pass exposed four issues that informed the second pass.
At 1280×720, automatic GUI scaling left too few body rows. The course
title repeated itself where the save name belonged. The placement
confirmation referred to coordinates outside the sheet. Idle worker
feedback could linger under a newly discovered live run. The revision
increased body capacity, restored the world context, brought destination
bounds into the confirmation, and separated the active training display
from idle status text. The archive review exposed a duplicate diagnostic line in the footer, so the final pass replaced it with a short confirmation and kept recording identity in the body.

The screenshots use Horizon's own framebuffer, a disposable Creative
save, and its authenticated local control API. Training states come
from deterministic heartbeat data in that save. The archived ghost is
a retained six-jump success copied into the fixture archive and loaded
through the real reader and geometry check. The fixture did not start a
trainer. The fast-profile executable copy used for offscreen capture
needed a 32 MiB Windows PE stack reservation.

## Framebuffer evidence

| State | Original | Redesigned |
| --- | --- | --- |
| First open and course browsing | [Home](evidence/before/960x640-home.png) · [Courses](evidence/before/960x640-courses.png) | [Course library](evidence/after/960x640-home.png) · [Keyboard focus](evidence/after/960x640-keyboard-focus.png) |
| Course actions at 1280×720 | [Original](evidence/before/1280x720-course.png) | [First pass](evidence/iteration/1280x720-course.png) · [Final](evidence/after/1280x720-course.png) |
| Placement and recovery | [Confirm](evidence/before/960x640-placement-confirm.png) | [World preview](evidence/after/960x640-placement-preview.png) · [Confirm](evidence/after/960x640-placement-confirm.png) · [Conflict](evidence/after/960x640-placement-error.png) · [Placed](evidence/after/960x640-placement-result.png) |
| Editor | [Original](evidence/before/960x640-editor.png) | [Start](evidence/after/960x640-editor.png) · [Objective and HUD](evidence/after/960x640-editor-world-route.png) · [Saved route](evidence/after/960x640-editor-saved.png) |
| Import | [Library instructions](evidence/before/960x640-courses.png) | [Empty import folder](evidence/after/960x640-import-empty.png) · [Reconstructed course](evidence/after/960x640-import-result.png) |
| Training | [Setup](evidence/before/960x640-training.png) · [Live readout](evidence/before/960x640-home-live.png) | [Setup](evidence/after/960x640-training.png) · [Before first finish](evidence/after/960x640-training-no-finishes.png) · [Improving](evidence/after/960x640-training-improved.png) |
| Replays | [Original](evidence/before/960x640-replays.png) · [Archive](evidence/before/960x640-replay-archive.png) | [Empty archive](evidence/after/960x640-replays.png) · [Archive](evidence/after/960x640-replay-archive.png) · [Loaded recording](evidence/after/960x640-archived-ready.png) · [Ghost in world](evidence/after/960x640-ghost-world.png) |
| Other window sizes | [800×540](evidence/before/800x540-home.png) | [800×540](evidence/after/800x540-home.png) · [1600×900](evidence/after/1600x900-home.png) |

The [before](evidence/before/) and [after](evidence/after/) folders include
the full resolution matrix. Horizon's game-local driver exercised mouse and
keyboard events inside the offscreen client. It did not use desktop input.
Physical input checks are listed under [Remaining acceptance](#remaining-acceptance).

To reproduce the 960×640 library capture on this Windows host, use the
staged client with its enlarged stack reserve in the test copy. The
DPI option compensates for this host's 200% Windows display scale.

~~~powershell
& ../resources/python/cpython-3.12.14-windows-x86_64-none/python.exe tests/graphics/studio_visual_windows.py --client .local/studio-visual/horizon-client-final.exe --exporter ../horizon-parkour-rl-parkour-studio/target/debug/parkour-export.exe --resources ../resources/26.3 --output .local/studio-visual/review --size 960 640 --dpi-scale 2 'key j tap' 'wait .6' 'shot home'
~~~

## Build and checks

| Check | Result |
| --- | --- |
| Git Bash ./scripts/setup.sh, ./scripts/verify.sh and ./scripts/verify.sh --horizon with the installed MSVC linker and prepared resources | Passed. Includes strict Clippy, the frozen benchmark, and Horizon movement and environment checks. One release throughput test is opt-in. |
| python scripts/stage-windows.py and native client build | Passed against the pinned client in the isolated staging directory. Staged mod source hashes matched the committed files. |
| Staged native test binary | 55 passed. The first sandboxed run hit Win32 error 1314 in two existing symlink tests. Both passed with Windows developer-mode symlink privileges. |
| cargo test --locked --offline --test authoring | 11 passed with normal NTFS hard-link access. |
| python -m unittest discover -s tests/python | 24 passed using the existing CPython extension from the unchanged feature source. |
| python -m unittest discover -s tests/archive | 67 passed with the prepared native resources and normal Windows file permissions. |
| Targeted native Rust formatting and git diff --check | Passed. |

The Windows build used these arguments after loading the project's native
build environment. The final native test run used the same arguments with cargo test and
RUST_MIN_STACK set to 33554432.

~~~powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:HORIZON_TEST_RESOURCES = $env:HORIZON_RESOURCES
cargo build --locked --offline --profile fast --manifest-path .local/windows/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml --target-dir .local/windows/target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0
~~~

Built executable SHA-256
69a3a7f6e75f473f845061652f71157e4abb5e309781d154d0bd67f54f873c45.

## Review revisions

| Commit | Scope |
| --- | --- |
| 93b18d1923c8b9c3f61ade357f0da4b0d84b1c72 | Feature baseline |
| d1cedcf4404b0dc0b9bd46c01667b29be64a5638 | Original native screens |
| 09ea30c5639629bc6fc29bfed4289b9dec08a768 | Audit and design alternatives |
| bc2defab5bbbdf598f6d015e159fa286e47781ba | Offscreen fixture driver and live/archive baseline |
| f6487b78086903574ac369063e33e928d5fec6d4 | Live and archive critique |
| 990454b7c9d3033bb5d9f96f595960b966e07eec | Disposable placement and import fixtures |
| d5d14fe9333f35fa5834cdb0dcce9acf59b5f720 | Course-centered native UI |
| 019a1616110cb7dac66272910f2027889ef313cf | Redesigned screens and first-pass layout comparison |
| 34cf3e9d4887809bd26adb1963ad0bbd9ff5c8be | Concise replay-ready feedback |
| 2fa07515fddfff04bc80504c6e787efdf6f470bf | Rechecked archive-ready framebuffer |

Main remains at ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0. The pinned Horizon
reference is clean at 41f822b659789780f58d32c63ddfb6887ea1b8bf.

## Run the redesign

From this worktree, run .\scripts\launch-minecraft.ps1 -Title and create
a disposable Creative save. Press J in the world to open Studio. The
built client, exporter, and locked local Python environment are present
in this worktree. The native module and PyTorch imports were verified.

## Remaining acceptance

- In a disposable Creative world, open the library with J and with
  /parkour. Check physical hover and click, Tab and Shift+Tab, arrows,
  Enter, Escape, and recapture of mouse look on close. Repeat with a
  non-default GUI scale and while a native toast or chat is visible.
- With a stick, mark a start, an objective, and a finish. Pause the wand
  and check normal block interaction. Try undo and a restart cancellation,
  and save a named copy. Preview and place an import in the disposable
  world and reopen it from the library.
- Open an archived attempt in Creative and Spectator. Check Pause, Play,
  Step, Reset, Clear and Watch, and verify that the sheet holds playback.
- Exercise the full managed training lifecycle with a short run when
  appropriate. The captured live metrics use a deterministic fixture.
  Start, status, and cooperative stop remain available in Studio. Worker
  resume remains an external workflow.
- Imported course files use the launcher's course import folder. World
  placement uses the recorded coordinates and requires the destination
  chunks to be loaded. A conflicting footprint can require another save.
- The pinned mod screen draws with the fixed Minecraft font and the
  game's GUI scale. The bitmap interface uses visual focus, explicit text,
  and keyboard traversal. It has no dedicated screen-reader integration.
