# Audit 4 — Native Windows user experience and end-to-end reliability

## Executive summary

The installed Windows build can launch a Creative world, export a course built in that world, train a fresh PPO policy on those bytes and display recorded ghosts. The workflow is **operational but unreliable**. One of three independent runs of the stock graphical harness completed every assertion. Two completed the worker close/reopen/reconnect/stop sequence. In the third, the worker failed while replacing its live attempt manifest. A separate elevated-course probe reproduced that failure in a new world and run root, without using the stock harness's heartbeat reader.

The Windows build and automated verification suite passed. A new Creative save displayed metrics from an unrelated historical run. At 960 × 640 logical pixels the tutorial toast obscured the live HUD's tick and time fields. The installed M9a profile was visible in the frozen config and absent from the in-game launch feedback and status.

Physical mouse, keyboard, focus and fullscreen acceptance remains **UNVERIFIED**. Screenshots and synthetic input establish the specific observations below. The desktop tool reported a physical Escape interruption, ending the desktop automation session.

## 1. Environment and build identity

| Item | Observed |
| --- | --- |
| Audited repository | `codex/native-windows` at `a607f5e2a14d37390d4f81e360a8631d4165d1da` (Audit 3 report), initially clean |
| Windows | Windows 11 Home (reported as *Famille*), 10.0.26200 build 26200, PowerShell 7.6.9 |
| Native Rust | rustc 1.99.1 `58cf8f9c3`, Cargo 1.99.1, `x86_64-pc-windows-msvc` |
| Native Python | Project `.venv` used CPython 3.12.14 x64, MSC 1944. Ambient `python` was 3.12.10 x64 and was outside the test path. |
| Upstream reference | Sibling `horizon` at `41f822b659789780f58d32c63ddfb6887ea1b8bf`, clean before and after |
| Resources | `C:\Users\benyo\Documents\MinecraftAI\resources\26.3`. All six baseline input hashes matched. Manifest SHA-256 `029a07033256f9213d8481e6b5d7a9d674a3dcbd181bf215991bd34db039ca3e`. |
| GPU and driver | Intel Arc 140T GPU (16 GB), Vulkan, Intel 101.8801 in Horizon and 32.0.101.8801 in Windows. A Meta Virtual Monitor adapter was also installed. Active display reported 3000 × 1876 at 120 Hz and scale 2. |
| Graphical client | `.local/windows/target/fast/horizon-client.exe`, 91,346,432 bytes, SHA-256 `bd0db7f409ed393828b318e8eef03400fb306cac30fbc5ed414d11201ae1888f` before and after production build. |
| Mod identity | Parkour AI compiled into the pinned stage with the local-owner patch. All 21 copied native-mod, shared source and fixture files matched their project copies. The staged Windows test binary passed the 18 `m8` tests. |
| Exporter and extension | Graphics began with `target/debug/parkour-export.exe` SHA-256 `ad49df12d98ff1810b8916d27d9493efa4714a57d75252a8b32dea448998f413`. The verifier rebuilt it as `cd2c696b98b341299955a97c6ff39774fc1f7d9d15550345b646e8b121c6497c`. The three stock workers recorded native extension digest `85554078a035409a11a96a033ebe416e947e13e317ec89ac8935865714716f27`. The headless probe loaded `python/horizon_parkour/_native.cp312-win_amd64.pyd` at digest `a1f5387a35af9ed84f429427fcd0839a05566b9271a0a52fca426d8ed248f80c` after the verifier's editable rebuild. |

Windows process metadata identified the native client executable and both Windows Python worker processes in the supplemental run. The native desktop window and Intel Vulkan initialization were observed. No test used WSLg.

## 2. Installed launcher and desktop behavior

- The root setup wrapper passed with `-SkipBuild`, checking locked packages, the local SDK and an MSVC compile/link/run probe. Production build and verification passed with existing caches. On the installed machine the launcher found the bundle, Python, exporter and client automatically. Fresh downloads and preparation of a missing resource bundle were outside the run.
- The root wrapper worked from `%TEMP%`, with spaces in the world name, game directory and control endpoint. Its defaults supply Creative, seed 42 and render distance four. A new save was created. Reopening the same save preserved cobblestone at `[7,148,7]`. Both launcher invocations exited 0. The first exit was observed during desktop testing, where the close action's input source was not confirmed. The reopened client used the control API's save-and-exit command.
- Default window content was 1280 × 720 logical, with a 2560 × 1440 framebuffer. The 960 × 640 and 800 × 540 overrides produced 1920 × 1280 and 1600 × 1080 captures. Relocating the entire checkout to a root with spaces and using Windows PowerShell 5.1 were untested.
- Unchanged launcher scripts in isolated copies exited 1 for the missing client executable and for the missing resource manifest. Both identified the path and recommended setup and build. Missing resources need a concrete bundle provisioning step. The real launcher replaced an explicitly invalid inherited `HORIZON_RESOURCES` with the installed sibling bundle. When `--game-dir` and `--home` were overridden, the banner still pointed to the default log location.
- The launcher uses a shared latest-run pointer across saves. A new world with no course or worker showed `PPO test_1 | completed | 610160 ticks | 602.1s` and 3,518 episodes from an earlier run. Status and stop also use the global pointer in source. Replay attachment checks geometry. No stop request was sent against historical data. [Launcher](../../scripts/launch-minecraft.ps1) · [Controller](../../scripts/horizon_training.py) · [Fresh-world capture](../../artifacts/windows/audit04-2a41fc95/launcher-b/create-default-size.png)

| Interaction | Observation | Human acceptance |
| --- | --- | --- |
| Chat and pause menu | Loopback keys opened and closed chat. Injected Windows Escape opened the pause menu with a visible desktop pointer. | **UNVERIFIED** for capture, release and recapture. |
| Mouse look and focus | A desktop capture showed a pointer. One frame cannot establish raw relative movement, confinement or cursor ownership. | **UNVERIFIED** for relative motion, capture, focus changes and Alt+Tab. |
| Movement and flying | A held loopback `s` moved the real player during Best Loop. Authoring used teleport and server commands. | **UNVERIFIED** for physical WASD, double-Space and vertical flight. |
| Placing and breaking | Server `fill` and `setblock` changed the authoritative world. | **UNVERIFIED** for physical right-click placement and left-click breaking. |
| Maximize | An injected title-bar click produced no verified resize in the follow-up capture. | **UNVERIFIED**. |
| Borderless | Injected F11 removed the title bar and expanded the captured window. A second injected F11 restored the original size and decorations. | **UNVERIFIED** for physical F11, task switching and capture in both modes. |

## 3. New course authoring and native stepping

The three stock runs each built and exported a fresh 33-block gap course. The supplemental probe built a different course twice with reversed region corners `[-3,151,3]` and `[-5,148,-5]`. It placed nine stone blocks at Y=148 and nine cobblestone blocks at Y=149 with three empty Z rows between them. Spawn was feet `[-3.5,149,-3.5]`, yaw 0°, pitch −12°. Goal was the cobblestone at `[-4,149,2]`. The Parkour selection, spawn, goal and export commands went through in-game chat, including typed loopback events. Building used integrated-server commands.

Independent authoritative block queries enumerated all 108 cells in each selection. Each export matched all 18 occupied coordinates and materials, with air in the other 90 cells. The native Python extension loaded the fresh `negative-a` M1, reset at the recorded feet and yaw, held that pose for one neutral tick, then moved forward and dropped below Y=148 in the gap. [Export and census](../../artifacts/windows/audit04-2a41fc95/negative-a/transcript.jsonl) · [Native trace](../../artifacts/windows/audit04-2a41fc95/filesystem-headless-b.log)

| Check | Evidence |
| --- | --- |
| Selection | Status showed missing fields. Export rejected the incomplete selection. Reversed corners produced the expected inclusive volume. |
| Limits | Oversize requests hit the 64-per-axis and 16,384-cell guards. The 8,192 occupied-block limit passed the Rust authoring test and was untested graphically. |
| Unsupported block and chunk loading | Oak planks in the gap were rejected with block ID and coordinate. Teleporting away until an independent block query reported unloaded caused export to identify chunk `(-1,-1)`. Returning made the selection exportable. |
| Name and overwrite | Traversal name `../invalid` was rejected. Reusing the successful export name produced “already exists” and preserved its bytes. |
| Chat feedback | Selection lines show corners, feet and facing. Export names the output. Missing and existing files produced wrapped extended Windows paths and exit codes that obscured the action to take. [800 × 540 capture](../../artifacts/windows/audit04-2a41fc95/negative-b/authoring-chat.png) |

## 4. Training launch and HUD accuracy

All three stock launches and `negative-b` returned a new experiment ID, created an isolated run directory, and wrote a worker-ready PID. Frozen course bytes and SHA-256 matched the export. The recomputed geometry digest matched the config. For stock run 3, course SHA-256 was `0c454720caa5dfc949d23b60cf94bd36a3978951b9776e3e9e970a7e2f50b890` and geometry SHA-256 was `f1b6d8d3e4569083151c3862d936476918d4d76cf892be4ac55c6cb4f36772a4`. The negative/elevated run matched its own export and digests. The runs started fresh. A copied legacy experiment served only as an archived replay input.

The effective profile was M9a, with action v5, observation v4, reward `m1_goal_distance_v4`, zero away cost and −0.002 per sprint or crouch transition. The start response names an experiment and points to status. The command grammar has no profile selector, and start, status and HUD formatters omit the profile. [Audit 2](AUDIT_02_PHYSICS_CONTROLS_REWARDS.md) found lower native completion than reward-only on its matched course. The short smoke runs supply no new comparison of policy quality.

Duplicate starts in the stock harness were rejected without allocating another run. Wrong geometry named the expected air and actual stone coordinate. Traversal, a missing export, malformed M1 and a Survival start were rejected. The full experiment ID appeared in chat, while the run path was recovered from the configured root and latest pointer.

Six stock run 3 metric samples were reconciled against episode prefixes, update journals and the final heartbeat. Five live ghost samples and four archived pause/step samples matched recorded positions and yaw exactly. Pitch matched the course start pitch. All 55 attempt trace hashes and the final checkpoint hash matched. [Reconciliation](../../artifacts/windows/audit04-2a41fc95/reconcile.log)

| Display | Meaning and observed result |
| --- | --- |
| `PPO … running \| 2048 ticks \| 3.9s` | Applied environment ticks across slots and worker elapsed time. The matching update journal was 2,048 at 3.937 s. Final HUD showed 9,272 and 9.0 s, matching the 8.953 s heartbeat. |
| Optimized ticks | Final 8,192 optimized versus 9,272 applied, with 1,080 discarded rollout ticks. The compact HUD omits optimized ticks. Archive `Step` and evaluation completion `step` use optimized ticks. |
| Episodes and Successes | Training episode count and native training goal completions. Final result was 55 and zero. A successful live episode was unobserved. |
| Best reward and Progress | Independent bests over training episodes. Final maximum shaped return was −0.261 and maximum grounded progress was 56.0%. The task-ranked ghost was episode 47, return −0.561, 56.0% and outcome Fell. `Progress` measures grounded proximity improvement. |
| Latest reward | The helper returned the latest complete update's **mean** training reward, −0.531 at tick 9,272, with its age. The last individual episode returned −0.543. The compact HUD omits latest reward. |
| Evaluation completion | Helper and evaluation journal agreed on final optimized step 8,192, 0/3 sampled and 0/1 greedy. The status formatter labels this as full-course completion. The live HUD's `Successes` refers to training. |
| Recording and playback | Final Best was `train-00000047`, recorded at applied tick 8,128, with playback cursor 0–213. Stock run 1 showed `New best queued` while episode 1 played. |
| Lifecycle and age | Live and stopped chat samples matched durable counters. Failed workers wrote failed state. A separate bounded CLI run on the negative export went through finalizing to completed. Native tests exercised running, stopped, completed, failed and interrupted classifications. Source flags active heartbeat age at 10 s and preserves stale metrics on read error. Staleness timing, a live interrupted transition and exact sample age were unverified in the framebuffer. |

At 960 × 640 logical, the tutorial toast covered the right end of the XYZ and PPO rows, including live ticks and elapsed time. Status chat occupied much of the lower view. The sampled default window showed those fields. Three starting swarm ghosts could read as a single silhouette because they begin at nearly the same pose. [Live HUD](../../artifacts/windows/audit04-2a41fc95/official-3/live-best.png) · [Swarm HUD](../../artifacts/windows/audit04-2a41fc95/official-3/latest-swarm.png)


## 5. Ghost playback

| Exercise | Result |
| --- | --- |
| Manual archive | Runs 2 and 3 refreshed the index and opened the new run's evaluation and a copied legacy archive. Reset paused at tick 0, Step moved to tick 1 while paused and Stop cleared the ghost. Native tests separately covered pause, play and restart. |
| Best and repeat | Run 3's fixture replayed episode 1 through tick 36 and back to the beginning. It kept showing that valid ghost with a malformed `latest-best.json`. The poll reported the bad manifest and the game continued. |
| Best boundary | Publishing 2 then 3 during one replay skipped 2. The log recorded `train-00000001 tick 36 -> train-00000003 tick 0/173`. |
| Latest and Swarm | Latest switched from 4 to 6, skipping 5. Swarm began with one ghost, then installed buffered attempts 7–9 together at tick 0, max length 76. Returning to Best recovered generation 3. `latest stop` cleared the active mode. The fixture reused real poses with synthetic publication IDs. |
| Player and world independence | The real player moved from `[25.5,111.0,36.5]` to `[25.069768597998493,111.0,36.5]` during Best Loop. The mod submits ghost rendering and label primitives. That path registers no collision entity or block mutation. Walking through the model and a post-playback full graphical block census were untested. |
| Missing reference, geometry and unload | Malformed-head continuity passed graphically. Missing references, mid-replay geometry edits and mid-replay unload were unverified graphically. The native suite covered incomplete artifacts, geometry invalidation and swarm geometry retries. Wrong-geometry launch and unloaded export are separate checks. |
| Swarm backlog | Three queued attempts passed graphically. Source inspection shows that a missing intermediate manifest aborts the unseen range read and leaves the cursor unchanged. The same head can repeatedly block newer attempts. Missing-intermediate behavior was unmeasured in the framebuffer. |

[Boundary log](../../artifacts/windows/audit04-2a41fc95/official-3/horizon-test-publisher.log) · [In-game transcript](../../artifacts/windows/audit04-2a41fc95/official-3/in-game-transcript.json) · [Swarm candidate reader](../../native/parkour-ai/best_files.rs)

## 6. Worker close, reopen and stop

Each stock iteration used a unique save, loopback endpoint, run root and controller root. Horizon's authenticated `quit` saves and exits, with the harness asserting client exit code 0. The desktop title-bar close path while training remains pending.

| Iteration | Client PID before → after | Worker PID | Lifecycle | Full graphical result |
| --- | --- | --- | --- | --- |
| Stock 1 | 42956 → none | 45744 | Live progress and ghost. Client exited 0. Worker was inactive after quit. State failed at 2,048 ticks, with 13 episode journal entries. Traceback shows `ReplaceFileW` error 1175 on `latest-attempt.json`. | **FAIL**, exit 1 at active-worker assertion. No reconnect or stop check. |
| Stock 2 | 25872 → 22320 | 19372 | Progress while closed 2,048 → 4,096. Same ID and running ghost after reopen. Cooperative stop at 8,248 applied / 8,192 optimized, 47 episodes and 9.5 s. Final checkpoint, replay and report verified. | **FAIL**, exit 1 later in the synthetic publisher, error 1175 on its `latest-best.json`. The real worker lifecycle completed. |
| Stock 3 | 4160 → 30124 | 4280 | Progress while closed 4,096 → 6,144. Same ID and running ghost after reopen. Cooperative stop at 9,272 applied / 8,192 optimized, 55 episodes and 9.0 s. Checkpoint, journals, replays and report verified. | **PASS**, exit 0 including archived replay, malformed head and Best, Latest and Swarm boundary checks. |
| Supplemental negative-b | 39428 → none | 888, venv shim 34132 | Detached processes and ready PID observed. Worker failed at the 2,048-tick heartbeat with error 1175 on `latest-attempt.json`. Both Python processes returned code 1. Client cleanup exited 0. | **FAIL**, exit 1 before close/reopen assertions. |
| Supplemental negative-a | 19500 → none | None | Census and export passed. Scratch script quoted the screenshot path, which the control API treated literally and rejected with error 123. Client cleanup exited 0. | **FAIL**, stopped before starting a worker. |

Official worker PIDs came from `worker.ready`. The stock harness does not retain worker process handles, so direct exit codes are unavailable for those workers. Both successful lifecycle cases released their worker locks. Final Windows process enumeration found no Horizon client or `_windows_worker` process from the audit. The supplemental worker failed before the first scripted client close. That reproduces the worker failure with Horizon open. The file handle or other condition responsible for the observed replacement error is unknown.

Audit 1's heartbeat read error and Intel runtime window-CLOSE abort did not recur in the stock attempts. The harness still uses `Path.read_text()` and samples state twice in one polling expression. The production Python reader requests delete sharing. An incompatible handle reproduced WinError 32 / Python `PermissionError` in a separate probe. All four in-game launches reached readiness. Stock graphical duplicates and the stand-in controller's lock handoff, restart and interruption tests passed. Timing a second request or a desktop close during pre-ready handoff remains unverified. [Audit 1](AUDIT_01_ARCHITECTURE.md) · [Worker handoff](../../scripts/overnight.py) · [Stock harness](../../tests/graphics/m8c3_windows.py)

## 7. NTFS and permissions

The tests used a non-elevated interactive token at medium integrity on healthy NTFS. Developer Mode was already enabled. The token did not list `SeCreateSymbolicLinkPrivilege`. PowerShell `New-Item` created hard and symbolic links in project scratch. Python created both in project scratch and user temp. The course reader accepted the original single-link file and rejected both names of the hard-linked file and the symlink. The archive suite and staged native tests passed their link cases. No administrator elevation or security settings change was needed.

Audits 2 and 3 reported errors 5 or 1314 in restricted runs. Those failures did not reproduce here. The result supports a difference in execution context or link privileges without isolating the earlier cause. Antivirus interference was unverified. Immutable publication uses hard links in a writable NTFS directory. Symlink permission is relevant to tests that create links, and the existing Developer Mode setting does not establish a general runtime requirement.

Holding a Python ordinary-read handle caused `ReplaceFileW` to return 32 after the publisher's five-second retry window. Replacement succeeded after releasing it. With a delete-sharing handle, the reader retained the old bytes while the path advanced to the new bytes. This also passed with the native archive reader's parent-directory share flags. Those probes did not reproduce 1175. Microsoft identifies 1175 as inability to remove the replaced file. In this audit it surfaced as `OSError`, outside the current `PermissionError` retry branch. [Filesystem probes](../../artifacts/windows/audit04-2a41fc95/filesystem-headless-b.log) · [Publisher](../../scripts/overnight_report.py) · [Microsoft ReplaceFileW reference](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-replacefilew)

## 8. Findings and regression checks

No Critical issue was established.

| Severity | Finding and evidence class | Targeted improvement and regression check |
| --- | --- | --- |
| **High** | **A04-01. Live attempt publication can terminate PPO. Confirmed.** Two real workers failed replacing `latest-attempt.json` with error 1175. The durable heartbeat can trail the episode journal, and a final checkpoint and evaluation are not guaranteed after this failure. | Give recoverable Windows publication errors a bounded policy that preserves the last valid head and keeps display publication from killing otherwise healthy training. Inject 1175 in a real worker, both transiently and persistently. Check the head, artifact consistency, failure reporting, cooperative stop and orphan state. |
| **Medium** | **A04-02. Global latest-run metrics appear in unrelated worlds. Confirmed.** A new save showed completed training for `test_1`. Global status/stop routing is visible in code. | Associate the live display with world and course identity, or label an unrelated background run and explicitly identify the stop target. Open two saves with differing geometry while one worker runs and verify HUD, replay and stop targeting. |
| **Medium** | **A04-03. The tutorial toast obscures essential HUD fields. Confirmed.** Tick and wall time are hidden at 960 × 640. Training progress and ghost progress use similar labels. | Reserve toast space or wrap the HUD. Label applied ticks, grounded proximity and native completions. Test rendered bounds at 800 × 540, 960 × 640 and 1280 × 720 with chat and tutorial toast. |
| **Medium** | **A04-04. The graphical harness combines lifecycle and fixture outcomes. Confirmed, with a known heartbeat read risk.** Stock 2 completed lifecycle then failed in fixture replacement. Audit 1 found a failure in the same plain heartbeat reader. | Separate lifecycle and fixture verdicts. Read one delete-shared snapshot per poll. Record the ready PID, process exit and final artifact status. Race heartbeat reads against native replacement and keep malformed complete data actionable. |
| **Medium** | **A04-05. Swarm catch-up lacks an explicit bound and missing-attempt recovery. Source-confirmed risk.** The three-attempt batch passed. A missing-intermediate stall and load ceiling were unmeasured graphically. | Bound queued and visible counts and report skipped or unavailable generations. Test a missing middle manifest followed by newer valid attempts, then exercise recovery with a bounded backlog. |
| **Medium** | **A04-06. The in-game workflow hides the effective profile. Confirmed.** Start and status omit the M9a configuration that Audit 2 found underperformed reward-only on its matched course. | Include the effective profile, course and experiment ID in start/status. Assert those fields against frozen config without changing defaults. |
| **Low** | **A04-07. Windows launch errors give incomplete recovery guidance. Confirmed.** The missing-bundle message repeats setup/build. The printed log path ignores the overridden home. Mod fallback errors point to the Unix launcher. | Describe Windows bundle provisioning, show the effective log path and use platform-appropriate help. Test alternate cwd, paths with spaces and missing inputs. |
| **Low** | **A04-08. Routine authoring errors are hard to scan. Confirmed.** Missing and existing exports wrap several lines of Windows path in the small chat capture. Selection feedback requires remembering coordinate pairs. | Put the actionable text and filename first, with technical detail in logs. Include compact selection dimensions. Verify visible status and errors in the small window. |

Open evidence gaps include physical input, desktop-close worker recovery, graphical geometry invalidation and unload, larger swarm behavior, and interactive completion for course names and experiment IDs. The command registry exposes static branches and syntax. Tab completion was untested. The earlier runtime abort's source remains unresolved.


## 9. Commands and evidence

Commands ran from `C:\Users\benyo\Documents\MinecraftAI\horizon-parkour-rl` unless specified. `$a` is the absolute path of `artifacts/windows/audit04-2a41fc95`. The transcripts, captures, run artifacts and scratch probes are local ignored evidence. This report is the tracked deliverable.

~~~powershell
$a = (Resolve-Path artifacts/windows/audit04-2a41fc95).Path
$py = (Resolve-Path .venv/Scripts/python.exe).Path
pwsh -NoProfile -File ../setup-windows.ps1 -SkipBuild
pwsh -NoProfile -File ../verify-windows.ps1
pwsh -NoProfile -File ../build-windows.ps1

. ./scripts/windows-common.ps1
$legacy = 'artifacts/horizon-training/run-20261107T181328.733818Z-ehubyh0a'
foreach ($n in 1..3) {
    & $py -X utf8 tests/graphics/m8c3_windows.py "$a/official-$n.endpoint.json" "$a/official-$n" --legacy-run $legacy
}
# Use fresh output names on reruns.
& $py -X utf8 "$a/negative-probe.py" "$a/negative-b"
& $py -X utf8 "$a/launcher-probe.py" "$a/launcher-b"
& $py -X utf8 "$a/filesystem-headless.py" $a
& $py -X utf8 "$a/reconcile.py" $a

$course = (Get-ChildItem "$a/negative-a/exports with spaces" -Filter 'audit04*.json').FullName
& ../training-windows.ps1 start --course-file $course --seconds 8 --steps 4096 --eval-samples 2 --root "$a/headless-completed"
& ../training-windows.ps1 status --root "$a/headless-completed"

git diff --exit-code a607f5e -- benchmark experiments fixtures native scripts src
git -C ../horizon rev-parse HEAD
git -C ../horizon status --porcelain=v1 --untracked-files=all
~~~

The stock harness launches the native binary with the following template. It sets the exporter, Python helper, course, archive and controller locations in the child environment. The negative probe used the same binary with 800 × 540 and spaced paths for the save, export, run and control directories. The exact negative course chat commands and replies are in its transcript.

~~~text
.local/windows/target/fast/horizon-client.exe
  --resources <installation>/resources/26.3 --game-dir <output>/game --home <output>/game
  --world Parkour-M8c3-<unique> --seed 42 --creative --render-distance 4
  --width 960 --height 640 --control-socket <unique-endpoint>
~~~

The launcher probe used this command from `%TEMP%`, with absolute paths and no width or height override. Its log contains the expanded command.

~~~powershell
$game = "$a/launcher-b/game with spaces"
$endpoint = "$a/launcher-b/endpoint with spaces.json"
& 'C:\Users\benyo\Documents\MinecraftAI\launch-minecraft.ps1' -World 'Audit 04 Launcher launcher-b' -ClientArguments @('--game-dir', $game, '--home', $game, '--control-socket', $endpoint)
~~~

| Verification | Result and files under `$a` |
| --- | --- |
| Setup, verifier and production build | Exit 0 each. `setup.log`, `verify.log`, `build.log`, `mod-stage-sha.txt`, `post-build-client.sha.txt`. The verifier ran formatting and Clippy, 70 Horizon tests with one throughput skip, one PyO3 fault test, 16 archive, 19 Python, 40 PPO, eight viewer and 18 staged native `m8` tests. Frozen benchmark check passed on 1,140 cases, 200 stored witnesses and the perturbation sample. |
| Official graphical harness | Exit 1, 1, 0. `official-exits.txt`, `official-{1,2,3}.log`, per-run `in-game-transcript.json`, client logs, `runs/.../train.log`, state, artifacts and PNGs. The verifier's `-Graphics` harness was invoked directly with unique paths. |
| Negative authoring and worker | `negative-a.log` exit 1 on scratch screenshot quoting after export. `negative-b.log` exit 1 on the failed worker/live assertion. Per-world `transcript.jsonl`, census, export, PNG and worker artifacts. `negative-probe.py` is the retained scratch recipe. |
| Real launcher and failure branches | First scratch attempt `launcher.log` exit 1, sampled “playing” before Creative join. Corrected `launcher-b.log` exit 0. `launcher-b/*-default-size.png` and per-launch client logs. Missing exe/resource cases exited 1 with `missing-exe.log` and `missing-resource.log`. |
| Filesystem and native headless | First scratch script completed link and handle probes, then exited 1 when it attempted to use `ParkourBatch` as a context manager. Corrected `filesystem-headless-b.log` exit 0, including the native trace on the new export. |
| Bounded CLI completion | `headless-completed-start.log` gives the run path. Status changed from finalizing to completed and inactive at 4,096 applied and optimized ticks in 5.8 s. `headless-completed-status.log` and `headless-completed-status-final.log`. |
| Reconciliation and preservation | `reconcile.log` exit 0. Sampled metrics, poses and all attempt hashes matched. Tracked experiment checksum manifests and six resource fingerprints passed. Implementation, fixtures, experiments and frozen benchmark had zero tracked diff against the audited HEAD. Upstream reference stayed clean at its pin. |
| Skipped | Cold install and resource provisioning, full migration manifest check, upstream suite, physical acceptance, large swarm/load testing and overnight training. |

## 10. User acceptance checklist

Record **PASS**, **FAIL** or **UNVERIFIED** for each item with the window size, mode and any visible error. All items below remain pending.

- In a disposable Creative save, click into first-person play. Sweep the physical mouse repeatedly in both directions. Check that the view keeps turning without hitting a screen edge or sending the pointer to another window.
- Open chat with T and the pause menu with Escape. Move the pointer outside the window while each is open. Close each screen and check that the first-person camera and capture return without a large camera jump or an accidental block edit.
- Walk with WASD. Double-tap Space to start flying, use Space and Shift for vertical motion, and double-tap Space to exit flight. Place a stone block with the right mouse button and remove it with the left.
- Maximize, restore, enter and leave borderless with F11, and Alt+Tab away and back in both modes. Check focus, cursor confinement, held keys and HUD readability with chat and the tutorial toast visible.
- Type `/parkour `, `/parkour train start ` and `/parkour runs play ` and try Tab completion. Check whether choices explain syntax and identify real exports or experiments. Walk through an active ghost and check movement and nearby blocks.
- Start a short supervised smoke run on a newly exported course. Record its experiment ID and ticks. Close the window normally, reopen the same save, check that ticks advanced and enable `/parkour best loop`. Request `/parkour train stop` and wait for stopped state and an inactive worker. Verify the final checkpoint, replay and report. Record the close method to distinguish this from the loopback save-and-exit test.
