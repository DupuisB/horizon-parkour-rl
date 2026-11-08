# R1a — Recoverable Windows live replay publication

Implementation ready for review; acceptance requires user approval. No game,
desktop automation, graphical harness, focus change or overnight training ran.
Graphical acceptance: **NOT RUN**, reserved for separately authorized user testing.

## Scope and publication path

Based on `dbf0692`, with Audits 1–4 in this checkout and Audit 5 read from
`../horizon-parkour-rl-audit5/docs/audits/AUDIT_05_PERFORMANCE_STABILITY.md`
at `54e4b03`. Addresses A04-01, the partial-write/retry part of A05-02,
transient writer availability in A05-04, and bounded failure handling on the
A05-06 synchronous hot path. Other audit findings remain separate milestones.

`TrainingEnv._step_batch` receives native completed episodes before reset and
calls `History.attempt`. The core episode journal is appended first. The live
publisher validates the unchanged course/terminal/action contract, commits
`replays/train-N.json`, verifies its exact serialized UTF-8 bytes and hash,
commits/verifies `attempts/train-N.json` in record-all mode, then promotes
`latest-attempt.json`, then `latest-best.json` for a task-ranked improvement.
`History.replay` records archival roles after successful trace publication.
State and checkpoint publication remain independent required operations.

## Recovery decision

The live path makes at most three attempts, with two 10 ms delays. Only WinError
2 (transient open/name availability), 5 (access denial that may clear), 32/33
(sharing/lock conflict), and 1175 are retried. Repeated permission denial is
not assumed to resolve. Disk full, invalid parameters, unknown I/O errors and
immutable content/link conflicts disable optional recording immediately.
Programming/validation errors still propagate. Core journals are outside this
guard, including the replay-role journal; their write failures are not ignored.

[Microsoft's ReplaceFileW contract](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-replacefilew)
states that 1175 retains the original names. Without a backup, 1176 can remove
the previous head's name; 1177 can move it. Live replacement now supplies a
unique same-directory backup name. For 1176 both original names remain; for
1177 the previous head is renamed back from backup. Neither partial-state
error is blindly retried. If restoration itself fails, the backup is retained,
its path is reported, and recording is disabled. A test covers this secondary
failure. No head is unlinked or copied over as a replacement fallback.

A same-directory `Path.replace` experiment was rejected: the existing held
delete-sharing-reader test failed with access denied. `ReplaceFileW` with a
backup preserves the existing shared-reader behavior and passed that test.
The essential writer keeps its existing replacement behavior; extracting its
Win32 call did not change its retry policy.

Retries verify existing immutable bytes rather than overwriting them. Mismatch,
multiple links or a reparse/symlink leaf is rejected before head promotion.
Even a completed transaction can be retried with identical content without
creating more artifacts. A changed completed manifest or Best decision is
rejected. Older generations cannot roll a newer head backward.

On exhaustion, `state.json.replay_publication` records disabled status, episode,
error kind, WinError, failures and retries; `train.log` gets one explicit warning.
Later optional training replay writes are skipped for that run. Disabling the
whole feed avoids advancing across a missing sequential attempt or building an
unbounded retry queue. Task rankings, rewards and core metrics continue.
Checkpoint save/replace/hash/journal failure propagates as
`required_persistence`; the worker records failed status and returns nonzero.
Required state, core metric and evaluation writes remain outside the guard.

## Windows evidence and exact commands

Worktree: `C:\Users\benyo\Documents\MinecraftAI\horizon-parkour-rl-r1a`,
branch `codex/r1a-replay-recovery`. The managed worktree tool stalled without
creating a worktree; CLI fallback was
`git worktree add -b codex/r1a-replay-recovery C:/Users/benyo/Documents/MinecraftAI/horizon-parkour-rl-r1a HEAD`.

Setup: `./scripts/setup-windows.ps1 -SkipBuild` passed (locked dependencies,
native C/linker probe, pinned Horizon and resource availability). Native sources
were unchanged. The existing `_native.cp312-win_amd64.pyd` and installed
`horizon_parkour-0.1.0.dist-info` were copied into this worktree's ignored Python
environment; no extension or graphical client rebuild was needed. Existing
native oracle, reachability and benchmark executables were copied into the
isolated ignored target for interface/frozen-evidence checks. No history was
modified and no historical checkpoint was saved over.

Python verification environment, from this worktree:

```powershell
$env:PYTHONPATH="$PWD/python"
$env:TEMP="$PWD/.local"
$env:TMP=$env:TEMP
$env:HORIZON_RESOURCES='C:/Users/benyo/Documents/MinecraftAI/resources/26.3'
./.venv/Scripts/python.exe -m unittest discover -s tests/archive -v
./.venv/Scripts/python.exe -m unittest discover -s tests/python -v
./.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v
./.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_replay_recovery.py -v
```

- Archive suite: **26 passed**, including complete publication, 1175 recovery
  and exhaustion, sharing/availability retries, failures after immutable trace,
  manifest and Latest commits, duplicate-free retry, hash/content/link conflict
  rejection, old valid heads, partial Windows states and failed restoration.
- Python interface: **19 passed**. Existing Gymnasium tests omit render/close
  subchecks; no graphical test is implied.
- PPO suite: **42 passed**, including the two new isolated Windows worker tests.
  The focused worker suite was rerun after the final persistence changes.
- Real sharing failure: an ordinary Python read handle caused actual WinError
  **32** at `ReplaceFileW`; release after the first error permitted retry.
- Fault injection uses actual `ctypes.WinError(1175)` at the live Win32-call
  boundary in a real worker. The cause of the original audit's spontaneous
  1175 is still unknown; these tests do not claim to reproduce that cause.
- Persistent 1175: three failures at applied tick **272**, episode **2**;
  recording disabled after two retries. PPO optimized **2,048 then 4,096**
  ticks; Adam steps advanced **32 → 64**. A scratch stop file then produced
  `stopped / stop requested`. Both old heads remained valid episode 1, with
  matching immutable manifests and trace SHA-256. Final checkpoint hash matched
  its journal/state, ZIP CRCs passed, and SB3 reloaded 4,096 ticks plus nonempty
  optimizer state. ZIP hashes vary with serialization timestamps.
  Final focused rerun checkpoint SHA-256:
  `b85899fe8a889d1ebdff1ff1a484c1176feb3b84ee270155ad670df27cf7fa4e`.
- Required final-checkpoint 1175: after **2,048 optimized ticks**, worker returned
  **1**, state was **failed / required_persistence**, and only the valid initial
  checkpoint was advertised/journaled. No successful final save was reported.

Each integration case runs the actual `overnight.worker`/`train` in a bounded
headless child, with unique `.local/r1a-*` scratch roots, course copies and
worker-control/run paths. It uses default eight-slot/256-step PPO settings and
unchanged M9a defaults, a 60-second/6,144-tick ceiling, and at most two rollout
updates. The base interpreter with `CREATE_NO_WINDOW` bypasses the venv console
redirector. Fixtures and scratch artifacts are automatically cleaned up.

Other verification:

```powershell
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh
. ./scripts/windows-common.ps1
Enable-NativeBuild
cargo fmt --all -- --check
cargo test --locked --lib --tests
cargo clippy --locked --all-targets -- -D warnings
./target/debug/parkour-benchmark.exe check benchmark/m5b2-v1
git diff --check
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short
git diff --exit-code -- benchmark fixtures python src native
```

`scripts/verify.sh` **FAILED** at its setup C probe: `cc` is unavailable in Git
Bash. Windows setup passed separately. Native fmt/clippy passed; native default
tests passed **33** tests. The original Horizon checkout remained clean at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`; protected source/fixture/benchmark
trees have no diff. Full Windows aggregate/client rebuild and Horizon-feature
Rust suite were **NOT RUN**; unchanged native components were exercised through
the existing Windows extension/oracle and frozen benchmark checker.
The checker passed **1,140 cases and 200 witnesses plus perturbations**; its
first invocation lacked `HORIZON_RESOURCES`, and the explicit-environment rerun
passed. `git diff --check` also passed.

Initial verification failures were resolved: missing installed package metadata
in the fresh worktree was supplied from the existing installation; the first
worker fixture lacked `worker.lock`; running two trainers in one interpreter
hit Torch's one-time interop-thread initialization, so cases now use isolated
headless interpreters. The rejected rename experiment is recorded above.

## Remaining limits and next action

No background publisher, retention/disk reservation, swarm, console-launch or
checkpoint-provenance redesign. Publication is synchronous; retry count and
sleep are bounded, but kernel/filesystem call latency is not time-limited.
If the filesystem also blocks required checkpoint/state writes, the worker
cannot promise successful finalization and must fail visibly. If 1177 recovery
is itself denied, the previous bytes survive in the reported backup, but the
head name can remain unavailable until manual recovery. Crash/power-loss
durability and interrupted-process startup reconciliation remain outside R1a.
Latest and Best are independently valid commits, not a cross-file transaction;
failure between them may leave a newer Latest and older Best. Retry repairs
that promotion when possible; exhaustion retains the valid heads without
skipping ahead in the feed. Optional replay archival roles after disable are
unavailable, while episode/update/evaluation/checkpoint journals remain required.

Review this focused change and, separately, authorize interactive replay testing
when ready. R1a stops here; no later remediation milestone is implemented.
