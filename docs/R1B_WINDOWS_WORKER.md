# R1b — Native Windows worker lifecycle repair

Scope: A01-11, A05-03 and A05-05, with Audit 4's lifecycle and publication
evidence kept distinct. Base revision: `dbf0692`, branch `fix/windows-worker`.
Implementation and headless verification are ready for user review; acceptance
remains pending. No replay, checkpoint, reward or physics implementation changed.

## Decisions and resulting behavior

The Windows child now executes `sys._base_executable` directly. It receives
`__PYVENV_LAUNCHER__=sys.executable`, the same environment-selection variable
used by the pinned CPython 3.12 venv redirector. This preserves venv site-packages
without adding an intermediate launcher. The worker checks its effective
`sys.prefix` before acquiring locks or acknowledging readiness.
[CPython redirector](https://github.com/python/cpython/blob/3.12/PC/launcher.c)
and [path initialization](https://github.com/python/cpython/blob/3.12/Modules/getpath.c)
define this mechanism. The internal CPython dependency is intentional and must
be reverified when changing the pinned Python version.

`DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`
(`0x01000208`) applies to the actual interpreter. A restrictive enclosing job
causes launch failure instead of silently retaining a controller lifetime
dependency. [Windows creation flag semantics](https://learn.microsoft.com/en-us/windows/win32/procthread/process-creation-flags)
require that a job permit breakaway.

The existing byte-range ownership contract remains compatible with Python and
native observers. The child retries transient exclusive observer locks until a
shared 15-second monotonic startup deadline or cancellation. It keeps every
acquired lock open through the worker's entire lifetime. The managed controller
transaction still serializes competing starts throughout handoff. Windows
`latest.json` publication now happens after readiness; failed launches preserve
the previous selected run.

Readiness contains both a random launch ID and the actual interpreter PID. The
parent matches both against its launch attempt and retained `Popen` process
handle, while checking for early process exit. A PID or a ready-file's existence
alone cannot acknowledge startup. Failed or timed-out handoffs publish a stop
request, terminate/wait only the child created by this launch, and record failed
state. The worker independently enforces the deadline before training. Once
ready, cooperative stop and lock-based crash detection retain their contracts.

Files changed: `scripts/overnight.py`, `scripts/process_lock.py`,
`tests/archive/test_horizon_training.py`, `tests/archive/test_windows_worker.py`,
`tests/archive/windows_worker_fixture.py`, and this report. `horizon_training.py`
was inspected; its transaction and callback interface needed no change.

## Verification

Commands ran from `C:\Users\benyo\Documents\MinecraftAI\horizon-parkour-rl-fix-worker`.
All process tests use temporary roots, a real temporary venv and a bounded
stand-in for the training body. They exercise production launch, readiness,
locking, controller and stop paths without PPO or Minecraft.

```powershell
& ../resources/python/cpython-3.12.14-windows-x86_64-none/python.exe -m venv --without-pip .venv
$env:UV_PYTHON_INSTALL_DIR = 'C:\Users\benyo\Documents\MinecraftAI\resources\python'
& C:/Users/benyo/.local/bin/uv.exe sync --locked --no-install-project --inexact --group ppo --python 3.12.14
& ./.venv/Scripts/python.exe -m unittest discover -s tests/archive -v
& ./.venv/Scripts/python.exe tests/archive/windows_worker_fixture.py dependencies
. ./scripts/windows-common.ps1
Enable-NativeBuild
& cargo fmt --all -- --check
& cargo test --locked
& 'C:/Program Files/Git/bin/bash.exe' scripts/setup.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh
git diff --check
```

| Check | Result |
| --- | --- |
| Venv setup / locked Python dependency installation | Exit 0; 27 dependencies installed in this worktree. |
| Complete archive suite | Final run: exit 0, **25/25**, 6.939 seconds. Includes nine Windows lifecycle tests and the existing controller/archive regressions. |
| Console and environment | Ready interpreter PID equals the launched process PID. `GetConsoleProcessList` returns 0; `GetConsoleWindow` returns 0. Venv-only installed sentinel dependency loads successfully. |
| Repeated launch, duplicate and cooperative stop | Three consecutive unique runs; duplicates rejected; each child exits 0; stopped heartbeat and both locks available. |
| Deterministic observer handoff | Parent unlocks, observer acquires, child attempts acquisition twice while observer holds it, then observer releases. Child becomes ready and stops normally. No sleep-based ordering assumption. |
| Original race negative control | Restoring the old one-shot lock acquisition inside the fixture under the same held observer lock produces child exit 1, no readiness and failed/inactive state. This is an expected failure asserted by a passing regression test. |
| Failure / wrong ready identity / timeout | Pre-ready child exit and a ready file with correct PID but wrong launch ID are rejected. Timed-out child is reaped, prior selected run preserved, failed state and released locks verified; next launch succeeds. |
| Worker-side cancellation/deadline | Both a stop request and an expired deadline abort a held-lock handoff before readiness/training, with failed/inactive final state after observer release. |
| Abrupt termination / recovery | Only the test's retained child handle is terminated. Persisted running heartbeat becomes interrupted/inactive through production status logic; locks release and restart succeeds. |
| Launcher/controller exit | Real venv launcher and controller exit; worker heartbeat continues advancing. Subsequent cooperative stop exits 0, verified through a retained OS process handle. |
| Job lifetime | Disposable controller's kill-on-close job exits; breakaway worker continues advancing and subsequently exits 0 on cooperative stop. A job without breakaway permission rejects launch with WinError 5, no ready/latest publication and failed/inactive state. |
| Installed production dependencies | Direct detached runtime imports NumPy 2.4.2, Torch 2.9.1+cpu, Gymnasium 1.2.3 and SB3 2.7.1 from this worktree's venv, with no console attached. |
| Rust checks | `cargo fmt --all -- --check`: exit 0. Native MSVC `cargo test --locked`: exit 0, **33/33** integration tests. |
| Required shell setup and verifier | Both exit 1 at the Unix compiler probe: `cc: command not found`. Consequently `scripts/verify.sh` did not reach its checks. |
| Diff whitespace | `git diff --check`: exit 0. |

Intermediate harness runs encountered transient WinError 2/32 heartbeat opens
under 50 Hz replacement, and initially omitted process-query permission when
checking an external worker exit code. The final harness bounds retries of only
missing/sharing heartbeat reads and requests query permission on its own process
handle. No production publication/reader files were changed to address those
separate issues.

## Limitations and next action

The tests substitute the training body; they establish worker process semantics,
not PPO checkpoint/replay durability or long-running training quality. No game,
desktop automation, console-close UI, overnight training, host shutdown/logoff or
sleep test ran. The console assertion and disposable job test cover the requested
headless lifecycle mechanism. The full Windows feature/build verifier was not run;
the Unix verifier cannot pass its compiler prerequisite on this host. The Windows
setup wrapper was not run because it writes shared parent-directory launchers;
local venv provisioning and native build-environment setup were run explicitly.

Observers still use the existing brief exclusive liveness probes; their lock alone
is not proof of a worker identity. Continuous or abandoned contention beyond the
15-second handoff budget is a startup failure, with cancellation and cleanup.
Existing transient heartbeat-read/publication behavior remains outside R1b.
The detached runtime must be reverified for another Python version or enclosing
job policy. No unrelated worker was enumerated, stopped or controlled.

Recommended next action: review this focused commit and accept R1b separately
from replay-publication work. No merge or branch integration was performed.
