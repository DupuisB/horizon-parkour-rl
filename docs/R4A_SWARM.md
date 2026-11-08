# R4a — Bound and recover live Swarm playback

Scope: A01-06, A04-05 and A05-01, on `fix/swarm-bounds`. This changes only
the native live replay consumer and its tests. User acceptance is pending.

Changed files: `native/parkour-ai/best_files.rs` (bounded sampling and skip
cursor), `best_loop.rs` in the same directory (ownership, playback budgets,
retries and diagnostics), `replay_geometry.rs` (cached validation cost and
test ownership probe), and this report. No new runtime dependencies.

## Limits

These are fixed constants in `native/parkour-ai/best_files.rs`, deliberately
independent of archive size and producer speed. They can be changed together
with the resource assertions; there are no environment-dependent defaults.

| Resource | Swarm limit |
| --- | ---: |
| Attempt references examined per poll, including the head | 8 |
| Trace input per attempt | 1 MiB (plus one sentinel byte to reject oversize input) |
| Trace input per poll | 8 MiB, plus at most 8 sentinel bytes |
| Queued recordings | 16 |
| Simultaneously visible ghosts | 8 |
| Current + queued source-byte accounting | 16 MiB |
| Current + queued validated replay frames | 16,384 |
| In-flight poll results | One worker; at most 8 recordings / 9,608 frames |
| Playback + worker validated frames | 25,992 |
| Playback + worker source-byte accounting | 24 MiB |
| Geometry validations per adoption cycle | At most 8 complete candidates |
| Live block reads per adoption cycle | At most 65,536 |
| Block + chunk host queries per adoption cycle | At most 131,272 |
| Failed geometry validations before dropping an attempt | 3 |

The existing maximum remains 1,200 ticks / 1,201 frames per validated attempt.
The queue and visible limits also bound tick, chunk-monitoring and rendering
work. Rendering uses the existing shared ghost model and at most eight poses.
Eight fresh attempts keep each poll and render group small; the queue permits
two short future groups, with byte/frame budgets taking precedence for long
attempts. The cell budget permits at least two maximum-size course-plus-clearance
validations per cycle. The frame budget fits eight maximum-length visible
ghosts and several replacements, avoiding a full-current-group deadlock.

Source-byte accounting charges each retained decoded replay its original trace
length; it is not a process working-set limit. Raw trace strings are released
after parsing. One worker additionally owns a bounded 4 MiB course input,
metadata reads of at most 16 KiB each, and one trace parse at a time. Invalid
JSON is byte bounded even before frame validation. Parsed vector capacity,
course maps, temporary parsing allocations and geometry storage are additional
to the source-byte ledger, but cannot grow with the feed: there are at most
24 retained playback candidates and eight worker candidates. Each course box
has at most 16,384 cells, each clearance has at most 16,384 extra cells, and
course geometry is shared within a poll. No replay frames or geometry are
cloned when a poll result transfers into playback.

The geometry budget counts all possible block reads, including overlapping
course boxes. A cost is cached when the course geometry is constructed.
Complete chunk checks still precede every validation. Per adoption, chunk
queries are also bounded by 65,536 + 8 × 25: extra chunk references cannot
outnumber extra cells, and a 64-block course side spans at most five chunks.
No partial validation permits adoption. The limits bound algorithmic work,
not operating-system I/O latency or a server-frame deadline.

## Recovery and ordering policy

- A fresh Swarm starts at the current head, preserving the existing behavior.
  Subsequently, a poll selects the newest eight unseen attempt numbers in
  ascending order. Older unseen attempts are counted as skipped without
  opening their files or enumerating the directory. This is a live view;
  archive completeness is not promised.
- Missing manifests, wrong episode numbers, corrupt traces, hash failures,
  oversized traces and invalid clearance skip that individual attempt for
  this session. The successful batch carries a separate examined-through
  cursor, including when every selected attempt failed. The next poll does
  not reread that failed range. Repairing an older skipped artifact does not
  rewind the cursor. Restarting the mode samples the current head again.
  After repairing that head or loading its chunks, rerun
  `/parkour latest swarm loop` to explicitly retry it.
- A missing/malformed head or invalid frozen course prevents sampling that
  poll. It never advances an unauthenticated cursor. A later valid head is
  still reachable; the bounded window does not depend on reading the bad
  intermediate head again. Already visible poses remain intact.
- When count, byte or frame budgets fill, evict the oldest queued recording
  first. Current ghosts stay visible until a boundary or invalidation. The
  budget leaves room for a new maximum-length attempt alongside eight
  maximum-length current ghosts, so the active group cannot monopolize it.
- At a boundary, validate ascending queued attempts within the count and cell
  budgets, defer the rest, then start the accepted group together at tick zero.
  A geometry failure stays queued for up to three failed validations, then
  is skipped. It may be evicted sooner by a newer record. Missing chunks do
  not trigger block reads and are never kept loaded by playback. Block edits
  and chunk unloads still remove affected visible ghosts before rendering.
- Per-attempt failures, overload windows, queue evictions and exhausted
  geometry retries are logged. The Swarm HUD/status shows cumulative skips,
  the examined-through cursor, queued count and visible count, plus the most
  recent sampling/geometry error. These counters reset when the mode restarts.
- Stop releases current/queued ownership immediately. At most one existing
  worker may finish its bounded sample. Its request generation prevents
  adoption into a stopped or restarted mode; its joined result is dropped.

Best and Latest retain one queued and one visible recording, their existing
4 MiB per-file limit, terminal-boundary coalescing, repeat behavior and invalid
update behavior. All modes keep guarded paths, manifest checks, course and
trace SHA-256 verification, supported replay schemas, exact frame ordering,
terminal agreement, complete live geometry validation and chunk safety.

## Verification

The native `m8c3_tests` exercise a real 10,000-manifest temporary feed, a
missing intermediate manifest, corrupt intermediate and head traces, an
oversized trace, and rapidly advancing heads. Assertions cover eight examined
references, ascending surviving IDs, skipped cursors and zero rereads at the
same head. Other tests cover 10,000 short candidates, byte/frame ownership
ceilings, release of evicted geometry, exactly 65,536 real block reads in one
adoption cycle, unavailable chunks, eventual retry exhaustion, synchronized
tick-zero adoption, Best/Latest regressions and stop/restart during a gated
poll with a weak ownership probe proving release of the stale result.

Builds, logs and test temporary files use `.local/r4a` in this worktree. The
native stage is a disposable archive of the pinned Horizon commit with the
existing project overlay; the Horizon reference checkout is read-only.
No graphical client, desktop automation or training is launched.

### Setup and base verification

PowerShell environment for native builds:

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:CARGO_BUILD_JOBS = '2'
$env:TEMP = "$PWD/.local/r4a/tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
```

`& 'C:/Program Files/Git/bin/bash.exe' scripts/setup.sh` initially exited 1
because Git Bash has no `cc`. `scripts/verify.sh` initially stopped at the
same check. A scratch compiler adapter at `.local/r4a/msvc-cc` translates the
setup probe's `input -o output` arguments to the installed `cl.exe`, using
`cygpath -w`, explicit `/Fo` and `/Fe` paths, and `MSYS_NO_PATHCONV=1`.

With `CC` set to that adapter, setup passed (Rust 1.99.1, C compiler/linker,
read-only Horizon pin check). The first adapted verifier exited 101 because
Git Bash selected its POSIX `link.exe`. Selecting MSVC explicitly fixed it:

```powershell
$env:CARGO_TARGET_DIR = "$PWD/.local/r4a/base-target"
$env:CC = 'C:/Users/benyo/Documents/MinecraftAI/horizon-parkour-rl-fix-swarm/.local/r4a/msvc-cc'
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = (Get-Command link.exe).Source
& 'C:/Program Files/Git/bin/bash.exe' scripts/setup.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh
```

Final base verification: exit 0; metadata, formatting, all-target check,
Clippy with warnings denied, 33 tests and tooling failure-path tests passed.
Log: `.local/r4a/verify.txt`. This is the default base verifier, without
`--horizon`; it does not itself compile the native mod.

### Independent non-graphical logic probe

The scratch `.local/r4a/harness` compiles the actual source modules for course,
authoring, replay, guarded Windows files, geometry, best files and best loop.
Only the unused game-host entry points and training-root utility boundary
are adapted; file reads, replay parsing, geometry and playback tests are real.
It is a fast diagnostic probe, not a substitute for the staged native build.

```powershell
$env:CARGO_TARGET_DIR = "$PWD/.local/r4a/base-target"
cargo test --offline --manifest-path .local/r4a/harness/Cargo.toml -- --test-threads=1
cargo clippy --offline --locked --manifest-path .local/r4a/harness/Cargo.toml --tests -- -D warnings -A clippy::manual_range_patterns
```

19/19 tests passed, including all stress/ownership cases, in 13.84 s (debug).
Clippy passed with the one existing `replay_files.rs:218` manual-range-pattern
lint suppressed on the command line. The preceding unsuppressed invocation
exited 101 for that unchanged pattern; no source exception was introduced.
Log: `.local/r4a/logic-probe.txt`.

After strengthening the oversized case to use valid JSON and its matching
SHA-256 (so size is the sole rejection reason), the targeted command
`cargo test --offline --locked --manifest-path .local/r4a/harness/Cargo.toml swarm_bounds_ten_thousand -- --test-threads=1`
passed 1/1 in 11.26 s. The final probe Clippy invocation also passed.

### Native integration verification

```powershell
python scripts/stage-windows.py
cargo test --locked --profile fast --manifest-path .local/windows/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml --target-dir .local/r4a/target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip m8 -- --test-threads=1
```

Final native result: **25/25 passed**, exit 0, in 10.73 s. This includes the
new stress tests and existing guarded-file, archive, geometry and replay-session
tests. The full cold dependency build completed first; the final refreshed
mod build reused those private artifacts and took 23.20 s. The actual pinned
Horizon types and API compiled successfully. Log: `.local/r4a/native-tests.txt`.

Final formatting and patch hygiene also passed:

```powershell
rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/best_files.rs native/parkour-ai/best_loop.rs native/parkour-ai/replay_geometry.rs
git diff --check
```

Graphical acceptance, GPU/frame-time measurements, full headless Horizon/Python
verification and training are outside this milestone's non-graphical replay
checks. No Windows provisioning script was run: it writes shared SDK/wrapper
locations outside the requested worktree. Existing installed MSVC/SDK tools
were used read-only. No archive retention or producer changes are included.
