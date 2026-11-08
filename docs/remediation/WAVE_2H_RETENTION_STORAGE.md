# Wave 2H — Bounded replay retention and storage reliability

Wave 2H addresses A05-02, A05-06 and the publication/reconciliation portion of
A03-09. It starts at Wave 1 integration commit
`6d8eba5d028614687b91b9f0400a9c7f8f6118d9`.

## Policy for new runs

`scripts/overnight.py` writes `replay_retention` version 1 into `config.json`
for every new run, including a new run launched from a parent checkpoint.
Runs configured before this wave keep their legacy reader and publication
contracts. Retention only deletes training replay files owned by the current
worker in its fresh run directory.

| Budget or reference | Version 1 policy |
| --- | --- |
| Rolling attempt history | Last 32 episode numbers relative to the most recently published attempt. `--record-attempts` enables the live Latest/Swarm feed. Without the feed, training captures are Best improvements and selected successes. |
| Best and Latest | Protect both current head traces and their immutable manifests, even outside the rolling window. Release a superseded Best when it has aged out and has no other protection. |
| Selected successes | Pin the first four successfully published training successes and journal their digests. Later successes can remain through the rolling window or a head. |
| Evaluation archive | Pin up to 256 explicitly archived evaluation representatives, one per evaluated checkpoint when admission succeeds. Further or oversized captures leave the evaluation metrics and checkpoint intact and record `best_attempt_archived: false`. |
| Size per artifact | Up to 1 MiB per trace and 16 KiB per manifest or head. |
| Total replay storage | At most 295 trace files, 338 replay-related files, and 311,050,240 logical bytes (296.64 MiB). These conservative ceilings include 39 training slots, 256 evaluations, 39 attempt manifests, two heads and staging. A training slot is reserved for admission before eviction. |
| Staging | At most two files and 1 MiB of logical staged payload. A Windows head replacement can briefly hold a candidate and a previous-head backup, both metadata-sized. Failed staging cleanup stops optional publication before another temp can accumulate. |
| Queue | Zero entries and bytes. Publication is synchronous. There is one serialized candidate at a time and no queue to drain on cooperative stop. |
| Free disk | Require 512 MiB free plus 2 MiB admission headroom before each new optional recording. The extra space covers its trace, metadata, journal entry and allocation overhead. A low-space sample drops that capture and is rechecked on the next eligible capture. |

The count and byte ceilings apply to owned replay names and staging, independent
of run length. Checkpoints, required episode/metric journals and state remain
scientific records. They have separate lifetimes from replay retention and can
continue to grow. The reserve is an admission check on the destination volume.
It cannot reserve capacity against other processes or guarantee that required
records will fit after sustained required growth. An external reader can hold
filesystem blocks alive briefly after retirement. The native reader bounds
what it opens and holds.

## Capture, playback and interruption

- Completed native batches still supply the same episode frames and metrics.
  Training summaries and PPO updates keep the same inputs and ordering. Managed
  Best ranks successfully captured attempts separately from the metric for the
  best training attempt, so reserve drops do not prevent future Best recovery.
- The writer validates a completed training recording, serializes it once,
  hashes those bytes, creates the immutable trace and manifest, then updates
  Latest and, when applicable, Best. Windows uses no-clobber rename for a new
  immutable file and retains Wave 1's recoverable head replacement. Existing
  immutable files are reused only after exact byte and file identity checks.
  Evaluation roles reuse the accepted representative's trace and digest.
- Each head is independently complete. An interruption between Latest and
  Best can leave a newer valid Latest and an older valid Best. Retirement
  starts after head replacement and protects both heads, the pinned successes
  and every accepted evaluation replay. A shared reader can finish a trace it
  already opened. A stale reader that has yet to open a now-retired trace can
  move to the next head on its next poll.
- Managed manifests add a retired-through episode and a 32-bit presence mask,
  where bit 0 denotes the head. Native Swarm retains its eight-attempt read
  window. It advances over the old prefix and explicit gaps. A missing or
  corrupt file advertised by the mask remains a diagnostic. Latest and Best
  load their head directly. Trace SHA-256, course and geometry hashes, schema
  and frame checks, loaded-chunk checks, and replay-boundary switching stay
  in the reader. Historical manifests retain the original gap handling.
- In-process publication retries up to twice after eligible Windows errors,
  with a 10 ms delay per retry. A retry reuses the serialized candidate and
  checks any existing immutable bytes. WinError 1175 can retry, 1176 is terminal,
  and 1177 retains or restores the previous head using Wave 1's backup behavior.
  An exhausted storage error disables optional publication for that worker
  and records diagnostics in `state.json`. Reserve, size and archive-capacity
  drops count separately. Required checkpoint, state and journal failures
  still fail the worker.
- `python scripts/overnight.py reconcile RUN` takes the inactive worker lock
  and reports complete heads and references, orphan traces or manifests,
  retired leftovers, staging files, recoverable previous-head backups, and
  checkpoint ZIPs ahead of state or absent from the journal. It checks stored
  hashes and exits nonzero on corruption. An explicit `--restore-missing-heads`
  can restore a missing head in an interrupted or failed managed run only
  when a single backup verifies against the immutable manifest and trace.
  It moves the exact backup bytes into place. Orphan candidates and
  checkpoints are never promoted automatically, and completed or historical
  archives are outside repair scope. Checkpoint selection and deserialization
  remain outside this wave.

An unterminated journal tail, including a split UTF-8 code point, is uncommitted.
Malformed newline-terminated JSON or UTF-8 fails with the file and line number.
Publication gives atomic file visibility and exact byte validation. The run
is still a set of independently committed artifacts, with no multi-file
transaction or new power-loss flush guarantee.

## Reports and index

Reports stream complete journals and retain at most 512 sampled points per
series, the recorded best evaluation, the latest 512 checkpoints, and at most
512 replay timeline entries. Curves keep their first and last points. Reports
label capture omissions, show storage diagnostics and link to the source
journals. Reading journals and computing episode totals remain linear in their
size. `watch --attempt live_best` and `live_latest` use current heads, and exact
IDs can find retained feed entries or archived selections.

The archive index caps in-memory evaluation references and verifies replay
digests when the journal supplies one. For managed runs it hashes checkpoints
referenced by archived snapshots and current checkpoint heads, and checks
path/file structure for the other checkpoint rows. An explicit reconciliation
hashes all journaled checkpoints. Legacy indexing continues to validate all
checkpoint hashes. Warnings are bounded with an omitted-warning count.

## Windows measurements

The publication microbenchmark used the same local NTFS volume, CPython 3.12.14,
512 identical 129-frame M9a inputs per run, a Best at episode 1, and a Latest
update for each episode. It timed publication only, including validation,
serialization, writes, replacement, reserve checks and retirement. Input
generation and scratch cleanup were outside the timing window. Three
interleaved pairs compared the actual Wave 1 code extracted by `git archive`
with the managed writer. Each scratch publication stayed under 16 MiB and 1,100
files. OS cache state and background activity were uncontrolled.

| Publisher | Elapsed seconds, three runs | Median ms per attempt | Files / logical bytes after publication |
| --- | --- | ---: | ---: |
| Wave 1 | 17.180, 10.545, 8.953 | 20.60 | 1,026 / 9,213,233 |
| Managed | 6.848, 3.097, 3.608 | 7.05 | 68 / 514,712 |

Median writer time on this host fell 66%, including the cost of eviction.

A separate matched headless PPO pair used the diagonal-jump fixture, seed
20261107, eight environments, 2,048 optimized ticks, two sampled evaluation
episodes and the same pinned native binary. Total worker-plus-report time was
10.86 s for Wave 1 and 7.13 s for managed. Each run completed 27 training
episodes. Training episode and PPO update journals matched after removing
wall-clock timestamps and throughput fields. The single-pair wall times
include startup and report variability.

## Verification

- `scripts/setup.sh` and `scripts/verify.sh` passed in Git Bash with a
  worktree-local MSVC probe wrapper, explicit MSVC linker and isolated Cargo
  target. The default verifier exercised 33 Rust tests and tooling failure paths.
- `python -m unittest discover -s tests/archive -v` passed 46 tests covering 2,000 attempts,
  bounded storage, reader concurrency during retirement, protected heads and
  successes, evaluation capacity, reserve drops, WinError 1175 and partial
  Windows replace cases, a process exit after staging, retries after each
  immutable/head publication, verified backup restoration, journal framing,
  and preservation of historical evidence.
- `python -m unittest discover -s tests/ppo -p test_replay_recovery.py -v`
  passed six Windows tests. These included faults after checkpoint temporary
  save and journal append, fatal required persistence, a cooperative stop at
  4,096 optimized ticks under persistent WinError 1175, and a healthy
  2,048-optimized-tick managed PPO smoke with both heads and checkpoints
  reconciled. They used the existing pinned native extension copied into the
  isolated worktree, the existing read-only resource bundle and disposable runs.
- `cargo test --offline --manifest-path .local/native-reader/Cargo.toml`
  passed ten Windows tests in a disposable reader harness including the actual
  native replay, geometry and Windows file modules. Only the managed-root
  lookup was stubbed. The native and foundation build directories used about
  223 MiB and 810 files combined.
- The graphical fixture adaptations passed Python syntax compilation. Full
  client/graphics acceptance and a real disk-quota test were outside this
  headless pass. Disk reserve faults used a mocked free-space query.
