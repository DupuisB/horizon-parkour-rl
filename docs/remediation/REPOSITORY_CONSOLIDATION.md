# Repository consolidation

November 7, 2026 (America/Toronto). The original `horizon-parkour-rl`
checkout is the authoritative local worktree. Its verified project source
is `7b4efa6c66e700b94c0a5631bef3a7b8f1cd8795`. The final `main` revision
is the commit that adds this report. `git log -1 --format=%H --
docs/remediation/REPOSITORY_CONSOLIDATION.md` identifies that commit, and
the exact post-commit revision is recorded in the external `final-state.txt`.

## Initial inventory and cleanup

The main checkout began clean and two commits ahead of `origin/main`.
All registered worktrees had empty `git status --porcelain=v1
--untracked-files=all` output and empty staged and unstaged diffs. The
Git inventory included a detached Codex checkout and one local branch
without a worktree. The worktree names below are under
`C:/Users/benyo/Documents/MinecraftAI` unless a different path is given.

| Initial branch | Exact initial HEAD | Initial worktree | Disposition |
| --- | --- | --- | --- |
| `main` | `6d8eba5d028614687b91b9f0400a9c7f8f6118d9` | `horizon-parkour-rl` | Kept |
| `audit/05-performance` | `54e4b03eb464017cbce9e7427d19132df7d9f46a` | `horizon-parkour-rl-audit5` | Worktree removed, branch deleted |
| `codex/native-windows` | `a5f8f8b6e0460bfcc5255b9085380a74e4b002b7` | None | Branch deleted |
| `codex/r1a-replay-recovery` | `473df08e9df1912c03453d8ef3bde31a92657671` | `horizon-parkour-rl-r1a` | Worktree removed, branch deleted |
| `fix/evaluation-integrity` | `9652e4b64183d0f0460b58eec1996ed7025c7d2b` | `horizon-parkour-rl-fix-evaluation` | Worktree removed, branch deleted |
| `fix/swarm-bounds` | `480f3c277191cc0f94bf4d0d2534462c12bf2a0f` | `horizon-parkour-rl-fix-swarm` | Worktree removed, branch deleted |
| `fix/windows-worker` | `4b76dcb0d7af7b13be2a70c0042da20891f48e10` | `horizon-parkour-rl-fix-worker` | Worktree removed, branch deleted |
| `integration/wave1` | `6d8eba5d028614687b91b9f0400a9c7f8f6118d9` | `horizon-parkour-rl-wave1` | Worktree removed, branch deleted |
| `integration/wave2` | `7b4efa6c66e700b94c0a5631bef3a7b8f1cd8795` | `horizon-parkour-rl-wave2-integration` | Worktree removed, branch deleted |
| `wave2/learning` | `2724663b24223bddecc8ca8296ed48d353ce8dd1` | `horizon-parkour-rl-w2-learning` | Worktree removed, branch deleted |
| `wave2/resume` | `03efeb5d25b121377a0b0c0c35b2b5e7b8564f56` | `horizon-parkour-rl-w2-resume` | Worktree removed, branch deleted |
| `wave2/retention` | `11a8ab54157a1de8183459d404dcec32ebb940d3` | `horizon-parkour-rl-w2-retention` | Worktree removed, branch deleted |
| `wave2/ux` | `fbbc5f2c052e71fcf425a3a5cc27e0df364f542b` | `horizon-parkour-rl-w2-ux` | Worktree removed, branch deleted |
| Detached | `253e3796dcb3337d3814196fbaf81f62adf9b2c0` | `C:/Users/benyo/.codex/worktrees/wave1/horizon-parkour-rl` | Worktree removed |

The branch table accounts for 12 local branch deletions and 12 worktree
removals. Each retirement passed an ancestry check against `main` and an
object lookup in the restored recovery repository. `git worktree remove`
was used without force. All branch deletions used `git branch -d` after
the worktrees were removed. There were no reflog-only commits or cleanup
blockers. The separate Horizon and baseline repositories are outside this
Git repository's worktree inventory.

## Recovery

The external recovery directory is
`C:/Users/benyo/Documents/MinecraftAI/hp-recovery-20261108T041015Z`.
It contains `project-before.bundle`, the complete pre-consolidation Git
ref inventory, worktree paths and statuses, reflog listings, and raw
verification logs. The bundle SHA-256 is
`90fabe3ca8584509121fda51a79e048d34fa288fdb2a14ab7cce0e5a5a22d4df`.
`git bundle verify` passed in a fresh bare repository. Fetching
`+refs/*:refs/*` reproduced all 18 inventoried refs at their exact object
IDs, and `git fsck --full --no-reflogs` passed in that repository.

Before worktree removal, all ignored content was moved into
`worktree-evidence/`, grouped by original worktree and relative path.
This preserved 262,028 regular files (72,598,110,529 bytes), including
logs, run data, checkpoints, Python environments, and build outputs.
The post-move inventory matched file IDs, sizes, timestamps, relative
paths, and three symlink targets. It also matched 1,154 content SHA-256
checks, including checkpoint, log, and native extension files. The main
checkout's prior extension and debug symbol file were copied separately
into `main-prebuild-extension/` before rebuilding. The first post-move
scan hit the Windows path length limit in a Cargo cache. The scan passed
using extended-length paths before any worktree was removed.

## Merge and source integrity

`git merge-base main integration/wave2` returned
`6d8eba5d028614687b91b9f0400a9c7f8f6118d9`. In the original checkout,
`git switch main` followed by `git merge --ff-only integration/wave2`
advanced `main` to `7b4efa6c66e700b94c0a5631bef3a7b8f1cd8795` without
conflicts. The resulting tree exactly matched the Wave 2 integration tip.
The consolidation report is the only tracked change after that tip.

All [five original audits](../audits) match their originating commits.
The [Wave 1 integration report](WAVE_1_INTEGRATION.md) and
[Wave 2 integration report](WAVE_2_INTEGRATION.md) are on `main`. The four
Wave 2 source tips are retained through the following merges.

| Remediation | Merge |
| --- | --- |
| [2E, trusted resume and physics provenance](WAVE_2E_RESUME_PROVENANCE.md) | `ba9073d0cfd8472e6e734ab67e987414c659bedf` |
| [2F, opt-in M9b](WAVE_2F_M9B_CONTROLS_REWARDS.md) | `d7a367e726f58078a6a0240778b8673b3583ec17` |
| [2G, world association and HUD](WAVE_2G_WORLD_HUD_UX.md) | `74d4ffc89df5d86f792b7c2d3a72b71618e324f7` |
| [2H, replay retention and storage](WAVE_2H_RETENTION_STORAGE.md) | `ac3d81794d2d341b1e922cd547283602a67dd029` |

The integration corrections at `e7ab806`, `b862da5`, `c59722b`, and
`94416a1` are all ancestors of `main`. Wave 1's replay publication,
Windows worker, Swarm bounds, and historical protocol fixes remain in
the source history and are exercised by the combined regressions.

## Verification

Checks used x64 MSVC, Rust `1.99.1-x86_64-pc-windows-msvc`, and Windows
CPython 3.12.14. The private environment was installed with `uv sync
--locked --no-install-project --inexact --group ppo --python <base-python>`.
`maturin develop --uv --release --locked` built the extension from
`main`. Python verification imported that new extension from `python/`.
Its SHA-256 was `c499f6616bc5fe5dbed22cf4fda8cd528e1f4d52323d0c115a816b5d82fb8d98`. The approved historical PPO evaluation used a separate export of `6d8eba5` with
the verified Wave 1 extension (`176536e6690e556d80a3466bb2a98cd9886670c90d1d4803ff9d98618fe994df`).

| Check | Result |
| --- | --- |
| Git Bash `scripts/setup.sh`, `scripts/verify.sh` and `scripts/verify.sh --horizon` with the MSVC probe adapter | **PASS.** Toolchain probe, locked metadata, Rust formatting, workspace checks, strict Clippy and tooling checks. Base 34 tests passed. Horizon 71 tests passed, one throughput test ignored. |
| `uv sync --locked` and `maturin develop --uv --release --locked` | **PASS.** Locked Windows Python dependencies and a freshly built release extension. MSVC reported import-library creation on stdout as a linker message. |
| `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs` | **PASS.** 16 native Rust files. |
| `cargo clippy --locked --all-targets --features python -- -D warnings` and `cargo test --locked --features python --lib python::tests` | **PASS.** Strict Clippy and one native interface fault-prefix test. |
| `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark` | **PASS.** Rebuilt all three verification tools. |
| `cargo test --locked --features viewer --bin replay-viewer` and `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` | **PASS.** Eight offline viewer tests and strict Clippy. |
| Staged Horizon `cargo test --locked --profile fast` with `--no-default-features --features serde_json/float_roundtrip` and `--test-threads=1` | **PASS.** 31 `m8` tests and one `replay::tests` test in the client. 50 `motion::tests` and one `sprint::tests` test in the client library. Render and client library `fast` optimization was set to 0 for correctness testing. The 22 copied overlay and fixture files match `main`. |
| `python -m unittest discover -s tests/archive -v` | **PASS.** 64 archive and controller tests, including Windows launch, save association, provenance and resume archive checks, retention, storage recovery, and reconciliation. |
| `python -m unittest discover -s tests/python -v` | **PASS.** 19 native-interface tests. The existing Gymnasium render and close subchecks were disabled. |
| `python -m unittest discover -s tests/ppo -v` | **PASS.** 80 tests, including required and optional replay persistence failures. The focused `test_resume.py` and `test_m9b.py` repeats passed 14 and 10 tests respectively. M9b checks included buffered controls, trajectory witnesses, and finite-horizon targets. |
| `test_historical_evaluation.py` with approved Wave 1 source and extension | **PASS.** 10 tests, including the exact M6a2 evaluation and the named one-tick transfer. |
| `test_historical_evaluation.py` on `main` | **PASS.** Eight compatibility checks. **EXPECTED REJECTION** for both the approved original and labeled transfer under the integrated executable-input map, before SB3 deserialization. The ten-case suite passed. |
| Standalone replay-reader `cargo build --locked --offline` and Clippy using the three existing documented lint allowances, then `python tests/integration/replay_contract.py <reader>` | **PASS.** Legacy and 2,000-attempt managed publishers interoperated with the native reader. Verified save routing, rolling retention, pinned Best, Latest, bounded Swarm reads, reserve admission, and recovery across a missing and a corrupt intermediate entry. |
| Replay reader `archived` and `experimental` against preserved v4 and v6 traces | **PASS.** Archived v4 opened, replayed to success at tick 38, and rewound. Standalone v6 decoded. **EXPECTED REJECTION** of v6 by the managed reader. |
| `python scripts/overnight.py start --root <disposable> --custom-profile m9b` | **EXPECTED REJECTION.** Exit 2 before allocating a run. |
| `python tests/integration/wave1_worker.py <external-recovery>/worker-smoke` | **PASS.** Authenticated headless Windows start, two optimized rollouts totaling 4,096 ticks, optional publication failure survival, and save-scoped cooperative stop. **EXPECTED REJECTION** without archive trust. Trusted resume restored the parent policy and Adam state exactly and ran another 2,048 ticks. Both runs used M9a. Reconciliation passed and no test worker remained. |
| Rebuilt `parkour-benchmark.exe check benchmark/m5b2-v1` | **PASS.** 1,140 cases, 200 stored witnesses, and their perturbation sample. |
| Historical SHA-256 inventory, tracked checksums and catalog, benchmark tree, and original Horizon pin and status | **PASS.** See the integrity results below. |
| `python scripts/verify-migration.py` | **FAIL.** Stopped on the pre-existing generated `horizon-data.bin` mismatch. The independent exhaustive sweep **PASS** confirmed precisely the two documented generated-cache differences and verified the archived originals. |
| Graphical Minecraft, desktop and input acceptance, cold setup, full upstream suite, and optional throughput measurement | **NOT RUN.** Headless consolidation scope. |
| Real storage exhaustion, endurance, overnight or comparative training, and new M9b training runs | **NOT RUN.** Storage faults were exercised by the bounded automated regressions. |

## Historical data and reference checkout

All 39,576 paths and SHA-256 values in the Wave 1 inventory of `experiments/`,
`artifacts/`, and `benchmark/` match. The tracked benchmark, fixtures,
experiments, and prior evidence match the Wave 1 baseline tree. The
`benchmark/m5b2-v1` Git tree is `4f725ff960ba7a43d227f24b2bbb557deaf6ec89`
and matches its introducing commit. The benchmark manifest SHA-256 is
`98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c`.
All 202 tracked experiment checksum entries, 21 historical catalogued
checkpoint bindings, and six baseline physics resource fingerprints match.

The strict migration verifier failed on a previously documented generated
cache mismatch. A complete follow-up sweep matched 57,156 of 57,158
migration manifest entries. `resources/26.3/horizon-data.bin` and
`resources/26.3/horizon-sprites.cache` match the live hashes recorded by
Audit 1. Their original bytes in `migration/data-1.tar` match the migration
manifest. Both live caches and the transfer archives were preserved.

The original Horizon checkout was read-only and remains clean at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`. M9a remains the managed
default with action v5, observation v4 and reward `m1_goal_distance_v4`.
M9b remains opt-in. The bounded PPO fixture was run solely for integration
verification. No model, reward, action, observation, or training-policy
development was performed.

## Remote

`git ls-remote --symref origin HEAD 'refs/heads/*'` showed only
`refs/heads/main` at `253e3796dcb3337d3814196fbaf81f62adf9b2c0`.
Local `main` is 27 commits ahead and zero behind after this report.
No remote refs were changed.
