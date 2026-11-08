# Wave 2E — Secure resume, PPO compatibility, and physics provenance

Wave 2E addresses A01-01 and A03-01 in managed checkpoint selection,
A01-02 and A03-02 in headless physics provenance, and A03-03 in PPO restore.
The branch starts at Wave 1 integration commit
`6d8eba5d028614687b91b9f0400a9c7f8f6118d9`.

## Resume trust and selection

Use the managed CLI with an inactive local archive you control and whose
checkpoint origin you trust.

```powershell
.venv/Scripts/python.exe scripts/overnight.py resume $run --trust-local-archive --checkpoint-ticks 8 --seconds 30 --steps 8
```

Omit `--checkpoint-ticks` to use the latest published row. The number refers
to optimized ticks within the selected run. Zero selects its initial policy.
SB3's ZIP format can execute code during deserialization. The trust flag is
a user attestation. SHA-256 detects changes within that trust boundary.

- Resume derives the ZIP name from a nonnegative tick and validates every
  published journal row, including exact fields, unique JSON keys, lowercase
  digest, and monotonic accounting. The first row is tick zero. A final
  unterminated line remains unpublished under the historical journal contract.
- The journal cannot redirect the selected run or introduce another checkpoint
  path. The worker rechecks the selected row and the controller's provenance
  digest. The checkpoint opens by its derived name.
- POSIX opens each directory relative to a pinned directory descriptor and
  rejects symlinks. Windows opens each ancestor without following reparse points,
  pins it during lookup, and rejects junctions and reparse points, device path
  spellings, and remote drives. Both paths reject nonregular files and hard
  links. Journal, sidecar, and ZIP reads are bounded to 16, 4, and 256 MiB.
- The worker verifies the ZIP's digest over a private in-memory snapshot. The
  same bytes reach SB3 through a stream, so a subsequent rename, replacement,
  or write to the archived path cannot change the payload deserialized.
- The verified journal step agrees with the ZIP's model timestep and, for new
  checkpoints, the run-local optimized tick saved inside the ZIP.

## PPO compatibility

The worker loads the trusted ZIP before attaching the new environment. This
preserves the saved environment count for validation. The effective config and
the pinned SB3 defaults define the expected model. The worker compares spaces
and policy architecture, rollout length and environment count, minibatch and
epoch settings, constant learning rate and clip schedules, discount and GAE,
entropy and value coefficients, gradient clipping, advantage normalization,
and rollout buffer settings. New checkpoints carry action, observation, and
reward schema identifiers, which supplement shape checks.

The worker compares the restored optimizer class, named parameter-group
membership and options, Adam moments and their steps, cumulative model ticks,
and inherited optimization epochs. It rejects mismatches before policy
evaluation or training. In the Audit 3 reproduction, both sidecars declare
`n_steps=8`, and the trusted ZIP uses `n_steps=4`. Restore rejects it after
loading the checkpoint and before evaluation. The successful two-slot
regression inherits 8 model ticks and four Adam steps, then reaches 16 model
ticks and eight Adam steps after one child rollout.

Resume advances the seed and starts fresh native episodes, an empty rollout,
and new RNG streams. It restores policy and optimizer state with cumulative
counters. Bitwise continuation and restoration of partial rollout or episode
state are outside this contract.

## Physics manifest

The version 1 manifest records the effective file SHA-256 map from the worker's
private, temporary copy. Native `Resources` parses that copy into owned tables.
Training and evaluation share those tables. Managed custom course preflight
uses the same snapshot loader policy.

| Pinned loader path | Covered inputs |
| --- | --- |
| `HorizonResources::load` → `Assets::load` | `horizon-resources.json`, registry and air/fluid flags from `facts.json`, and `block-tags.json` |
| `collisions::load` | `cached-collision.nbt` is a consumed collision table despite its filename |
| `MotionResources::load` → `BlockFacts::load` | `block-behaviours.json`, `gameplay-facts.json`, and fluid facts derived from those inputs and the registry |
| Motion and landing | `attributes.json`, `movement-properties.nbt`, `block-tags.json`, and `landing-definitions.json` |
| `HealthResources::load` → damage catalog and tags | `player-float-ids.json`, `damage-catalog.json`, optional `damage-tags.json`, and effective JSON under each discovered `data/<namespace>/damage_type` and `data/<namespace>/tags/damage_type` |
| Prepared files | Horizon's root-bound HZDATA v2 index supplies damage folder bytes where active. Invalid or stale pack indexes use the loose folder, as does an explicitly disabled data file. The worker stages the selected entries as loose files and disables packed lookup while native code loads that snapshot. |

The manifest tracks the selected packed payload bytes rather than the
root-bound cache container. A cache regeneration that supplies the same
effective bytes preserves the manifest. Rendering assets and sprite caches,
client-only registry and behavior caches, and world-generation inputs are
outside the headless loader. The course world is constructed in memory
without a world pack overlay. Pinned native binary and source identities
remain separate provenance fields. A mismatching manifest fails before
native resource parsing or checkpoint deserialization.

The original bundle stays read-only to this workflow. Materialization
adds startup I/O and temporary storage. It captures the bytes consumed by
one worker and assumes trusted permissions on the scratch area. It does
not assert a transactional snapshot of a bundle being edited in place.
The managed manifest identifies headless simulation inputs. The graphical
client does not negotiate this fingerprint with the trainer.

## Historical compatibility

Pre-Wave 2E managed archives have a six-file resource fingerprint and may
lack checkpoint semantic and run-local tick tags. Resume requires both
`--trust-local-archive` and `--allow-legacy-physics` for this case. The exact
reviewed predecessor hashes for changed runner files and the unchanged
source hashes still gate compatibility, as do the original resource,
course, package, and native-binary checks. Actual PPO and Adam settings,
spaces, and cumulative ticks still undergo validation. A checkpoint without
embedded semantic tags relies on its trusted archive provenance for those
identifiers. A descendant records its own full resource manifest and
retains `legacy-partial` lineage. The original archive is read-only.

Other historical source, package, or native mismatches remain incompatible
with managed resume. Wave 1's historical evaluation catalog and its approved
native and Python input identities are separate. The catalog and the
historical evidence were preserved.

## Verification

Tests ran in this Windows worktree using a private venv and separate scratch
directories. The native extension and Python oracle and exporter used copies
of the verified Wave 1 builds. Wave 2E changes Python code only. The
installation used the checked-in lock with
`uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14`.
Set `PYTHONPATH=$PWD/python`, `HORIZON_RESOURCES=../resources/26.3`,
`PARKOUR_EXPORTER=$PWD/target/debug/parkour-benchmark.exe`, and private
`TEMP` and `TMP` for reproduction.

| Command or check | Result |
| --- | --- |
| Git Bash `scripts/setup.sh` and `scripts/verify.sh`, with the Wave 1 MSVC compiler probe adapter copied into the worktree | Passed. Setup, base Cargo checks and 33 tests, and tooling failure paths. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | 45 passed, including NTFS junctions, hard links, malformed rows, tick selection, digest and byte identity, and packed and loose resource projection. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | 67 passed, including 13 managed resume regressions and the Wave 1 historical evaluation suite. |
| `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | 19 passed. The existing Gymnasium render and close subchecks are disabled. |
| Production CLI `start --envs 2 --rollout 4 --eval-samples 1 --steps 8 --seconds 30`, then `resume --trust-local-archive --checkpoint-ticks 8 --steps 8 --seconds 30` | Fresh and resumed runs completed at 8 and 16 cumulative model ticks in a private experiment root. Resume without the trust flag exited 1. |
| Production CLI `start --course-file fixtures/courses/diagonal-jump.json --episode-ticks 4 --envs 2 --rollout 4 --eval-samples 1 --steps 8 --seconds 30` | Completed at 8 model ticks with default M9a action v5, observation v4, and reward v4. |
| Production CLI `resume --trust-local-archive --allow-legacy-physics --steps 8 --seconds 30` on a trusted scratch copy of the Wave 1 integrated worker run | Completed with 4,096 inherited model ticks and `legacy-partial` lineage. |
| Git Bash `scripts/verify.sh --horizon` | Passed. 70 Rust tests, one ignored opt-in throughput test, and tooling failure paths. |

Native shell setup used these commands with the copied MSVC probe adapter.

```powershell
. ./scripts/windows-common.ps1
Enable-NativeBuild
$env:CC = "$PWD/.local/wave2/msvc-cc"
$env:CC_x86_64_pc_windows_msvc = (Get-Command cl.exe).Source
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = (Get-Command link.exe).Source
& 'C:/Program Files/Git/bin/bash.exe' scripts/setup.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh
& 'C:/Program Files/Git/bin/bash.exe' scripts/verify.sh --horizon
```

The first archive pass exposed a changed Windows course-reader exception type.
The next pass exposed a changed hard-link error message. Both were corrected
and the complete archive suite passed afterward.

Adversarial archive tests use dummy bytes and loader spies. Tests that
deserialize use trusted checkpoints from short runs or preserved trusted
fixtures. Verification is headless and bounded to the stated test budgets.
