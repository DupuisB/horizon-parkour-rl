# R2a — Historical PPO evaluation integrity

Status: implemented for review; user acceptance is pending. Scope is the M6a
`train-ppo.py train/evaluate` workflow and its regression tests (Audit 3 A03-04).
Managed workers, replay publication, specialized M6b evaluators and frozen evidence
are unchanged.

The original evaluator accepted an edited `config.json` if resource and schema
version checks passed. It could therefore publish a different layout or horizon
under an unchanged checkpoint identity.

New training metrics now save an evaluation binding containing the selected step
and checkpoint SHA-256, the complete training/evaluation config, task, canonical
course JSON hashes, action and observation versions, Horizon and manifest pins,
resource hashes, source/lockfile hashes, package versions and loaded native binary
SHA-256. The config includes episode limits, fall criteria, shaping settings,
ordered course selection, evaluation counts and seeds. Source hashes bind semantic
implementations as well as version numbers; equal-sized action spaces do not imply
compatibility. Source line endings and JSON formatting are normalized.

Evaluation verifies this binding before constructing evaluation suites or invoking
SB3's checkpoint loader. Results contain the complete effective protocol, its
identity, source identity, checkpoint digest and step. No incompatible original
protocol is silently accepted. These checks establish consistency of trusted
artifacts; they do not make untrusted SB3/cloudpickle checkpoints safe to load.

## Legacy compatibility decision

`fixtures/historical-evaluation-protocols.json` is a reviewed compatibility catalog
for all 21 saved M6a checkpoints present at base commit
`dbf06924de662bf086ae2b59318b8dcb925ecb41`: M6a2, M6a3, M6a4, M6a5 and M6a6.
It records each archived checkpoint digest, step, complete canonical config and
provenance hash, exported course hashes, and the approved current implementation
and package contract. It was populated from the trusted tracked archive files and
courses exported from the checksum-pinned M5b2 manifest using the prepared project
benchmark executable. It does not modify an archive. Disposable copies work at any
path. Known checkpoint digests always use this catalog even if their metrics have
an added replacement protocol.

Legacy archives did not record native binary hashes. Their explicit compatibility
rule requires exact approved source, lockfile, package, schema, resource, config,
provenance and geometry matches, but permits a trusted native build of that source
on the prepared platform. This is not a claim of historical binary identity or
cross-platform bitwise reproducibility. New bindings additionally require the exact
native binary. Unknown old checkpoints without saved bindings fail closed; enrolling
another archive/build requires a reviewed catalog change. Do not regenerate the
catalog to bypass an unexplained mismatch. Specialized M6b protocols remain in their
existing entry points.

## Intentional transfer

Keep the source run untouched. Supply a separate configuration and nonempty name:

```text
python scripts/train-ppo.py --exporter <benchmark-executable> evaluate <run> <step> <new-output.json> --transfer-config <transfer.json> --protocol-name <descriptive-name>
```

Both options are required together. The original source binding must still pass.
The action version cannot be reinterpreted for transfer. Courses retain the pinned
training/validation split restrictions; the reserved evaluation split stays closed.
Output is explicitly `kind: transfer`, with the user name, effective config and
geometry, a distinct protocol digest, and the original source identity. No source
config, checkpoint or old result is overwritten.

## Verification

Working directory for all commands:
`C:\Users\benyo\Documents\MinecraftAI\horizon-parkour-rl-fix-evaluation`.
The prepared Windows Python runtime and benchmark binary were reused read-only;
the native extension and benchmark were copied into this worktree's ignored build
areas. Python used `PYTHONPATH=<worktree>\python`,
`HORIZON_RESOURCES=C:\Users\benyo\Documents\MinecraftAI\resources\26.3`, and
`PARKOUR_EXPORTER=<worktree>\target\debug\parkour-benchmark`.

- `wsl -d FedoraLinux-44 --cd /mnt/c/Users/benyo/Documents/MinecraftAI/horizon-parkour-rl-fix-evaluation bash scripts/setup.sh`: passed Rust 1.99.1, compiler/linker and pinned Horizon checks.
- `wsl -d FedoraLinux-44 --cd /mnt/c/Users/benyo/Documents/MinecraftAI/horizon-parkour-rl-fix-evaluation bash scripts/verify.sh`: passed setup, metadata, formatting, check, clippy, 33 Rust integration tests and tooling failure paths.
- `..\horizon-parkour-rl\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v`: 10 tests passed. Unchanged M6a2 inference exactly reproduced all archived evaluation metrics. Changed geometry with the same ID, course selection, horizon, equal-shaped v2/v4 semantics, task, seed, checkpoint bytes/digest, and native runtime binding reject before a loader spy runs. Named one-tick transfer is distinct; unlabeled transfer rejects. The production recorder also saves and validates a scratch re-save of a trusted checkpoint without optimization.

- `..\horizon-parkour-rl\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -v`: all 50 tests passed in 56.629s. The final focused rerun passed all 10 tests. No failed or skipped tests. Logs are in the worktree-only `.local/ppo-final.log` and `.local/focused-final.log`.
- `git diff --check`: passed after normalizing new documentation line endings.

No graphical commands, long experiments, worker changes or archive rewrites were
performed. The base verification command omits Horizon-feature Rust tests; native
behavior is exercised by the PPO suite using the prepared Windows extension.
Recommended next action: review this focused commit and accept or request changes
to R2a. Do not merge or begin another milestone automatically.
