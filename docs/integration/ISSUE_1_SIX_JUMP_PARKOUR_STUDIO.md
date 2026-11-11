# Issue 1 integration report

November 11, 2026 · Windows x86-64 MSVC and the preserved Fedora WSL2 runtime

[GitHub issue #1](https://github.com/DupuisB/horizon-parkour-rl/issues/1)

## Git inputs

| Ref at preflight | Commit | Tree |
| --- | --- | --- |
| `main` | `ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0` | `93bd4d06dff2171dfaaa21b000a84c520f23beae` |
| `research/legacy-six-jump-training` | `917e20d10b5081f671d5f354298d02441382aa45` | `7080ae1f786bf4cbda19cbe534c8a83a2283964c` |
| `feature/parkour-studio` | `93b18d1923c8b9c3f61ade357f0da4b0d84b1c72` | `64d1bcc83e382f72c168e184d88cae9fbbe8f8c8` |
| `design/parkour-studio-ux` | `7ca2c41955d046df5b9afb3e43298164cdfd7e8a` | `2a00d971bf5432dc6c325cbb73bce12fc8274178` |
| Shared ordered-route implementation | `af7098b82ea4a9e9cb6952f4b8fb87b792675ce8` | `06933d2a577a58434095fad109dae62cb792e37b` |
| Original Horizon | `41f822b659789780f58d32c63ddfb6887ea1b8bf` | `934ee40d0e4c68dda0134d4db36345b2e583e8e8` |

All four local refs, fetched tracking refs and GitHub heads matched the issue.
`main` was the merge base with each development branch. The research–design
merge base was `af7098b`. The feature–design merge base was `93b18d1` and
there were ten commits after it on design. All source worktrees had clean
tracked and untracked status at preflight. The integration worktree is
`hp-integration` under the workspace and is on
`integration/six-jump-parkour-studio-ux`.

The backup bundle was verified, cloned to a bare repository and checked
with `git fsck --full --no-dangling`. A prospective `git merge-tree --write-tree`
in the restore repository yielded `365650b9208f86ee94f3de9d339691cea45f54d8`.
That tree contains the design tree plus these two research paths.

- `docs/COURSE_FORMAT.md` at blob `01a55b0003851dba0cc536e354db323456c7c624`.
- `docs/research/LEGACY_SIX_JUMP_TRAINING_RESTORATION.md` at blob
  `305dfd0448022aca42ce58e414d58f085431fd67`.

| Merge | Commit | Parents in order | Tree |
| --- | --- | --- | --- |
| Research, ort with `--no-ff` | `14332873e05ab37470814abf92513bd426c892cc` | `ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0`, `917e20d10b5081f671d5f354298d02441382aa45` | `7080ae1f786bf4cbda19cbe534c8a83a2283964c` |
| Design, ort with `--no-ff` | `ca4c1ded0b72504a74ebb59e4c4c94ee30777cf5` | `14332873e05ab37470814abf92513bd426c892cc`, `7ca2c41955d046df5b9afb3e43298164cdfd7e8a` | `365650b9208f86ee94f3de9d339691cea45f54d8` |

Both merges completed without conflicts. The combined tree matches the
prospective tree. Relative to the design tip, all source, native service,
test and evidence blobs match. The two research documents are the only
differences. Relative to main, the frozen benchmark, tracked experiments,
fixtures, five audits and existing remediation reports match byte for byte.
The final reporting commit adds this report and its verification evidence.

## Preservation and historical inference

The workspace-local backup is `hp-issue-1-preservation/`. It contains
ordinary-file copies under `files/`, original link descriptors and SHA-256
manifests under `metadata/`, and the Git history bundle. This location is
outside every project checkout. Personal saves are represented only in the
local preservation copies and were kept out of test clients.

| Item | Evidence |
| --- | --- |
| Windows copy | 512,317 files, 85,762,467,637 bytes, 57,667 directories and 11 link descriptors. Each copied file was reread independently. All 11 link targets are present. |
| Windows evidence within that scope | 42 run catalogs, 584 checkpoint ZIPs, 6,932 replay JSON files, 41 save identity or association records, and 76 `level.dat` files. This counts paths across original and recovery copies. |
| Windows manifest | `metadata/before.jsonl` SHA-256 `b32c59b1a6181b0deb94039f1e9148a6b1f87f1460a8771b64a652dd2ce3afb8`. |
| Git backup | `metadata/preflight.bundle` SHA-256 `3a9cd6d59c19218bb96ba37a92f72e5052cdd25799578bf341fa9b17f28f238f`. The restore contains both exact historical commits and all four development heads. |
| Fedora copy | 87,841 files, 4,211,447,667 logical bytes and 1,053 symlinks. Each archived file was reread and compared with its original. The archive SHA-256 is `46a6aa82c3ca7d42dbb4638612650cc0b9c2341d8861bf7b98665d03662f402f`. |
| Fedora before and after | Identical manifest SHA-256 `4f6a545c8ca611f814492a6ba340083097307ddfd237fb614ce231f7b3bbc8a4`. Fedora source checkout `93211c5236335f344dd0eae02e924d0e81121b20` and original Horizon remained clean at their preflight commits. |
| Frozen benchmark | Tree `4f725ff960ba7a43d227f24b2bbb557deaf6ec89`, manifest SHA-256 `98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c`. |
| Post-integration comparison | All inventoried source bytes and link descriptors matched preflight. The before and after Windows manifest hashes are identical. Git verified all four original project worktrees and the original Horizon checkout clean at their preflight commits. |

The manifest scopes cover ignored artifacts, archives, original configs and
metrics, resources, game data, recovery bundles, evidence, and compatible
Python runtimes. Named compiler-cache locations were scoped to evidence and
final binaries on Windows. Fedora build/toolchain caches were left in place.
Manifest code and verification output are retained under `metadata/`.
Earlier audits and remediation reports are preserved and retain their prior
acceptance status.

The original catalog at `horizon-parkour-rl/artifacts/parkour-runs.json`
has SHA-256 `451b26e26e1884aa9403315f2871b758e05d8a988d826b6e38711b1e455e49d9`.
For the two original six-jump runs, the audit verified all 62 checkpoint
journal hashes and all 62 catalogued trace hashes, along with six Git source
inputs, two lockfiles and six resource inputs per run. The preferred
2,883,584-tick ZIP hash is
`c4033724847c45a008057d319d8139e5d0e07f9c4300302586d35023ae180de5`.
Its 74-tick greedy replay hash is
`611f18ed82ed478bb3b1a21fd016ecc8ef6248b72984ce5d543b40d936b698e2`.
The catalog reference, checkpoint CRC and training-step metadata matched.

For historical inference the exact source `5cebe74a7a6be10acf12ee92e6190b674762c817`
and the original extension
`82eafe3a93245db19314b9daf97d86f501549cd0e5713e100900370879e7ede8`
were extracted into scratch. The original Fedora interpreter, package versions,
platform, source, locks, resources, semantics and trusted ZIP were verified before
loading. Using the original evaluator and seeds reproduced 1/1 greedy and 15/15
sampled successes, each in 74 ticks with mean return 15.6. The 16 episode records
matched after dropping elapsed wall time, and the saved greedy trace matched
byte for byte. The initial check compared decoded JSON arrays to in-memory
tuples and exited 1 after reproducing the metrics. The serialized comparison
was corrected, rerun in a new scratch directory and exited 0. The exact-source
logs and output are `metadata/exact-six-jump-verified.log` and
`metadata/exact-six-jump-results-verified/`. This evaluation belongs to the
historical source and runtime. The command was
`wsl -d FedoraLinux-44 -- bash /mnt/c/Users/benyo/Documents/MinecraftAI/hp-issue-1-preservation/metadata/reproduce-exact.sh`.

## Verification environment and evidence

Rust 1.99.1 (MSVC), Cargo 1.99.1, Git 2.54.0.windows.1, CPython 3.12.14 and
uv 0.12.13. The checked-in `uv.lock` SHA-256 is
`89adadc5ffc791f9a3ae7fa676908000bb7b2e9f310346723125f8e7c8af14b2`.
The Windows build used the pinned SDK and isolated copies of the prepared
26.3 resources. Logs are relative to
`hp-integration/.local/issue-1/<phase>/` and each command has an adjacent
JSON record with its exact argument vector, HEAD, exit code, duration and
raw log SHA-256. The preserved runner is
`hp-issue-1-preservation/metadata/run-checks.ps1`.



[Exact before/after Git graph](issue-1-evidence/git-graph.txt) ·
[Native assertions and offscreen command output](issue-1-evidence/command-output.txt)

The staged 28 native/fixture files and both Windows helper files match the
combined source SHA-256 manifest. The manifest's own SHA-256 is
`e988f6feed152f68127417774bef7e04c61e5dacee789d64b58923aa4189a78d`.
The staged client SHA-256 is
`46033832f57b739f63e209efe0d7e7f1bb83d01759c54dfe2103763c55d42802`.
The exporter SHA-256 is
`b35ff4e614785b231ffc1d6739ba8dadb8da8ac70deae557e968d4ac7562431f`.
The checked-in Cargo.lock SHA-256 is
`469ca0269d8fb573a58cb94b7c92a7f063ef1cc82baeab5812120e7c18947283`.

## Test matrix

The research rows ran on `1433287` before the second merge. The remaining
Windows rows ran on `ca4c1de`. The Git Bash C compiler probe used the
repository's documented MSVC adapter and Cargo selected the x64 MSVC
linker explicitly. Cargo and uv used locked inputs with offline resolution.
The native build flags follow the design report's fast build.
The dedicated graphical executable and its separate prepared-resource copy
were used for all captures. Relative commands start in the integration
worktree. For offscreen runs the companion output records expanded control
steps. The first 800×540 retry waits 2 seconds before J. The extended real
training run cycles from 30 to 60 seconds and waits 26 seconds after start
before checking status.

### combined

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `verify-base.log` | `Git Bash --noprofile --norc -c "CC=./.local/cc-msvc ./scripts/verify.sh"` | PASS, 36 passed, 0 failed, 0 ignored, 0 filtered | 0 | 14.41 | `82593e39c4fe656bbf8e480c4845ec83fb3c149d51e8da713b36729373408871` |
| `verify-horizon.log` | `Git Bash --noprofile --norc -c "CC=./.local/cc-msvc ./scripts/verify.sh --horizon"` | PASS, 73 passed, 0 failed, 1 ignored, 0 filtered | 0 | 329.63 | `60c99ffaab834fb215e59c606e0f1aaa56865bc6dc4794353056b4f14da02ee4` |
| `locked-deps.log` | `uv sync --locked --no-install-project --inexact --group ppo --python ../resources\python\cpython-3.12.14-windows-x86_64-none\python.exe` | PASS | 0 | 0.67 | `f8b2c1fa51563290e7e1db40835639cea8a72f05e7dc7aa2fc9c7f3887b450f6` |
| `build-extension.log` | `.venv/Scripts/python.exe -m maturin develop --uv --release --locked` | PASS | 0 | 57.91 | `1da2b1daf4de2b2291763a1d7917883f5b307542abf81b7c85d2e7ed89feeafd` |
| `build-headless-exporter.log` | `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark --bin parkour-export` | PASS | 0 | 16.66 | `edc0174ecb06b13677d001566990a4da3a4f90a45f5af33cad2118d074b59140` |
| `frozen-benchmark.log` | `./target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | PASS | 0 | 11.17 | `32486dae61b1f816a967cfdc070a1c0d186bc60395421a14bdcc407c60799f2c` |
| `suite-python.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/python -v` | PASS, 24 run, 0 skipped | 0 | 35.97 | `9631a9feb7e5dbe6f6e335b6460109b2dc66eb0fc933416c0bf0662ae4b599c1` |
| `suite-ppo.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -v` | PASS, 80 run, 0 skipped | 0 | 541.83 | `7fb27c35adddcf86b47c05634aad2ed980640a1e09bee4887f71054e555efcc6` |
| `suite-archive.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/archive -v` | PASS, 67 run, 0 skipped | 0 | 70.18 | `d304405d110d81eba6689f76ab9962b254c845cd8497932aba715b5d9f56f44d` |
| `focused-test_route_course.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_route_course.py -v` | PASS, 5 run, 0 skipped | 0 | 2.14 | `f36db376ab2fd78fe202117537c9fd3298e76b1fe569d2919db5810a21fe113d` |
| `focused-test_six_jump.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_six_jump.py -v` | PASS, 6 run, 0 skipped | 0 | 2.07 | `9beed121188d874405c29363109140aaddc80953da4ea1c1c0ab045f629f3c87` |
| `focused-test_historical_evaluation.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v` | PASS, 10 run, 0 skipped | 0 | 19.98 | `970ec01b2c233972c5a7615211016a76ec983cc07d3f9efad590c5eea6744583` |
| `focused-test_resume.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_resume.py -v` | PASS, 14 run, 0 skipped | 0 | 52.02 | `6fc5d10fbdcda6a7ce50ac5125450a60874bf3c614cf23a89b48d342ffbadc0f` |
| `focused-test_windows_worker.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/archive -p test_windows_worker.py -v` | PASS, 9 run, 0 skipped | 0 | 9.47 | `be0ed04bced764bb70e07088b6b61e35dbde7a4dc01a96efb611155c2f520d53` |
| `focused-test_horizon_training.py.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/archive -p test_horizon_training.py -v` | PASS, 15 run, 0 skipped | 0 | 5.27 | `2a3865e560072198b698b9e4ed330473c6b3e5f5604ce0b48b633504eedff071` |
| `reader-build.log` | `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml --target-dir .local/issue-1/reader-target` | PASS | 0 | 1.04 | `2e85c1345965bc8ff43c14c75d6f34b2edb6532d52f9d4585470c43462e729d1` |
| `replay-contract.log` | `.venv/Scripts/python.exe tests/integration/replay_contract.py .local/issue-1/reader-target/debug/wave1-replay-contract.exe` | PASS | 0 | 34.89 | `8b79bc960e6ffd54e1324cdd0e1ebe364bd757507e7202fa831be06d4e1931ef` |
| `managed-worker.log` | `.venv/Scripts/python.exe tests/integration/wave1_worker.py .local/issue-1/worker-smoke` | PASS | 0 | 53.78 | `05825f46be87ecab8fab6e4baf2922bff8195b1ceb489d8ea75f86d6e7d368f2` |

### graphics

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `stack-reserve.log` | `editbin.exe /STACK:33554432 .local/issue-1/gfx-client.exe` | PASS | 0 | 0.28 | `6df733435ef6f175542d2f340a273ae7526df53dbbd17420c3ecac2351d3dec1` |
| `basic-800x540.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 800 -Height 540 -Journey basic -Output .local/issue-1/graphics/800x540` | Capture exited 0, Studio visual acceptance failed | 0 | 112.72 | `c444fec1c7f7f0c0f87f2c0bb9be42fe883679c926d7fe3c0a68201244d44300` |
| `basic-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey basic -Output .local/issue-1/graphics/960x640` | PASS | 0 | 11.23 | `cccd5ac852b9654ae8aded6c66c4dae8301c9968b52c87371668c0401ea0b8b7` |
| `basic-1280x720.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 1280 -Height 720 -Journey basic -Output .local/issue-1/graphics/1280x720` | PASS | 0 | 11.12 | `60817c0dd12877566b8f54308078906cdad460e01bb3cb429d9591ec40b831a5` |
| `placement-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey placement -Output .local/issue-1/graphics/placement` | PASS | 0 | 13.63 | `0d271b27c5931a73370280acce0140dc8fa024bd5dbe292c64f179a21381f0a7` |
| `import-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey import -Output .local/issue-1/graphics/import` | PASS | 0 | 8.81 | `f13f48828d4670abc0c82dd3da158c1bda75ba5e3b499077e4025803fe6115b9` |
| `editor-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey editor -Output .local/issue-1/graphics/editor` | PASS | 0 | 13.69 | `f145585045f2324c7ad52496170adefa582201938e225fefa5bdd9a15b3e21e9` |
| `training-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey training -Output .local/issue-1/graphics/training` | PASS | 0 | 11.45 | `0135829bd29799f3b7a8663e3e6d627577942f606783808163e3b0edffb85888` |
| `replay-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey replay -Output .local/issue-1/graphics/replay` | PASS | 0 | 13.47 | `5aa2ab824758914b99f292d2841a3d14a44d85b68b33c33714a2560d1096d0f9` |
| `real-training-960x640.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture.ps1 -Width 960 -Height 640 -Journey real-training -Output .local/issue-1/graphics/real-training` | Start and stop verified during initialization, 0 optimized ticks | 0 | 27.23 | `796fa099d1c5180266b6a0db7b1423ca8ece3e4930d8500e2e0e53129b54a7c3` |

### graphics-extra

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `replay-960x640-extended.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture-extra.ps1 -Width 960 -Height 640 -Journey replay -Output .local/issue-1/graphics-extra/replay` | PASS | 0 | 15.81 | `87adb246ecfc111d2a688bd7e08429abea3b88b5ab219876208b1404fddbdfe8` |
| `real-training-960x640-extended.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture-extra.ps1 -Width 960 -Height 640 -Journey real-training -Output .local/issue-1/graphics-extra/real-training` | PASS | 0 | 42.26 | `3970a2a20f04d5a837e7de5c836046c6e33574fa85077b3efa77545cec7bd497` |

### graphics-final

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `studio-worker-status.log` | `.venv/Scripts/python.exe scripts/overnight.py status .\.local\studio-visual\capture-xu76e5tr\training\run-20261111T210540.470945Z-ub4olp56` | PASS | 0 | 0.25 | `55ced3b0bafe46f5b3a1dd3017df137677a29858909cacdf417b48f361d5e5e4` |
| `studio-worker-reconcile.log` | `.venv/Scripts/python.exe scripts/overnight.py reconcile .\.local\studio-visual\capture-xu76e5tr\training\run-20261111T210540.470945Z-ub4olp56` | PASS | 0 | 1.31 | `76990cf09ec420eebc84a30acdc9d1da1ff99e64fba47e41538f4374351e52cc` |

### graphics-retry

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `basic-800x540-ready.log` | `pwsh.exe -NoProfile -File ../hp-issue-1-preservation\metadata\capture-ready.ps1 -Width 800 -Height 540 -Journey basic -Output .local/issue-1/graphics-retry/800x540` | PASS | 0 | 13.28 | `4a25078111f227dcdcb66ba5de39608a4907352df01b3f37913e55be71c4040b` |

### historical

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `source-provenance.log` | `.venv/Scripts/python.exe -B ../hp-issue-1-preservation\metadata/check-archive.py C:\Users\benyo\Documents\MinecraftAI` | PASS | 0 | 6.52 | `ce126f13a50dedc3107d4473a5d4437db8dc6d3f70e797969fd4bb71403a3439` |
| `six-jump-native-ghosts.log` | `.venv/Scripts/python.exe -B ../hp-issue-1-preservation\metadata/audit-six-jump.py --native` | PASS | 0 | 19.12 | `2e03f97bd00ae2a261e7ba5ee72245f8858d54a3543b9173e80c787a1a5ecfff` |

### native

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `stage-windows.log` | `CPython-3.12.14 scripts/stage-windows.py` | PASS | 0 | 14.56 | `39a4fbd25874a23e62567f9f2883636cdebbe7a54a40579a30a33539fccdc68e` |
| `native-client-build.log` | `cargo build --locked --offline --profile fast --manifest-path .local/windows/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml --target-dir .local/windows/target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0` | PASS | 0 | 1253.23 | `1cd3f01f1e97ea1524fcd0babde2ef2f84f69471a44e06d323727c72fc664145` |
| `native-m8.log` | `cargo test --locked --offline --profile fast --manifest-path .local/windows/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml --target-dir .local/windows/target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0 m8` | PASS, 54 passed, 0 failed, 0 ignored, 1 filtered | 0 | 443.32 | `3937bf008e3f3de3f6e182e710e737b05019ab162624e2b8f76ee485c3b40df6` |
| `native-replay-schema.log` | `cargo test --locked --offline --profile fast --manifest-path .local/windows/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.toml --target-dir .local/windows/target -p horizon-client --bin horizon-client --no-default-features --features serde_json/float_roundtrip --config profile.fast.package.horizon-client-render.opt-level=0 --config profile.fast.package.horizon-client-lib.opt-level=0 replay::tests` | PASS, 1 passed, 0 failed, 0 ignored, 54 filtered | 0 | 0.97 | `448170b2059f1fe104d58a863000479ae6fe7ea11c3c8c3ff007202af9281a54` |

### reader-archives

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `reader-build.log` | `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml --target-dir .local/issue-1/reader-target` | PASS | 0 | 5.75 | `48385e7a90d3c03fb4e3a102881d49953b7a56d20359c19e6886e0e8ff541f2b` |
| `archived-v4.log` | `./.local/issue-1/reader-target/debug/wave1-replay-contract.exe archived ../hp-issue-1-preservation/files/horizon-parkour-rl/artifacts/m9a/comparison/reward-only/20261107/run-20261107T204857.970001Z-egsiwazp/course.json ../hp-issue-1-preservation/files/horizon-parkour-rl/artifacts/m9a/comparison/reward-only/20261107/run-20261107T204857.970001Z-egsiwazp/replays/eval-000000065536-greedy-00.json` | PASS | 0 | 0.70 | `12373283187189497f6894d5d94f52e6bae7d32df378fbdef7e9a01600595030` |
| `archived-v6.log` | `./.local/issue-1/reader-target/debug/wave1-replay-contract.exe experimental ../hp-issue-1-preservation/files/hp-recovery-20261108T041015Z/worktree-evidence/horizon-parkour-rl-wave2-integration/.local/wave2/m9b-final/course.json ../hp-issue-1-preservation/files/hp-recovery-20261108T041015Z/worktree-evidence/horizon-parkour-rl-wave2-integration/.local/wave2/m9b-final/greedy-replay.json` | PASS | 0 | 0.18 | `88b9d1cf5170414b746c2f4447dfddf2ec056ece86ed01b94ad45fa12c20032e` |
| `native-fmt.log` | `rustfmt --edition 2024 --config skip_children=true --check .\native\parkour-ai\best_files.rs .\native\parkour-ai\best_loop.rs .\native\parkour-ai\commands.rs .\native\parkour-ai\ghost.rs .\native\parkour-ai\m8b_tests.rs .\native\parkour-ai\m8c1_tests.rs .\native\parkour-ai\main.rs .\native\parkour-ai\parkour_ai.rs .\native\parkour-ai\parkour_library.rs .\native\parkour-ai\parkour_studio.rs .\native\parkour-ai\replay_files_windows.rs .\native\parkour-ai\replay_files.rs .\native\parkour-ai\replay_geometry.rs .\native\parkour-ai\replay_session.rs .\native\parkour-ai\run_browser.rs .\native\parkour-ai\run_index.rs .\native\parkour-ai\studio_editor_view.rs .\native\parkour-ai\studio_editor.rs .\native\parkour-ai\studio_run_view.rs .\native\parkour-ai\studio_widgets.rs .\native\parkour-ai\training.rs .\native\parkour-ai\world_identity.rs` | PASS | 0 | 1.07 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

### research

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `locked-deps.log` | `uv sync --locked --no-install-project --inexact --group ppo --python ../resources\python\cpython-3.12.14-windows-x86_64-none\python.exe` | PASS | 0 | 38.64 | `427ebee9d85203e44b38df5b158ccbf241bba7ac538310cdb394d074e4eab881` |
| `build-extension.log` | `.venv/Scripts/python.exe -m maturin develop --uv --release --locked` | PASS | 0 | 581.16 | `bedf025c15b67b296bc157fe9180788abe99a5f6834fd6bfd98bf8dad4aab9e8` |
| `build-headless.log` | `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark --bin parkour-export` | PASS | 0 | 197.54 | `d49a102e593d753582583a98c117bfc36ef886277f5eed5240283a4532353134` |
| `rust-authoring.log` | `cargo test --locked --test authoring` | PASS, 10 passed, 0 failed, 0 ignored, 0 filtered | 0 | 10.30 | `89b286fdf82858f93ba6e11f930261ffaa6f57f8f581121a6aa4219b9e775372` |
| `python-route.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_route_course.py -v` | PASS, 5 run, 0 skipped | 0 | 5.67 | `1c8089aec2b8adf1c82ebd3afdf451f6229f9d8d62f0f3d4541f9bb8acc63553` |
| `python-six-jump.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/python -p test_six_jump.py -v` | PASS, 6 run, 0 skipped | 0 | 1.39 | `b891889058b51f0a427f2e658f8173b24ddb133843011e6b7c4f48b4bded8c2b` |
| `ppo-historical.log` | `.venv/Scripts/python.exe -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v` | PASS, 10 run, 0 skipped | 0 | 48.18 | `4455f11d2e48614bf219af6a9f47d70040e8e98ffbd7e8440f433721447d699f` |
| `reader-build.log` | `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml --target-dir .local/issue-1/reader-target` | PASS | 0 | 9.62 | `92c5ba22721667c1d4a27817e142025a50c17053e0ccc2802208fb51602d0842` |
| `replay-contract.log` | `.venv/Scripts/python.exe tests/integration/replay_contract.py .local/issue-1/reader-target/debug/wave1-replay-contract.exe` | PASS | 0 | 37.28 | `8b79bc960e6ffd54e1324cdd0e1ebe364bd757507e7202fa831be06d4e1931ef` |

### six-jump-smokes

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `start-original.log` | `.venv/Scripts/python.exe scripts/overnight.py start --root .\.local\issue-1/smoke-original --course six-jump --steps 2048 --seconds 90 --envs 8 --rollout 256 --seed 20261107 --eval-samples 3 --record-attempts` | PASS | 0 | 0.98 | `51765394cf2b0c4ee20c9b8644e32d1b0da648d7891fe46cf10628598ca9f955` |
| `wait-original.log` | `.venv/Scripts/python.exe ../hp-issue-1-preservation\metadata/wait-worker.py .\.local\issue-1\smoke-original\run-20261111T205134.720484Z-lx26xqnp` | PASS | 0 | 70.22 | `7f36284780418c75c6c6a0519613880d526ada22836cdf453592b48aede9f179` |
| `reconcile-original.log` | `.venv/Scripts/python.exe scripts/overnight.py reconcile .\.local\issue-1\smoke-original\run-20261111T205134.720484Z-lx26xqnp` | PASS | 0 | 0.90 | `282c0af76d3bbcd0d0b853ff9f0a8de057f40b382660babdfc5d9b241d2a131e` |
| `start-route.log` | `.venv/Scripts/python.exe scripts/overnight.py start --root .\.local\issue-1/smoke-route --course-file .local/shifted-wide-six.json --custom-profile six-jump-route --episode-ticks 200 --steps 2048 --seconds 90 --envs 8 --rollout 256 --seed 20261107 --eval-samples 3 --record-attempts` | PASS | 0 | 2.26 | `9b4e5eec8dc84db815bed427ecee97765be6532196711ddb8a5b5c206635c696` |
| `wait-route.log` | `.venv/Scripts/python.exe ../hp-issue-1-preservation\metadata/wait-worker.py .\.local\issue-1\smoke-route\run-20261111T205248.344061Z-1565_j8k` | PASS | 0 | 18.67 | `3c9717dded526d88a47c613cce3a403583ea5923fe5444bf2e23414b2d4f4ef7` |
| `reconcile-route.log` | `.venv/Scripts/python.exe scripts/overnight.py reconcile .\.local\issue-1\smoke-route\run-20261111T205248.344061Z-1565_j8k` | PASS | 0 | 1.00 | `d79e7c7cc8381b96ff2ad826f7e3c1620fa4ca355851c13debe1e3b09db28152` |
| `verify-route-controller.log` | `.venv/Scripts/python.exe ../hp-issue-1-preservation\metadata/verify-route-worker.py` | PASS | 0 | 22.61 | `ed0071315b01198bdf117dbb0d934de31cc34e53211a013c9ed65350a9a717ee` |

### viewer

| Log | Command | Result | Exit | Seconds | Log SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `replay-viewer-tests.log` | `cargo test --locked --features viewer --bin replay-viewer` | PASS, 8 passed, 0 failed, 0 ignored, 0 filtered | 0 | 56.56 | `932b3ef7d75cdf16aac456ef6aca52a8481cfca401d12e9785eca7cc3bb2ab93` |
| `replay-viewer-clippy.log` | `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` | PASS | 0 | 11.56 | `5fadced1ee0e332edffb8f513cdf9d7b11bed163c279feaba6ef9bd5facdf63f` |

## Real native PPO lifecycle

Each run below used native Horizon physics. These are single-seed, bounded
lifecycle checks. They supply no multi-seed learning comparison.

| Run | Applied / optimized ticks | Native finishes / attempts | Result |
| --- | ---: | ---: | --- |
| Named `six-jump` | 2,048 / 2,048 | 0 / 44 | Completed at the tick cap, 32 Adam steps, valid checkpoints at 0 and 2,048, reconciled. |
| `six-jump-route` on `shifted-wide-six` | 2,048 / 2,048 | 0 / 41 | Completed at the tick cap, 32 Adam steps, valid checkpoints at 0 and 2,048, reconciled. |
| Save-scoped ordered-route controller | 2,064 / 2,048 | 0 / 42 | Owning save stopped the worker, with 16 unoptimized applied ticks. Both replay heads survived and reopening recovered the association. The other save could neither see nor stop the worker. |
| Managed M9a parent | 4,096 / 4,096 | 0 / 256 | Two rollouts and 64 Adam steps. After three injected WinError 1175 optional replay publication failures, the old Best and Latest hashes verified and required persistence continued. Owner stop finalized the checkpoint and released both locks. |
| Trusted M9a resume | 2,048 / 2,048 | 0 / 128 | The untrusted request was rejected. Trusted resume restored the exact parent policy and Adam state and advanced the cumulative model counter from 4,096 to 6,144. Checkpoints, journals, reports and archive reconciliation passed. |

The named and ordered-route smoke provenance and model metadata both report
action v3 and observation v2. Their reward contracts are
`six_jump_route_v1` and `m1_ordered_route_v1` respectively. The managed
default remains M9a with action v5, observation v4 and reward
`m1_goal_distance_v4`. The v6 M9b replay is experimental and was rejected by
the managed reader. Its preserved standalone trace decoded successfully.
The historic v4 reader witness decoded, reached success at tick 38 and
rewound to tick 0. The 50 verified historic six-jump traces were also
re-stepped in both current Windows environments. Status, yaw, contacts and
jump events matched, with position and velocity tolerance `1e-9`. The
unchanged original preset matched all recorded reward components.

The combined replay contract exercised 32 legacy and 2,000 managed attempts,
rolling retirement, disk-reserve omissions, corrupt or missing intermediates,
pinned Best, Latest, Swarm, and ordered-route save reopening. The optional
replay publication failures in the archive and worker transcripts were
fault injections with verified recovery. The Rust/Python fixtures verify
heartbeat replacement retries, strict course/source/digest gates, and
compatibility with legacy courses whose route metadata is absent.


## Feature acceptance

| Workflow | Status and evidence |
| --- | --- |
| Course library, import and workspace | Verified offscreen. Built-ins and the import path opened, the imported `ridge-practice` placed eight blocks, and the selected course displayed its original geometry and destination. |
| Guided in-world authoring and ordered export | Verified offscreen through the stick, ordered objective, automatic bounds and `route-draft.json` save. Rust tests cover ordering, undo and restart, absent metadata, immutability and legacy course identity. |
| Preview, placement and recovery | Verified offscreen through preview, cancel, a deliberate dirt conflict at (0, 63, 0), correction, placement and `ridge-draft.json` save. Native regressions cover transactional rollback on injected partial writes. |
| Save ownership and world switching | Verified by native world-epoch tests, Python controller regressions and bounded workers. The other save could neither see nor stop the scoped run. |
| Standard, ordered and named training | Verified in the native and Python test suites and by fresh workers. M9a remains the standard profile, the ordered route requires explicit selection and markers, and the named legacy preset retains its own reward and timeout. |
| Best, Latest, Swarm, archive browsing and geometry | Verified by native and cross-language replay tests. The offscreen archive loaded a retained success into a dedicated save and played it in Creative and Spectator. In Spectator the cursor paused at 46/80, stepped to 47/80, reset to 0/80 and cleared. |
| Void Parkour World and Sandstone Workshop | Verified through the native flat-world generator regressions. Interactive title-screen creation remains on the desktop acceptance checklist. |
| Regional objective schema | Planned separately. Route v1 stores ordered exact landing cells and the current native viewer shows the bounded adjacent platform for authoring. |
| M9b | Experimental external workflow. Managed v6 replay stays rejected. |

## Offscreen Windows Studio

The integration client and exporter were built from `ca4c1de`. The capture
driver launched the client hidden, with a new game directory and save for
each journey. All input went through the authenticated game-local control API.
The capture executable was a copy of the combined build with the 32 MiB
PE stack reservation recorded by the design report. The normal client artifact was hashed separately. The capture copy SHA-256 is
`1af16433801a788eb3e98e355e88bbbffaa2d580c704dbe786a37c1b7d0a859`. No desktop input or original save was used.

| Evidence | Observed behavior |
| --- | --- |
| [800×540 keyboard focus](issue-1-evidence/800x540-focus.png) | J opened Studio. Tab selected the first course, Shift+Tab moved focus back to New course, and the control API reported `screen=mod` and `pointer_grabbed=false`. |
| [960×640 library](issue-1-evidence/960x640-library.png) | Course library, import entry, new course and save training were visible. |
| [1280×720 course workspace](issue-1-evidence/1280x720-course.png) | Placement and training actions remained reachable, including the fixed primary action at auto scale. |
| [Placement conflict](issue-1-evidence/960x640-placement-error.png) and [ordered export](issue-1-evidence/960x640-editor-saved.png) | The server returned the conflicting material and coordinate. A separate wand journey saved a three-block course with one objective. |
| [Spectator playback](issue-1-evidence/960x640-spectator.png) and [step](issue-1-evidence/960x640-spectator-step.png) | The verified 80-tick archived ghost advanced after switching to Spectator. Reopened Studio controlled the same recording. |
| [Deterministic heartbeat screen](issue-1-evidence/960x640-training-fixture.png) | Presentation only. The fixture displays 49,152 optimized ticks and 12 finishes in 128 attempts using injected data. |
| [Real Studio worker](issue-1-evidence/960x640-training-native.png) | The 60-second M9a setup launched from Studio. The active screen showed 6,144 optimized ticks. The owning save requested stop and the worker finalized at 8,168 applied and 6,144 optimized ticks with 0 finishes in 116 attempts. The final checkpoint digest and reconciliation passed. |

The first 800×540 capture exited 0, but visual inspection found that the
initial J arrived before Studio was ready and the frames showed gameplay
and the pause screen. It is excluded from Studio acceptance. A repeat with
a two-second startup wait captured and verified the expected navigation
at the same exact framebuffer size. The first real Studio worker was
stopped during initialization at 0 applied and 0 optimized ticks. The
extended run is reported separately above. Neither a process exit nor a
fixture heartbeat alone counted as behavioral acceptance.

[Implementation report](../ux/PARKOUR_STUDIO_IMPLEMENTATION.md) ·
[Redesign report](../ux/PARKOUR_STUDIO_REDESIGN_REPORT.md) ·
[Design system](../ux/PARKOUR_STUDIO_DESIGN_SYSTEM.md)

## Remaining review and acceptance

- Physical desktop acceptance **NOT RUN**. It still covers physical focus
  loss and pointer recapture, manual GUI scale, binding changes, and
  new-world presets through the title screen.
  [Desktop checklist](../ux/PARKOUR_STUDIO_MANUAL_ACCEPTANCE.md)
- The optional release throughput test stayed ignored. The client build
  uses the documented fast-profile package overrides. No performance or
  multi-seed learning claim follows from these bounded tests.
- The five earlier audits and their remediation records retain their
  prior scope and status. In particular, the comparison concerns about
  M9a and long-running storage and performance coverage remain open.
- Review the merge parents and tree invariant, the separation of historical
  inference and current Windows validation, and the graphical evidence
  before authorizing any final merge.
