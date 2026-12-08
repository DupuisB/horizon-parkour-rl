# Certified diverse parkour PPO comparison

The comparison tests one warm-started, seed-matched pair with uniform replay and Prioritized Level Replay (PLR). Both arms consumed 589,824 native Horizon ticks. PLR increased the frontier share from 15.67% to 27.08%. It improved sampled solve rate by 2.79 percentage points on dev and trailed uniform by 1.10 points on held-out. PLR retained more of the starting policy's V3 solve rate than uniform. Both arms regressed on V3.

## Frozen course data

The [committed freeze receipt](../research/data/diverse_v1_v2_split_v1.json) has SHA-256 `4cce3724fb6c5b1e461a50f927d5b2939ec3a57f396a4be7e36e66c47bd048ee`. The exported definitions and JSONL manifests are under `artifacts/diverse-plr/dataset/`. Each manifest row includes the unmodified Course v1 bytes' SHA-256, canonical fingerprint, version and seed, quota slot, ordered witness, and oracle receipt. Each split has one complete V1 population and one complete V2 population.

| Split | Seed | V1 | V2 | Witnesses independently replayed | Manifest SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 70119 | 140 | 48 | 188 | `f0e42a4e41a41181725428d001c5c71b441724e9a1f7d0039bb743d42b394c11` |
| Dev | 70120 | 140 | 48 | 188 | `14b38aa695cac187a2a35d918b5cedf6db2e2490c5ce0a41c21e7c96fe5cf700` |
| Held-out | 70121 | 140 | 48 | 188 | `2299ac1b12750915189d50b209e7fe310d0ce1cb247a497ece74bb0ead97fe6d` |

All three splits independently fill every required V1 bucket on the seven axes and all 44 measured V1 gap/elevation cells. Each split includes 18 courses with `4+0`, 20 with `3+1`, four with `4×1`, and one each with `3×2` and `4×2−1`. The ceiling counts are eight widened `2bc` and 16 `3bc` three-gap courses. There are four flat aligned single-Neo, eight flat aligned double-Neo, four aligned triple-Neo drop, eight dense marked 8–12-jump, and eight sparse V2 courses per split. Four sparse courses in each split omit one pad and four omit two, with all 12 mandatory cuts certified. Buckets overlap. The freeze contains the individual V1 axis and V2 mechanic counts.

| Pair | Shared Course v1 fingerprints | Shared block occupancies |
| --- | ---: | ---: |
| Train / dev | 0 | 16 |
| Train / held-out | 0 | 17 |
| Dev / held-out | 0 | 18 |

The Course v1 fingerprint canonicalizes translation and horizontal rotations and reflections. It retains block type, spawn pose, finish and ordered targets. Dev slot 37 and held-out slots 1 and 14 took subsequent certified V2 attempts to resolve repeated fingerprints. Occupancy omits block type and route semantics and finds repeated layouts from the measured recipe bank. Each partition has 171 distinct occupancy fingerprints. The independent audit also normalized the palette while retaining spawn, finish and targets. It found 18 shared task fingerprints across 33 dev courses against train, 19 across 34 held-out courses against train, and 20 across 35 held-out courses against dev. Evaluation reports the stronger subset whose occupancy is absent from the training pool. Native verification ran both original publication oracles on all 564 exported witnesses from their serialized spawns, with Action v7, world seed 42 and Horizon at `41f822b659789780f58d32c63ddfb6887ea1b8bf`.

## Matched training protocol

Both arms started from `artifacts/v3-campaign/frozen/candidate.pt` (SHA-256 `752489aa242a033d22614c1ac1844a5af4ce98540c2249e0b09c9a5da7e87cab`). The starting policy uses the campaign's 197-feature runway observation and a two-layer actor of width 768. Both arms added the same four Action v7 packets found in training witnesses. The inherited logits were preserved, and the additional packets started with a seven-logit penalty from the nearest existing packet. The start shown in evaluation is the resulting window-zero actor. Both arms initialized identical critic weights with seed `70122`. The complete initial trainable policy tensor digest was `2b60261c2cbf83ecb8d717d14f82af0028d6c4107af6bafe00a9170db4cfccef` in both arms.

A supplemental warm-start audit checked the file hashes of all 34 sources in the original V3 exposure audit. It found zero occupancy matches between any diverse split and the recorded 4,924 training or 194 development occupancies. This check covers the archived exposure sources listed by the V3 seal. See `artifacts/diverse-plr/archived-warm-start-overlap.json`.

Each of 192 windows drew 12 courses with replacement, allocated two slots per draw and collected 128 one-tick decisions per slot. A draw retains its course across resets within that window. All starts use the serialized spawn and all policies see only the marked route targets, including on sparse V2 courses. Progress counts ordered marked targets plus the finish. The closest-approach shaping coefficient is 0.15, each ordered contact pays one point, and each stage has an 80-tick deadline. No witness actions were executed for training, rehearsal or reset. Both arms used Adam at 0.000035, actor entropy coefficient 0.001, discount 0.995, GAE decay 0.95, minibatch size 256, at most four optimization epochs, clip range 0.10, and target KL 0.012. The training wall clocks were 265.95 seconds for uniform and 258.38 seconds for PLR, with the two processes running concurrently.

The shared KL stopping rule produced 1,811 Adam updates per parameter for uniform and 1,760 for PLR. Native rollout ticks, seeds, initialization and optimization rules were matched. The number of optimizer updates reflects when each arm exceeded the same KL threshold.

PLR scores are the mean absolute rollout GAE multiplied by `1 - 0.9 * completed_episode_solve_rate`. The sampler updates each visited level's score with an exponential moving average of weight 0.30. Its score distribution assigns weight `prior * rank^(-1/beta)`, shares ranks across ties, and uses `beta = 1`. The prior is 3 for V2 `4+0`, `3+1`, flat aligned Neo, dense 8–12-jump, or sparse courses, and 1 elsewhere. The draw distribution assigns 70% to score ranks and 30% to staleness proportional to one plus the number of updates since that level was last drawn. The experiment measures that combination as a whole.

### Observed training sampling shares

The table counts native policy ticks from the per-window draw logs. Solve and progress columns use completed episodes throughout training. A window may end with a live attempt, whose ticks count toward the budget. Since PLR changes the course mix, evaluation on the same frozen courses supplies the policy comparison.

| Training bucket | Uniform ticks | PLR ticks | Uniform share | PLR share | Uniform solve / progress | PLR solve / progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 589,824 | 589,824 | 100% | 100% | 65.92% / 67.82% | 44.28% / 49.69% |
| V1 general | 444,160 | 399,872 | 75.30% | 67.80% | 74.06% / 75.49% | 55.80% / 58.55% |
| Frontier union | 92,416 | 159,744 | 15.67% | 27.08% | 46.48% / 52.55% | 21.90% / 35.31% |
| Hard gaps | 84,224 | 155,392 | 14.28% | 26.35% | 50.79% / 56.71% | 24.11% / 36.61% |
| `4+0` | 56,064 | 134,400 | 9.51% | 22.79% | 33.15% / 46.21% | 8.21% / 26.28% |
| `3+1` | 59,648 | 137,728 | 10.11% | 23.35% | 48.76% / 58.78% | 18.76% / 34.79% |
| `4×1` | 11,520 | 9,984 | 1.95% | 1.69% | 0.38% / 0.38% | 0.44% / 0.44% |
| `2bc` gap three | 24,832 | 46,848 | 4.21% | 7.94% | 0.00% / 7.86% | 1.96% / 30.03% |
| `3bc` gap three | 49,920 | 93,696 | 8.46% | 15.89% | 53.21% / 60.01% | 12.70% / 24.48% |
| Flat aligned Neos | 36,864 | 43,264 | 6.25% | 7.34% | 6.01% / 7.70% | 0.92% / 2.96% |
| Dense multi-obstacle | 24,576 | 66,816 | 4.17% | 11.33% | 0.00% / 43.12% | 0.00% / 41.69% |
| Sparse route | 23,808 | 63,488 | 4.04% | 10.76% | 0.00% / 13.54% | 0.00% / 13.43% |

Both arms visited all 188 training fingerprints. The evaluator reconstructed all 192 draw windows per arm from the saved initial RNG state, feedback and exact training manifest. It checked the per-level counts, probabilities and bucket summaries against the raw rollouts, and matched the reconstructed sampler state to the final checkpoint.

Across all V1 and V2 courses with a certified Neo label, the share moved from 19.01% to 19.27%. Within flat aligned Neos, single-Neo exposure fell from 12,288 to 8,192 ticks and double-Neo exposure rose from 24,576 to 35,072 ticks.

The uniform final actor SHA-256 is `4f4bc8c58a4f9da55d88d225900211a14a954d34c608e2139b112eb965207252`. The PLR final actor SHA-256 is `b031c273fffbde5955defcec8d6077daec08bff74db7f95eb1c5f647b123fe99`. The initial actor SHA-256 is `55eda5ea924d1ab25114baf0712a63793cb056aabdd021045a50b78c43215dcf`.

## Generalization

Each actor ran one deterministic greedy attempt and 16 seeded sampled attempts on each of 404 courses from the serialized spawn, using evaluation seed 70123. The evaluator derives and logs the same per-course world seed schedule for every actor. Mean route progress is the ordered marked landings and finish divided by the course's marked stage count, averaged across attempts. Geometry and weights were frozen before evaluation. Dev metrics did not select a checkpoint or configure the sampler. The sealed V3 suite has 28 courses in seven families. Its committed benchmark SHA-256 is `8ab2ec578bac7ce6b8c1b41fd433047cb1babf17f62baa4d5eda73b73ffa0797`. The V3 evaluation checks the original selection receipt, release chronology, sealed witness and split-audit digests, and each course and witness file. This V3 check used the same from-spawn protocol as the diverse suites. Evaluation took 330.68 seconds.

| Suite | Courses | Initial greedy solve | Uniform greedy solve | PLR greedy solve | Initial sampled solve / progress | Uniform sampled solve / progress | PLR sampled solve / progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 188 | 51.60% | 52.66% | 57.98% | 52.56% / 57.44% | 53.82% / 61.04% | 56.62% / 62.77% |
| Held-out | 188 | 56.38% | 56.91% | 56.38% | 55.19% / 60.91% | 59.47% / 68.12% | 58.38% / 65.17% |
| Sealed V3 | 28 | 71.43% | 32.14% | 50.00% | 66.07% / 76.49% | 35.94% / 53.29% | 48.66% / 63.90% |

### Diverse buckets

Each cell gives seeded sampled solve rate / mean route progress, both in percent. Course counts are identical across dev and held-out except for the occupancy subset. Mechanic rows measure whole-course score on courses that contain that mechanic.

| Bucket | Courses | Dev initial | Dev uniform | Dev PLR | Held-out initial | Held-out uniform | Held-out PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 general | 140 | 62.46 / 67.17 | 62.99 / 69.10 | 68.21 / 72.98 | 66.25 / 72.15 | 70.62 / 78.76 | 70.09 / 75.73 |
| V2 overall | 48 | 23.70 / 29.07 | 27.08 / 37.52 | 22.79 / 32.98 | 22.92 / 28.14 | 26.95 / 37.12 | 24.22 / 34.37 |
| Occupancy absent from train | 155 / 154 | 55.89 / 61.80 | 56.77 / 65.52 | 61.09 / 68.55 | 59.05 / 66.04 | 62.91 / 73.47 | 62.54 / 70.83 |
| Frontier union | 30 | 19.17 / 27.75 | 26.67 / 43.36 | 20.62 / 36.94 | 18.96 / 27.32 | 25.62 / 41.88 | 20.42 / 36.66 |
| Hard gaps | 28 | 25.22 / 34.42 | 25.00 / 42.89 | 25.00 / 42.48 | 24.33 / 33.29 | 25.89 / 43.31 | 27.23 / 44.64 |
| `4+0` | 18 | 9.03 / 23.34 | 11.11 / 38.93 | 12.15 / 39.34 | 9.03 / 22.97 | 11.11 / 38.21 | 12.15 / 39.23 |
| `3+1` | 20 | 20.31 / 33.19 | 20.00 / 45.04 | 20.94 / 45.41 | 20.62 / 33.17 | 20.00 / 44.39 | 20.62 / 45.00 |
| `4×1` | 4 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `3×2` | 1 | 100.00 / 100.00 | 100.00 / 100.00 | 68.75 / 68.75 | 100.00 / 100.00 | 100.00 / 100.00 | 62.50 / 62.50 |
| `4×2−1` | 1 | 43.75 / 43.75 | 0.00 / 0.00 | 12.50 / 12.50 | 18.75 / 18.75 | 25.00 / 25.00 | 87.50 / 87.50 |
| Three-gap ceilings | 24 | 17.71 / 28.44 | 16.67 / 37.53 | 17.19 / 37.58 | 17.71 / 28.16 | 16.67 / 36.99 | 17.45 / 37.76 |
| `2bc` gap three | 8 | 3.12 / 12.54 | 0.00 / 24.43 | 2.34 / 25.67 | 3.12 / 17.08 | 0.00 / 24.43 | 2.34 / 25.67 |
| `3bc` gap three | 16 | 25.00 / 36.39 | 25.00 / 44.08 | 24.61 / 43.53 | 25.00 / 33.71 | 25.00 / 43.27 | 25.00 / 43.80 |
| Flat aligned Neos | 12 | 1.04 / 11.39 | 16.67 / 32.87 | 0.00 / 16.15 | 0.52 / 7.15 | 14.06 / 29.18 | 0.00 / 15.94 |
| Flat aligned single Neo | 4 | 3.12 / 3.12 | 50.00 / 50.00 | 0.00 / 0.00 | 1.56 / 1.56 | 42.19 / 42.19 | 0.00 / 0.00 |
| Flat aligned double Neo | 8 | 0.00 / 15.52 | 0.00 / 24.31 | 0.00 / 24.22 | 0.00 / 9.94 | 0.00 / 22.68 | 0.00 / 23.91 |
| Dense multi-obstacle | 8 | 0.78 / 25.72 | 0.00 / 48.74 | 2.34 / 49.89 | 1.56 / 25.46 | 0.00 / 47.11 | 2.34 / 49.59 |
| Sparse route | 8 | 0.00 / 7.27 | 0.00 / 13.86 | 0.00 / 13.62 | 0.00 / 7.47 | 0.00 / 13.86 | 0.00 / 13.68 |

### Sealed V3 families

Each cell gives seeded sampled solve rate / mean route progress in percent, over 64 attempts in each family. All 28 V3 courses have occupancies absent from the diverse training pool.

| Family | Initial | Uniform | PLR |
| --- | ---: | ---: | ---: |
| Beam takeoff | 65.62 / 73.36 | 79.69 / 86.91 | 65.62 / 74.22 |
| Connected strange | 71.88 / 83.78 | 10.94 / 33.95 | 32.81 / 49.19 |
| Low ceiling | 100.00 / 100.00 | 50.00 / 65.31 | 64.06 / 78.32 |
| Neo left | 6.25 / 31.03 | 4.69 / 30.11 | 18.75 / 41.34 |
| Neo right | 28.12 / 53.29 | 15.62 / 39.52 | 12.50 / 38.98 |
| Ordinary | 96.88 / 98.60 | 79.69 / 91.96 | 93.75 / 97.73 |
| Wall wrap | 93.75 / 95.37 | 10.94 / 25.24 | 53.12 / 67.50 |

The held-out result favors uniform overall, including on courses with occupancy absent from train. PLR did better on the held-out hard-gap aggregate and solved three of 128 dense-course attempts on each diverse evaluation split. The flat aligned single-Neo loss accounts for the flat-Neo solve deficit, and neither arm completed a sparse course in evaluation. The V3 sampled solve drop from the start was 30.13 percentage points for uniform and 17.41 points for PLR.

This is one paired training seed at a fixed budget. The sampled evaluation attempts measure performance variation within that pair. The hard-gap counts for `3×2` and `4×2−1` each represent one course per split. The combined rank signal, frontier prior and staleness mixture were tested together. Keep the current warm-start checkpoint for V3 use, and repeat the matched comparison with more training seeds and a fixed frontier-prior control before choosing a sampler.

## Command receipts

Run from the repository root. In the table, `python` means `.\.venv\Scripts\python.exe`. Verbose output is under `artifacts/diverse-plr/logs/`. The frozen training batch inputs were copies of the reviewed `artifacts/diverse-generator/batch-v1-certified` and `artifacts/diverse-generator/batch-v2-reviewed` populations for seed 70119, placed under `artifacts/diverse-plr/batches/train/v1` and `artifacts/diverse-plr/batches/train/v2`.

| Command | Exit |
| --- | ---: |
| `python research/run.py diverse_parkour generate --seed 70120 --count 140 --workers 4 --out artifacts/diverse-plr/batches/dev/v1` | 0 |
| `python research/run.py diverse_parkour_v2 generate --seed 70120 --count 48 --workers 4 --out artifacts/diverse-plr/batches/dev/v2` | 0 |
| `python research/run.py diverse_parkour generate --seed 70121 --count 140 --workers 4 --out artifacts/diverse-plr/batches/held-out/v1` | 0 |
| `python research/run.py diverse_parkour_v2 generate --seed 70121 --count 48 --workers 4 --out artifacts/diverse-plr/batches/held-out/v2` | 0 |
| `python research/run.py diverse_splits freeze --batches artifacts/diverse-plr/batches --out artifacts/diverse-plr/frozen --workers 6` | 1 |
| `python research/run.py diverse_splits freeze --batches artifacts/diverse-plr/batches --out artifacts/diverse-plr/dataset --workers 8` | 0 |
| `python research/run.py diverse_splits verify --out artifacts/diverse-plr/dataset --expect research/data/diverse_v1_v2_split_v1.json --workers 8` | 0 |
| `python research/run.py diverse_splits generate --out artifacts/diverse-plr/regenerated --workers 8` | 0 |
| `python -m unittest discover -s tests/ppo -p test_diverse_splits.py -v` | 0 |
| `python -m unittest discover -s tests/ppo -p test_plr_sampler.py -v` | 1, 1, then 0 |
| `python -m unittest discover -s tests/ppo -p test_diverse_ppo.py -v` | 0 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 512 --groups 4 --slots 1 --rollout-steps 128 --out artifacts/diverse-plr/smoke` | 0 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler uniform --seed 70122 --steps 589824 --out artifacts/diverse-plr/uniform` | 0 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 589824 --out artifacts/diverse-plr/plr` | 0 |
| `python artifacts/diverse-plr/audit_warm_start.py` | 0 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --uniform artifacts/diverse-plr/uniform --plr artifacts/diverse-plr/plr --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr/evaluation --seed 70123 --samples 16 --slots 16` | 0 |
| Same evaluation command with `--verify-only` | 0 before and after strengthening the V3 seal checks |
| `powershell.exe -NoProfile -File .\scripts\setup-windows.ps1` | 0 |
| `$env:PARKOUR_V2_BATCH='artifacts/diverse-generator/batch-v2-reviewed'` then `powershell.exe -NoProfile -File .\scripts\verify-windows.ps1` | 0 |

Regeneration from the default seeds independently reproduced the committed freeze SHA-256, including the three manifest digests. The evaluation verification pass checked both rollout logs and all 20,604 evaluation attempts. The raw episode log SHA-256 is `ffcdfac30ccbb696a6496413ffbdca52257b1b3c63debc313626bc8ab42086f6`. Per-attempt records, pooled results for greedy and sampled modes, and the matched audit are under `artifacts/diverse-plr/evaluation/`.

The first freeze correctly rejected the duplicate candidate and produced no freeze receipt. The accepted freeze retried collisions within the same slot. An early split-test invocation also exited 1 before the tamper test wrote the changed manifest bytes. The first PLR test run exited 1 before the sampler module existed. The second found that the test's age comparison did not isolate an actual staleness difference. The final test models 20 additional visits to the mastered level and verifies rehearsal of both that level and the longer-unseen level. Two exploratory archive checks exited 1 before the successful warm-start audit. One attempted to read the pretty-printed suite as JSONL. The other reached an existing V3 helper that expects two regression suites when the current registry has more. The supplemental audit uses the 34 source hashes from the original seal directly.

The independent Sol 6.2 Medium review checked the diffs and raw split, rollout, checkpoint and evaluation artifacts. Its targeted diverse suite completed with 19 passes and one skip for the optional generated V2 replay, which needs `PARKOUR_V2_BATCH`. Its sampler suite passed all six tests. The reviewer independently validated the original V3 seal. The evaluator now enforces that same pinned benchmark and archived release evidence. The setup command completed after `uv` reported that a pre-existing Python 3.12 launcher was outside its management. The build used the pinned virtualenv Python.

Full Windows verification passed 193 PPO tests, including the generated V2 batch replay, and 69 native Studio tests. The Studio filter excluded four tests, and the Rust Python-feature invocation filtered 16 tests according to its existing scope. The optional graphics run and ignored release throughput benchmark were outside this verification. The reference Horizon checkout was clean at the pinned commit afterward.
