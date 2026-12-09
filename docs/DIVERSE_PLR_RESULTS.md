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

## Upgraded matched A/B

Both arms started from the same window-zero actor and critic as `68d9bbb`. They used training seed `70122`, 192 windows of 3,072 policy ticks, the same 188-course training pool and the same PPO settings. All 589,824 PPO rollout ticks per arm were native physics ticks from serialized spawns. The evaluation used the original split freeze, 404 courses, seed `70123`, 16 sampled attempts and one greedy attempt per course, with 16 native slots. The evaluator's single code change selects the logged feedback formula when it reconstructs training draws. The original and upgraded evaluation commands use the same episode protocol.

The upgraded PLR arm ranks mean absolute rollout GAE per level with the existing 0.30 score EMA, `beta = 1`, and 30% staleness mixture. `--prior-mode none` assigns an equal prior to every level. Uniform uses the same feedback bookkeeping and draws equiprobably. The PLR probabilities depend on observed value error and time since the last draw.

The auxiliary optimizer performs four actor updates after each PPO window at the PPO learning rate, with separate seeded draws for each term. It uses witness cross-entropy with weight 0.30, forward KL from the frozen initial actor on live states with weight 0.30, and the same KL on archived V3 training states with weight 3.0. The witness sampler gives equal total mass to each course before multiplying mass by four for hard gaps, ceilings, flat aligned Neos, dense courses and sparse routes. Both arms used the original candidate checkpoint with the same four vocabulary additions already present in the `68d9bbb` run.

Auxiliary preparation replayed all 188 certified diverse train witnesses and 112 archived V3 train witnesses, 16 from each of the seven families. The V3 states supplied initial-actor KL targets. The archive's train manifest SHA-256 is `7d5285a3ed2e01e2d4638735476691013a37064746e8e9d8ecee12ef51a41b63`, listed in the original sealed split audit. Both arms generated identical auxiliary tensor digests. Fixed offline preparation used another 41,829 native ticks per arm, 21,152 for diverse observations and 20,677 for V3 observations. The total including this preparation was 631,653 native ticks per arm.

The boundary audit found zero shared course fingerprints and raw course hashes between diverse train and each evaluation split. The frozen split retains the 16 shared dev and 17 shared held-out occupancies documented above. All 28 sealed V3 occupancies are absent from diverse train. The 112 archived V3 rehearsal courses have zero fingerprint, file hash or occupancy overlap with diverse dev, diverse held-out or sealed V3. V3 and diverse evaluation manifests supplied only exclusion metadata to the rehearsal loader. The arms and all coefficients were fixed before evaluating either held-out suite.

### Sampled solve rates

The mechanic rows use held-out courses.

| Suite or bucket | Courses | Starting actor | Old Uniform | Old PLR | Upgraded Uniform | Upgraded PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 188 | 52.56% | 53.82% | 56.62% | 55.15% | 55.82% |
| Held-out | 188 | 55.19% | 59.47% | 58.38% | 58.64% | 59.34% |
| Held-out unseen occupancy | 154 | 59.05% | 62.91% | 62.54% | 61.97% | 61.32% |
| Sealed V3 | 28 | 66.07% | 35.94% | 48.66% | 63.17% | 62.05% |
| `4+0` | 18 | 9.03% | 11.11% | 12.15% | 11.81% | 18.40% |
| `3+1` | 20 | 20.62% | 20.00% | 20.62% | 20.62% | 26.56% |
| `4×1` | 4 | 0.00% | 0.00% | 0.00% | 3.12% | 1.56% |
| `2bc` gap three | 8 | 3.12% | 0.00% | 2.34% | 18.75% | 65.62% |
| `3bc` gap three | 16 | 25.00% | 25.00% | 25.00% | 24.61% | 24.61% |
| Flat aligned single Neo | 4 | 1.56% | 42.19% | 0.00% | 6.25% | 4.69% |
| Flat aligned double Neo | 8 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Dense multi-obstacle | 8 | 1.56% | 0.00% | 2.34% | 1.56% | 16.41% |
| Sparse route | 8 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

Both upgraded arms cleared 60% on Sealed V3 and recovered much of the lost Wall wrap and Connected strange performance. The upgraded PLR actor solved 84 of 128 held-out `2bc` attempts and 21 of 128 dense attempts. The old PLR actor solved 3 of 128 in each bucket. The upgraded Uniform and PLR actors logged 2 and 1 solves, respectively, in 64 held-out `4×1` attempts. Both finished zero of 128 held-out flat double-Neo attempts and zero of 128 sparse-route attempts. Flat single-Neo performance fell from 27 of 64 for old Uniform to 4 for upgraded Uniform. Upgraded PLR finished 3 of 64, up from zero for old PLR.

Upgraded PLR finished 1,785 of 3,008 held-out attempts, four fewer than old Uniform, and both upgraded arms trailed old Uniform on unseen occupancies. Held-out greedy solves were 113 of 188 for upgraded Uniform and 112 for upgraded PLR. Sealed V3 greedy solves were 16 of 28 and 15 of 28, compared with 20 for the starting actor. This single paired seed measures the sampler under the upgraded recipe. The comparison with `68d9bbb` measures the combined recipe and scoring changes.

Dropping the prior reduced the logged PLR frontier-union share by 8.94 percentage points. Single-Neo exposure still fell from 8,192 old PLR ticks to 7,168 upgraded PLR ticks, compared with 12,288 for Uniform. Both upgraded arms visited all 188 levels. The matched PPO KL stopping rule yielded 1,628 Adam updates per parameter for Uniform and 1,704 for PLR. Each arm also completed 768 auxiliary actor steps.

**Step 4 decision.** The upgraded PLR actor is suitable as a proposal source for a bounded, native-certified witness search on mechanics related to the stronger buckets. A broad Step 4 handoff across the remaining unproven mechanics should wait for evidence on flat double Neo and sparse routes and more than one or two `4×1` solves. This pass uses one training seed and leaves the original V3 candidate as the strongest Sealed V3 checkpoint among the five actors.

### Dev bucket solve and mean progress

| Suite or bucket | Courses | Starting actor | Old Uniform | Old PLR | Upgraded Uniform | Upgraded PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4+0` | 18 | 9.03% / 23.34% | 11.11% / 38.93% | 12.15% / 39.34% | 13.54% / 38.89% | 23.61% / 46.88% |
| `3+1` | 20 | 20.31% / 33.19% | 20.00% / 45.04% | 20.94% / 45.41% | 22.19% / 45.00% | 31.25% / 52.19% |
| `4×1` | 4 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 9.38% / 9.38% | 3.12% / 3.12% |
| `2bc` gap three | 8 | 3.12% / 12.54% | 0.00% / 24.43% | 2.34% / 25.67% | 28.91% / 49.61% | 78.12% / 92.30% |
| `3bc` gap three | 16 | 25.00% / 36.39% | 25.00% / 44.08% | 24.61% / 43.53% | 24.61% / 42.77% | 24.61% / 43.69% |
| Flat aligned single Neo | 4 | 3.12% / 3.12% | 50.00% / 50.00% | 0.00% / 0.00% | 3.12% / 3.12% | 0.00% / 0.00% |
| Flat aligned double Neo | 8 | 0.00% / 15.52% | 0.00% / 24.31% | 0.00% / 24.22% | 0.00% / 22.68% | 0.00% / 24.31% |
| Dense multi-obstacle | 8 | 0.78% / 25.72% | 0.00% / 48.74% | 2.34% / 49.89% | 5.47% / 48.85% | 28.12% / 66.61% |
| Sparse route | 8 | 0.00% / 7.27% | 0.00% / 13.86% | 0.00% / 13.62% | 0.00% / 13.65% | 0.00% / 13.86% |

### Held-out bucket solve and mean progress

Each cell gives sampled solve rate and mean route progress.

| Suite or bucket | Courses | Starting actor | Old Uniform | Old PLR | Upgraded Uniform | Upgraded PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4+0` | 18 | 9.03% / 22.97% | 11.11% / 38.21% | 12.15% / 39.23% | 11.81% / 39.01% | 18.40% / 45.95% |
| `3+1` | 20 | 20.62% / 33.17% | 20.00% / 44.39% | 20.62% / 45.00% | 20.62% / 45.11% | 26.56% / 51.36% |
| `4×1` | 4 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 3.12% / 3.12% | 1.56% / 1.56% |
| `2bc` gap three | 8 | 3.12% / 17.08% | 0.00% / 24.43% | 2.34% / 25.67% | 18.75% / 43.63% | 65.62% / 89.66% |
| `3bc` gap three | 16 | 25.00% / 33.71% | 25.00% / 43.27% | 25.00% / 43.80% | 24.61% / 42.77% | 24.61% / 43.59% |
| Flat aligned single Neo | 4 | 1.56% / 1.56% | 42.19% / 42.19% | 0.00% / 0.00% | 6.25% / 6.25% | 4.69% / 4.69% |
| Flat aligned double Neo | 8 | 0.00% / 9.94% | 0.00% / 22.68% | 0.00% / 23.91% | 0.00% / 22.46% | 0.00% / 24.31% |
| Dense multi-obstacle | 8 | 1.56% / 25.46% | 0.00% / 47.11% | 2.34% / 49.59% | 1.56% / 48.91% | 16.41% / 64.74% |
| Sparse route | 8 | 0.00% / 7.47% | 0.00% / 13.86% | 0.00% / 13.68% | 0.00% / 13.86% | 0.00% / 13.65% |

### Sealed V3 family solve and mean progress

| Suite or bucket | Courses | Starting actor | Old Uniform | Old PLR | Upgraded Uniform | Upgraded PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Beam takeoff | 4 | 65.62% / 73.36% | 79.69% / 86.91% | 65.62% / 74.22% | 75.00% / 79.22% | 78.12% / 82.03% |
| Connected strange | 4 | 71.88% / 83.78% | 10.94% / 33.95% | 32.81% / 49.19% | 65.62% / 75.30% | 73.44% / 81.46% |
| Low ceiling | 4 | 100.00% / 100.00% | 50.00% / 65.31% | 64.06% / 78.32% | 78.12% / 85.56% | 76.56% / 83.35% |
| Neo left | 4 | 6.25% / 31.03% | 4.69% / 30.11% | 18.75% / 41.34% | 28.12% / 51.76% | 12.50% / 36.10% |
| Neo right | 4 | 28.12% / 53.29% | 15.62% / 39.52% | 12.50% / 38.98% | 25.00% / 48.02% | 20.31% / 44.64% |
| Ordinary | 4 | 96.88% / 98.60% | 79.69% / 91.96% | 93.75% / 97.73% | 98.44% / 99.61% | 96.88% / 98.71% |
| Wall wrap | 4 | 93.75% / 95.37% | 10.94% / 25.24% | 53.12% / 67.50% | 71.88% / 80.97% | 76.56% / 84.33% |

### Training sampling share

Each cell gives PPO rollout ticks and share. Buckets overlap.

| Train bucket | Old Uniform | Old PLR | Upgraded Uniform | Upgraded PLR | PLR shift vs. old |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 589,824 / 100.00% | 589,824 / 100.00% | 589,824 / 100.00% | 589,824 / 100.00% | +0.00 pp |
| V1 general | 444,160 / 75.30% | 399,872 / 67.80% | 444,160 / 75.30% | 450,304 / 76.35% | +8.55 pp |
| Frontier union | 92,416 / 15.67% | 159,744 / 27.08% | 92,416 / 15.67% | 107,008 / 18.14% | -8.94 pp |
| Hard gap union | 84,224 / 14.28% | 155,392 / 26.35% | 84,224 / 14.28% | 105,472 / 17.88% | -8.46 pp |
| `4+0` | 56,064 / 9.51% | 134,400 / 22.79% | 56,064 / 9.51% | 85,760 / 14.54% | -8.25 pp |
| `3+1` | 59,648 / 10.11% | 137,728 / 23.35% | 59,648 / 10.11% | 90,880 / 15.41% | -7.94 pp |
| `4×1` | 11,520 / 1.95% | 9,984 / 1.69% | 11,520 / 1.95% | 8,192 / 1.39% | -0.30 pp |
| `2bc` gap three | 24,832 / 4.21% | 46,848 / 7.94% | 24,832 / 4.21% | 39,424 / 6.68% | -1.26 pp |
| `3bc` gap three | 49,920 / 8.46% | 93,696 / 15.89% | 49,920 / 8.46% | 57,856 / 9.81% | -6.08 pp |
| Flat aligned single Neo | 12,288 / 2.08% | 8,192 / 1.39% | 12,288 / 2.08% | 7,168 / 1.22% | -0.17 pp |
| Flat aligned double Neo | 24,576 / 4.17% | 35,072 / 5.95% | 24,576 / 4.17% | 21,504 / 3.65% | -2.30 pp |
| Dense multi-obstacle | 24,576 / 4.17% | 66,816 / 11.33% | 24,576 / 4.17% | 48,128 / 8.16% | -3.17 pp |
| Sparse route | 23,808 / 4.04% | 63,488 / 10.76% | 23,808 / 4.04% | 34,304 / 5.82% | -4.95 pp |

### Checkpoints and raw evidence

The upgraded `episodes.jsonl` SHA-256 is `66e008b3998ea71a21b9f7725528177570eea1b93a480135a169057b6d17ab1c`. The starting actor's raw attempts matched the original log exactly on all 404 courses. Verification reconstructed 192 windows per arm and checked all 20,604 attempts, with 16 sampled and one greedy attempt per course per actor.

| Arm | Final actor SHA-256 | Rollout log SHA-256 |
| --- | --- | --- |
| Upgraded Uniform | `c90b8a6d6d1a2f10887a47d1c9e2a3cdb7233bd1a1061a92b85a379179f4bc8b` | `0f10fa802b5f169f7a6160da8d481eb1d54ea5b3c34d46a8b053a8f3a804adaa` |
| Upgraded PLR | `68068bada4798bd087b22391e3db7ae21faa062a6cc09e0d1ac9b995f035b03a` | `bb9c589fa0131ea1fb3da06af0e82197eedebcc3328e5bb31e6505c77dfc3915` |

### Command receipts

Commands ran from the repository root. `python` denotes `.\.venv\Scripts\python.exe`. Wall times are external elapsed seconds, including process startup. Verbose output is under `artifacts/diverse-plr-v2/logs/`.

| Command | Exit | Seconds |
| --- | ---: | ---: |
| `python -m unittest discover -s tests/ppo -p test_plr_sampler.py -v` | 0 | 0.72 |
| `python -m unittest discover -s tests/ppo -p test_diverse_ppo.py -v` | 0 | 4.09 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler uniform --seed 70122 --steps 3072 --prior-mode none --bc-weight 0.30 --live-kl-weight 0.30 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --out artifacts/diverse-plr-v2/smoke` | 0 | 26.35 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler uniform --seed 70122 --steps 589824 --prior-mode none --bc-weight 0.30 --bc-hard-weight 4 --live-kl-weight 0.30 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --v3-courses-per-family 16 --aux-batches 4 --out artifacts/diverse-plr-v2/uniform` | 0 | 342.52 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 589824 --prior-mode none --bc-weight 0.30 --bc-hard-weight 4 --live-kl-weight 0.30 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --v3-courses-per-family 16 --aux-batches 4 --out artifacts/diverse-plr-v2/plr` | 0 | 340.18 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --uniform artifacts/diverse-plr/uniform --plr artifacts/diverse-plr/plr --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr/evaluation --seed 70123 --samples 16 --slots 16 --verify-only` | 0 | 4.18 |
| `python artifacts/diverse-plr-v2/audit_boundary.py` | 0 | 4.16 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --uniform artifacts/diverse-plr-v2/uniform --plr artifacts/diverse-plr-v2/plr --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-v2/evaluation --seed 70123 --samples 16 --slots 16` | 0 | 292.52 |
| Same upgraded evaluation command with `--verify-only` | 0 | 4.21 |
| `python artifacts/diverse-plr-v2/summarize.py` | 0 | 0.29 |
| Independent repeat of the upgraded evaluation command with `--verify-only` | 0 | 4.58 |
| `python artifacts/diverse-plr-v2/logs/adversarial-review-raw.py` | 1, then 0 | 4.80, then 22.76 |
| `powershell.exe -NoProfile -File .\scripts\setup-windows.ps1` | 0 | 6.99 |
| `$env:PARKOUR_V2_BATCH='artifacts/diverse-generator/batch-v2-reviewed'; powershell.exe -NoProfile -File .\scripts\verify-windows.ps1` | 0 | 283.85 |

The independent Sol 6.2 Medium reviewer found no blocking issues. It rebuilt both sampler states and all 384 draw windows, checked the actual checkpoint tensors and boundaries, regenerated all auxiliary tensors and replayed 153 evaluation attempts in native physics across the three suites and three actors. The first invocation of the independent script failed on a reviewer-side family-label spelling error. The corrected run passed. The standard `--verify-only` command verifies raw receipt consistency. The reviewer separately exercised native physics with the complete auxiliary replay and the evaluation spot check.

Windows setup used the pinned virtualenv after `uv` warned about a pre-existing Python launcher outside its management. Full Windows verification passed 197 PPO tests, including the generated V2 batch replay, and 69 native Studio tests. The standard Studio and Rust Python-feature selections filtered four and 16 tests, respectively. Optional graphics and the ignored release throughput benchmark were outside this verification. The reference Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf` afterward.

## Scaled diverse PLR

The scale experiment uses the same frozen evaluation courses, Action v7, native
Horizon tick and serialized evaluation spawn. Live-observation KL is zero.
Actor-only auxiliary updates use certified diverse witness BC at weight `0.30`,
with a `4×` relative hard-course weight, and archived V3 train KL at weight `3`.
The V3 archive has 112 courses drawn from the pinned V3 train manifest, 16 per
family. Witness prefixes restore native velocity, pose and ordered route state
from the certified seed and inputs. The trainer counts prefix replay ticks
separately from the one-tick PPO policy budget.

### Stage A recipe gate

Both Stage A runs start from `candidate.pt` with training seed `70122`, 188
train courses and 589,824 policy ticks. The original 188-course population
has evaluation occupancy matches recorded in the frozen receipt. The runner
retained all 188 levels for PPO and used the 154 courses that clear both
evaluation exclusions for diverse BC and staged starts. The initial gate
evaluated dev and Sealed V3. The single adjustment was evaluated on dev.

Both Stage A runs also used all 188 train manifest rows to extend the starting
action vocabulary. The reviewer traced one added packet, `(1, 2, 1, 1, 0, 0, 0)`,
only to `diverse-v2-111e7-029-neo-1-aligned-dyp0-r3-edge`, a train course whose
occupancy matches two dev and two held-out courses. This is an action-label
dependency on the historical train population. Stage B warm-started from the
original candidate and built its vocabulary entirely from the disjoint pool.

| Metric | `ea7bc57` PLR | Stage A at 0.30 | Dev-only adjustment at 0.35 |
| --- | ---: | ---: | ---: |
| Dev sampled solve | 55.82% | 60.07% | 60.37% |
| Dev flat single Neo sampled solve | 0.00% | 14.06% | 29.69% |
| Dev flat double Neo sampled solve | 0.00% | 0.00% | 0.78% |
| Dev `4×1` sampled solve | 3.12% | 1.56% | 0.00% |
| Dev dense sampled solve | 28.12% | 28.91% | 28.91% |
| Dev sparse sampled solve | 0.00% | 0.00% | 0.00% |
| Sealed V3 sampled solve | 62.05% | 63.62% | — |

The initial run cleared the V3 retention threshold with 285/448 sampled solves.
The two-bucket improvement criterion remained inconclusive. Single Neo improved
clearly, while dense added one solve and lost 1.35 percentage points of mean
progress. Raising the staged-start probability to `0.35` increased single Neo
to 19/64 and produced one double Neo solve in 128 attempts. The one double Neo
solve is early evidence. Stage B locked `0.35` on this dev evidence, before the
Stage A held-out evaluation. The original Stage A actor later scored 61.67%
sampled on held-out with 16 attempts per course.

The first Stage A run used 3,664 witness starts and 179,357 prefix ticks across
14,150 resets. The adjustment used 4,379 witness starts and 208,683 prefix ticks
across 14,376 resets. Each run had 1,716 available exact prefixes. Reset totals
include the initial vector reset in each rollout window and automatic terminal
resets.

### Certified scaled training pool

The committed [scaled pool receipt](../research/data/diverse_plr_scale_train_v1.json)
binds 1,090 accepted train definitions and Action v7 witnesses to manifest
SHA-256 `b125ad414d4e8a750ac4064ec970d5d9da65dfa2d7ea2986cd98c10ce9bdb81b`.
The pool has 955 V1 courses, 135 V2 courses and 1,078 distinct occupancies.
Every accepted witness passed an independent native replay and its original
generator's certification. The standard generator seed set was `70119` and
`70124`–`70129`.

| Seed | Accepted courses |
| --- | ---: |
| 70119 | 154 |
| 70124 | 159 |
| 70125 | 158 |
| 70126 | 153 |
| 70127 | 155 |
| 70128 | 154 |
| 70129 | 157 |

| Evaluation suite | Shared Course v1 fingerprints | Shared block occupancies |
| --- | ---: | ---: |
| Dev | 0 | 0 |
| Held-out | 0 | 0 |
| Sealed V3 | 0 | 0 |

The standard candidates contributed 248 rejections. The receipt lists 247
evaluation occupancy collisions, including 25 concurrent evaluation fingerprint
collisions, and one duplicate train fingerprint. The first five added seeds
left 913 eligible courses and removed all standard flat single Neo and `4×1`
drills through occupancy exclusion. The sixth seed and 24 widened runway
variants supplied the larger pool. The variants retain the original jump lip
and obstacle geometry, add contiguous support to the approach, and pass the
full native V2 oracle and walking-shortcut checks. Variant construction uses the
published recipe bank. The frozen course bytes are used to enforce exclusions.

### Stage A and pool command receipts

Commands ran from the repository root. `python` denotes `.\.venv\Scripts\python.exe`.
Times are external elapsed seconds. Verbose logs and checkpoint files are under
`artifacts/diverse-plr-scale/`.

| Command | Exit | Seconds |
| --- | ---: | ---: |
| `python -m unittest discover -s tests/ppo -p test_diverse_ppo.py -v` | 0 | 9.35 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --uniform artifacts/diverse-plr-v2/uniform --plr artifacts/diverse-plr-v2/plr --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-v2/evaluation --seed 70123 --samples 16 --slots 16 --verify-only` | 0 | 5.88 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 589824 --prior-mode none --bc-weight 0.30 --bc-hard-weight 4 --live-kl-weight 0 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --v3-courses-per-family 16 --aux-batches 4 --staged-start-prob 0.30 --out artifacts/diverse-plr-scale/stage-a` | 0 | 413.79 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-gate --seed 70123 --samples 16 --slots 16 --suites dev v3` | 0 | 61.97 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-gate --seed 70123 --samples 16 --slots 16 --suites dev v3 --verify-only` | 0 | 3.82 |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 589824 --prior-mode none --bc-weight 0.30 --bc-hard-weight 4 --live-kl-weight 0 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --v3-courses-per-family 16 --aux-batches 4 --staged-start-prob 0.35 --out artifacts/diverse-plr-scale/stage-a-adjustment` | 0 | 402.69 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a-adjustment --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-adjustment-dev --seed 70123 --samples 16 --slots 16 --suites dev` | 0 | 68.04 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a-adjustment --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-adjustment-dev --seed 70123 --samples 16 --slots 16 --suites dev --verify-only` | 0 | 3.51 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-held-out --seed 70123 --samples 16 --slots 16 --suites held-out` | 0 | 80.39 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-a --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-a-held-out --seed 70123 --samples 16 --slots 16 --suites held-out --verify-only` | 0 | 6.15 |
| `python research/run.py diverse_train_pool --dataset artifacts/diverse-plr/dataset --batches artifacts/diverse-plr-scale/batches --out artifacts/diverse-plr-scale/train-pool --workers 10` | 1 | 3.78 |
| `python research/run.py diverse_train_pool --dataset artifacts/diverse-plr/dataset --batches artifacts/diverse-plr-scale/batches --out artifacts/diverse-plr-scale/pool --workers 10` | 1 | 14.49 |
| `python artifacts/diverse-plr-scale/preview-variants.py` | 0 | 7.98 |
| `python research/run.py diverse_train_pool --dataset artifacts/diverse-plr/dataset --batches artifacts/diverse-plr-scale/batches --out artifacts/diverse-plr-scale/train-pool-v1 --workers 10` | 0 | 185.38 |
| `python research/run.py diverse_train_pool --dataset artifacts/diverse-plr/dataset --out artifacts/diverse-plr-scale/train-pool-v1 --workers 10 --verify-only` | 0 | 178.89 |

| Additional seed generation command | Exit | Seconds |
| --- | ---: | ---: |
| `python research/run.py diverse_parkour generate --seed 70124 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70124/v1` | 1 | ~38.36 |
| `python research/run.py diverse_parkour_v2 generate --seed 70124 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70124/v2` | 0 | 100.23 |
| `python research/run.py diverse_parkour generate --seed 70125 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70125/v1` | 0 | 72.55 |
| `python research/run.py diverse_parkour_v2 generate --seed 70125 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70125/v2` | 0 | 71.87 |
| `python research/run.py diverse_parkour generate --seed 70126 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70126/v1` | 1 | 34.53 |
| `python research/run.py diverse_parkour_v2 generate --seed 70126 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70126/v2` | 0 | 157.81 |
| `python research/run.py diverse_parkour generate --seed 70127 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70127/v1` | 0 | 68.43 |
| `python research/run.py diverse_parkour_v2 generate --seed 70127 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70127/v2` | 0 | 92.99 |
| `python research/run.py diverse_parkour generate --seed 70128 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70128/v1` | 0 | 38.33 |
| `python research/run.py diverse_parkour_v2 generate --seed 70128 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70128/v2` | 0 | 155.12 |
| `python research/run.py diverse_parkour generate --seed 70129 --count 140 --workers 10 --out artifacts/diverse-plr-scale/batches/70129/v1` | 0 | 57.22 |
| `python research/run.py diverse_parkour_v2 generate --seed 70129 --count 48 --workers 10 --out artifacts/diverse-plr-scale/batches/70129/v2` | 0 | 166.88 |

The first V1 generation time is estimated from the log timestamps because the
PowerShell wrapper exited when the native command wrote the quota error. The
V1 generators for `70124` and `70126` each exhausted at least one quota slot.
The builder considered only their published rows and independently replayed
all accepted witnesses. The first pool build encountered the V1 generator's
nested source-directory layout. The next build found 913 courses after
deduplication and the evaluation boundary filter. The final build used the
sixth seed and the recertified runway variants. The repeat `--verify-only`
replayed all 1,090 courses again.

### Stage B at 5,000,000 policy ticks

Stage B warm-started from the original `candidate.pt` and ran seed `70122`
on the 1,090-course pool. Each of the 2,000 windows drew 10 levels with two
slots per level and 125 one-tick decisions per slot. The 2,500-tick windows
and 250-example minibatches allow an exact budget with ten equal minibatches
per epoch. The 5M run used 42,072 staged resets across 120,084 resets, with
1,813,837 native prefix ticks outside the PPO budget. It exercised all 1,090
levels and used an archive of 11,950 available witness prefixes. Training took
2,998.36 external seconds, including startup and the five dev checks.

The final checkpoint was evaluated from the serialized spawn with seed
`70123`, 16 sampled attempts and one greedy attempt per course. The 404
courses consist of 188 dev, 188 held-out and 28 Sealed V3. The held-out unseen
occupancy row uses the same 154 courses as the previous comparisons, defined
against the original 188-course train manifest. All 188 held-out courses are
occupancy-disjoint from the scaled pool. The Stage A progression column is
the original 0.30 run. Each cell gives sampled solve rate and mean route
progress.

| Metric | Starting actor | 68d9bbb Uniform | 68d9bbb PLR | ea7bc57 Uniform | ea7bc57 PLR | Stage A PLR | Stage B PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 52.56% / 57.44% | 53.82% / 61.04% | 56.62% / 62.77% | 55.15% / 61.82% | 55.82% / 62.09% | 60.07% / 66.29% | 78.86% / 82.78% |
| Held-out | 55.19% / 60.91% | 59.47% / 68.12% | 58.38% / 65.17% | 58.64% / 64.83% | 59.34% / 66.01% | 61.67% / 68.54% | 78.96% / 83.02% |
| Held-out unseen occupancy | 59.05% / 66.04% | 62.91% / 73.47% | 62.54% / 70.83% | 61.97% / 69.53% | 61.32% / 69.46% | 64.00% / 72.39% | 83.32% / 88.28% |
| Sealed V3 | 66.07% / 76.49% | 35.94% / 53.29% | 48.66% / 63.90% | 63.17% / 74.35% | 62.05% / 72.95% | 63.62% / 73.75% | 64.51% / 74.03% |

#### Dev hard buckets

| Metric | Starting actor | 68d9bbb Uniform | 68d9bbb PLR | ea7bc57 Uniform | ea7bc57 PLR | Stage A PLR | Stage B PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4+0 | 9.03% / 23.34% | 11.11% / 38.93% | 12.15% / 39.34% | 13.54% / 38.89% | 23.61% / 46.88% | 23.61% / 45.82% | 54.17% / 69.91% |
| 3+1 | 20.31% / 33.19% | 20.00% / 45.04% | 20.94% / 45.41% | 22.19% / 45.00% | 31.25% / 52.19% | 31.56% / 51.55% | 59.06% / 73.23% |
| 4×1 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 9.38% / 9.38% | 3.12% / 3.12% | 1.56% / 1.56% | 29.69% / 29.69% |
| 2bc | 3.12% / 12.54% | 0.00% / 24.43% | 2.34% / 25.67% | 28.91% / 49.61% | 78.12% / 92.30% | 78.91% / 91.60% | 92.97% / 97.46% |
| 3bc | 25.00% / 36.39% | 25.00% / 44.08% | 24.61% / 43.53% | 24.61% / 42.77% | 24.61% / 43.69% | 25.00% / 43.64% | 52.34% / 67.81% |
| Flat single Neo | 3.12% / 3.12% | 50.00% / 50.00% | 0.00% / 0.00% | 3.12% / 3.12% | 0.00% / 0.00% | 14.06% / 14.06% | 29.69% / 29.69% |
| Flat double Neo | 0.00% / 15.52% | 0.00% / 24.31% | 0.00% / 24.22% | 0.00% / 22.68% | 0.00% / 24.31% | 0.00% / 23.65% | 2.34% / 25.79% |
| Dense multi-obstacle | 0.78% / 25.72% | 0.00% / 48.74% | 2.34% / 49.89% | 5.47% / 48.85% | 28.12% / 66.61% | 28.91% / 65.26% | 45.31% / 73.25% |
| Sparse route | 0.00% / 7.27% | 0.00% / 13.86% | 0.00% / 13.62% | 0.00% / 13.65% | 0.00% / 13.86% | 0.00% / 13.62% | 52.34% / 59.83% |

#### Held-out hard buckets

| Metric | Starting actor | 68d9bbb Uniform | 68d9bbb PLR | ea7bc57 Uniform | ea7bc57 PLR | Stage A PLR | Stage B PLR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4+0 | 9.03% / 22.97% | 11.11% / 38.21% | 12.15% / 39.23% | 11.81% / 39.01% | 18.40% / 45.95% | 18.40% / 44.24% | 40.97% / 58.60% |
| 3+1 | 20.62% / 33.17% | 20.00% / 44.39% | 20.62% / 45.00% | 20.62% / 45.11% | 26.56% / 51.36% | 26.88% / 50.13% | 46.88% / 62.74% |
| 4×1 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 3.12% / 3.12% | 1.56% / 1.56% | 0.00% / 0.00% | 50.00% / 50.00% |
| 2bc | 3.12% / 17.08% | 0.00% / 24.43% | 2.34% / 25.67% | 18.75% / 43.63% | 65.62% / 89.66% | 67.19% / 87.65% | 92.97% / 98.41% |
| 3bc | 25.00% / 33.71% | 25.00% / 43.27% | 25.00% / 43.80% | 24.61% / 42.77% | 24.61% / 43.59% | 25.00% / 43.83% | 37.11% / 54.22% |
| Flat single Neo | 1.56% / 1.56% | 42.19% / 42.19% | 0.00% / 0.00% | 6.25% / 6.25% | 4.69% / 4.69% | 10.94% / 10.94% | 12.50% / 12.50% |
| Flat double Neo | 0.00% / 9.94% | 0.00% / 22.68% | 0.00% / 23.91% | 0.00% / 22.46% | 0.00% / 24.31% | 0.00% / 24.05% | 3.91% / 26.79% |
| Dense multi-obstacle | 1.56% / 25.46% | 0.00% / 47.11% | 2.34% / 49.59% | 1.56% / 48.91% | 16.41% / 64.74% | 17.19% / 61.70% | 46.88% / 75.20% |
| Sparse route | 0.00% / 7.47% | 0.00% / 13.86% | 0.00% / 13.68% | 0.00% / 13.86% | 0.00% / 13.65% | 0.00% / 13.62% | 20.31% / 31.65% |

#### Dev learning curve

| Policy ticks | Sampled dev solve | Greedy dev solve | Mean sampled progress | Wall clock (min) |
| --- | ---: | ---: | ---: | ---: |
| 1,000,000 | 66.76% | 65.96% | 71.92% | 12.24 |
| 2,000,000 | 67.02% | 71.28% | 73.21% | 21.82 |
| 3,000,000 | 73.14% | 77.66% | 78.35% | 31.22 |
| 4,000,000 | 77.13% | 83.51% | 81.38% | 40.64 |
| 5,000,000 | 77.79% | 79.79% | 82.21% | 49.91 |

Dev cells give sampled solve rate and mean route progress.

| Dev bucket | 1M | 2M | 3M | 4M | 5M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4+0 | 30.56% / 49.60% | 37.50% / 57.40% | 56.94% / 72.03% | 48.61% / 66.30% | 48.61% / 64.68% |
| 3+1 | 37.50% / 54.64% | 43.75% / 61.66% | 61.25% / 74.83% | 53.75% / 69.67% | 53.75% / 68.21% |
| 4×1 | 0.00% / 0.00% | 6.25% / 6.25% | 62.50% / 62.50% | 50.00% / 50.00% | 37.50% / 37.50% |
| 2bc | 93.75% / 98.44% | 78.12% / 88.92% | 93.75% / 98.05% | 90.62% / 97.66% | 93.75% / 97.27% |
| 3bc | 25.00% / 44.08% | 39.06% / 56.06% | 54.69% / 69.51% | 46.88% / 63.26% | 45.31% / 61.64% |
| Flat single Neo | 0.00% / 0.00% | 18.75% / 18.75% | 18.75% / 18.75% | 25.00% / 25.00% | 31.25% / 31.25% |
| Flat double Neo | 0.00% / 24.31% | 0.00% / 23.00% | 0.00% / 23.87% | 0.00% / 24.96% | 0.00% / 24.31% |
| Dense multi-obstacle | 43.75% / 72.74% | 31.25% / 65.05% | 43.75% / 71.92% | 40.62% / 72.61% | 43.75% / 71.57% |
| Sparse route | 0.00% / 13.86% | 28.12% / 39.11% | 59.38% / 65.15% | 43.75% / 51.57% | 40.62% / 48.96% |

Cumulative PLR policy tick shares. Buckets overlap.

| Training bucket | 1M | 2M | 3M | 4M | 5M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frontier union | 12.70% | 12.15% | 12.83% | 13.47% | 14.74% |
| V1 general | 86.83% | 87.33% | 86.68% | 86.03% | 84.78% |
| 4+0 | 12.25% | 11.64% | 12.33% | 12.96% | 14.21% |
| 3+1 | 12.25% | 11.64% | 12.33% | 12.96% | 14.21% |
| 4×1 | 0.47% | 0.53% | 0.49% | 0.50% | 0.48% |
| 2bc | 3.72% | 3.04% | 2.79% | 2.78% | 2.82% |
| 3bc | 8.53% | 8.60% | 9.54% | 10.18% | 11.39% |
| Flat single Neo | 0.45% | 0.51% | 0.49% | 0.51% | 0.52% |
| Flat double Neo | 1.70% | 1.73% | 1.64% | 1.72% | 2.34% |
| Dense multi-obstacle | 5.42% | 4.76% | 4.43% | 4.50% | 5.16% |
| Sparse route | 6.83% | 6.88% | 7.90% | 8.46% | 9.05% |

Stage B improved sampled held-out solve by 19.61 percentage points over
`ea7bc57` PLR, and improved the historical unseen-occupancy subset by 22.00
points. Sealed V3 reached 64.51%, 2.46 points above `ea7bc57` PLR and above
the 62% retention target. Held-out `4×1` reached 32/64 solves, dense reached
60/128 and sparse route reached 26/128. Flat double Neo reached 5/128 and
flat single Neo reached 8/64, below the Old Uniform single Neo result of
27/64. The Stage B run changes the training pool, rollout dimensions and
tick budget together. One training seed provides a progression result without
isolating the separate effects of those changes.

The dev curve gained 11.04 points across 1M–5M, with 0.66 points in the last
million. The curve uses four sampled attempts per course at each point, so
the 77.79% at 5M and 78.86% in the final dev evaluation come from different
sample counts. Sparse-route and `4×1` dev checks peaked at 3M. Prioritize
policy-guided bootstrapping for flat Neos and sparse routes next. The double
Neo solve rate remains low on both benchmark partitions, and the late dev
curve provides limited evidence that a longer run alone will resolve it.

#### Stage B evidence

| Artifact | SHA-256 |
| --- | --- |
| Final actor | `49d17c53d8947846a78b94034772692f8859fe65422435f71dabfd429e68c8ec` |
| Final PPO checkpoint | `8bda5752e940568ebb445c9e40876390783265bb4cf543794ae3c578579faa62` |
| Final auxiliary and RNG resume state | `0f79b8d2b51f766d9b3472e3dabb5a616fd9e1e0affdc09b02bc9b589919f052` |
| Rollouts JSONL | `e5da616033c2fc0beb8141671738446c280307f4766337e89263eedc747403d2` |
| Dev learning curve JSONL | `56360edf3d3772acef7f5d799a0ce891beeeca11ce3baeee47ec5efe9a0cb22a` |
| Final evaluation attempts JSONL | `e85aef96882e0b97401e80a0d988363f0540feb5de09f9a483fbab3705e440c3` |

The evaluator checked all 2,000 rollout windows, reconstructed the sampler,
checked the five dev checkpoint receipts and counted 6,868 seed-checked final
attempts. The evaluation reuses the frozen spawn protocol and adds a
single-arm invocation for the expanded train pool.

#### Stage B command receipts

| Command | Exit | Seconds |
| --- | ---: | ---: |
| `python research/run.py diverse_ppo --dataset artifacts/diverse-plr/dataset --train-pool artifacts/diverse-plr-scale/train-pool-v1 --checkpoint artifacts/v3-campaign/frozen/candidate.pt --sampler plr --seed 70122 --steps 5000000 --groups 10 --slots 2 --rollout-steps 125 --batch-size 250 --checkpoint-every 400 --dev-samples 4 --prior-mode none --bc-weight 0.30 --bc-hard-weight 4 --live-kl-weight 0 --v3-kl-weight 3 --v3-train-manifest artifacts/v3-campaign/train/manifest.jsonl --v3-courses-per-family 16 --aux-batches 4 --staged-start-prob 0.35 --out artifacts/diverse-plr-scale/stage-b` | 0 | 2998.36 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-b --train-pool artifacts/diverse-plr-scale/train-pool-v1 --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-b-evaluation --seed 70123 --samples 16 --slots 16` | 0 | 111.78 |
| `python research/run.py evaluate_diverse_ppo --dataset artifacts/diverse-plr/dataset --single-arm --plr artifacts/diverse-plr-scale/stage-b --train-pool artifacts/diverse-plr-scale/train-pool-v1 --v3-suite artifacts/v3-campaign/sealed/suite.json --out artifacts/diverse-plr-scale/stage-b-evaluation --seed 70123 --samples 16 --slots 16 --verify-only` | 0 | 14.41 |

#### Independent audit and Windows verification

A Sol 6.2 Medium reviewer independently recomputed both course identities from
the raw course bytes. It found zero overlap with each of dev, held-out and
Sealed V3 for the 1,090 Stage B levels and 112 archived V3 rehearsal courses.
It traced all staged resets to eligible Stage B levels, regenerated all
11,950 Stage B prefix hashes, and reproduced the full BC and V3 KL tensors in
native physics. It verified all five dev checkpoints and final evaluation
receipts and exactly replayed 228 attempts across the final and checkpoint
actors. All seven baseline test bodies were unchanged.

The reviewer found that continuation could accept changes to the Python
trajectory implementation under a matching recipe. The resume guard now
verifies the trajectory source files against the recorded Git commit and
checks the package and native runtime digests. The saved 5M checkpoint passed
the strengthened checks after Windows setup. The original evaluation receipts
also passed the matched evaluator after the single-arm addition.

| Command | Exit | Seconds |
| --- | ---: | ---: |
| `python artifacts/diverse-plr-scale/independent-audit.py` (reviewer's system Python) | 0 | 2.829 |
| `python artifacts/diverse-plr-scale/independent-native-audit.py eval` | 0 | 4.906 |
| `python artifacts/diverse-plr-scale/independent-native-audit.py preprocessing` | 0 | 67.424 |
| `python artifacts/diverse-plr-scale/independent-vocabulary-audit.py` | 0 | 0.267 |
| Independent repeat of the Stage B `--verify-only` command above | 0 | 14.755 |
| Independent repeat of the original upgraded matched `--verify-only` command | 0 | 3.792 |
| `python -m unittest discover -s tests/ppo -p test_diverse_ppo.py -v` after the resume fix | 0 | 11.53 |
| Repeat of the Stage B `--verify-only` command after the resume fix | 0 | 15.17 |
| `powershell.exe -NoProfile -File .\scripts\setup-windows.ps1` | 0 | 7.46 |
| `python artifacts/diverse-plr-scale/check-resume-source.py` after Windows setup | 0 | 4.25 |
| `$env:PARKOUR_V2_BATCH='artifacts/diverse-generator/batch-v2-reviewed'; powershell.exe -NoProfile -File .\scripts\verify-windows.ps1` | 0 | 545.58 |

The reviewer's first evaluator invocation used system Python and exited `1`
in 0.331 seconds because NumPy was absent. The initial native audit invocations
each exited `1` in 3.23 seconds because the review script omitted `scripts/`
from its import path. The reviewer corrected the environment and script before
the passing checks above.

Windows verification passed 202 PPO tests, including the reviewed V2 batch
replay, and 69 native Studio tests. The standard Python-feature Rust and
Studio selections filtered 16 and four tests, respectively. The release
throughput benchmark was ignored and the optional graphics check was outside
this run. The Horizon reference was clean at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`, and the frozen V1/V2 receipt and
Sealed V3 suite retained their original SHA-256 digests.

## Diverse Voxel 10k

Old Voxel is the unmodified `artifacts/v4-voxel/frozen/voxel.pt`, SHA-256
`ef1ea5b140fec5eeec879c8da47c7309c29ac94a5d45690a83290a06eaf52894`.
It ran the same 404 serialized spawns as the 5M Runway checkpoint, with seed
`70123`, one greedy attempt and 16 sampled attempts per course. The historical
held-out unseen occupancy subset keeps the original 154-course definition.

| Suite | Old Voxel sampled solve / progress | 5M Runway sampled solve / progress |
| --- | ---: | ---: |
| Dev (188) | 38.93% / 47.53% | 78.86% / 82.78% |
| Held-out (188) | 38.76% / 49.44% | 78.96% / 83.02% |
| Held-out unseen occupancy (154) | 39.69% / 52.72% | 83.32% / 88.28% |
| Sealed V3 (28) | 68.08% / 78.42% | 64.51% / 74.03% |

Old Voxel finished 75 dev, 71 held-out and 16 Sealed V3 courses greedily.
The paired 5M Runway counts were 150, 147 and 17. The Old Voxel rollout took
297.47 seconds. The episode log SHA-256 is
`e2bf977fcd4d4e9bb1355b8113ee60fbcbd930518ec7f961f6b1f70bf996b12f`.
Old Voxel and the historical 5M Runway evaluation both passed `--verify-only`.

```powershell
$dataset = 'artifacts/diverse-plr/dataset'
$sealed = 'artifacts/v3-campaign/sealed/suite.json'
$out = 'artifacts/diverse-voxel-10k/baseline-voxel-eval'
$common = @('--dataset', $dataset, '--v3-suite', $sealed, '--seed', '70123', '--samples', '16', '--slots', '16')
$old = @('--checkpoint', 'artifacts/v4-voxel/frozen/voxel.pt', '--layout', 'voxel', '--out', $out)
python research/run.py evaluate_diverse_ppo @common @old
python research/run.py evaluate_diverse_ppo @common @old --verify-only
python research/run.py evaluate_diverse_ppo @common --single-arm --plr artifacts/diverse-plr-scale/stage-b --train-pool artifacts/diverse-plr-scale/train-pool-v1 --out artifacts/diverse-plr-scale/stage-b-evaluation --verify-only
```

### 10k training, gate and final checkpoints

The train-only receipt binds 10,000 independently replayed courses to manifest SHA-256
31d65daa2ab447d24c3527cb28491ddea11722d4cde16bec04efe4266a6245e6. The population is 6,700 V1 and 3,300 V2. All
course fingerprints and block occupancies are unique. Dev, held-out and
Sealed V3 share zero fingerprints and zero block occupancies with the pool.
The independent audit checked all 2,400 V3 archive sidecars and witnesses
and found zero evaluation overlaps. Training used 112 V3 archive courses
for KL rehearsal, 16 per family.

| Dedicated V2 quota | Courses |
| --- | ---: |
| 2bc-gap3 | 350 |
| 3+1 | 350 |
| 3bc-gap3 | 350 |
| 4+0 | 350 |
| 4x1 | 350 |
| dense_multi_obstacle | 425 |
| neo-1-aligned-dyp0 | 350 |
| neo-2-aligned-dyp0 | 350 |
| sparse_route | 425 |

The 589,824-tick gate reached 50.47% dev sampled solve and
71.21% Sealed V3 sampled solve. The specified retention floor was
65.08%, three percentage points below Old Voxel. The gate measured
1,912 policy ticks per second and 4.3 minutes of preparation.
The peak resident memory measurement was 1.64 GiB. The full run used the
gate recipe with zero adjustments. The initial 19,998,720-tick launch was
stopped during witness preparation because the gate's measured throughput
placed it below the 4-hour window. The full run restarted from Old Voxel at
27,033,600 ticks, the closest forecast to four hours. The earlier V2
generation restart preserved completed seed shards and used 8–10 jump hard
continuations beginning at V2 seed 82024.

The full run consumed 27,033,600 policy ticks and took 3.27 hours,
including preparation and dev evaluation. PLR visited 10,000 of
10,000 available levels. Dev sampled solve selected window
6,512 at 77.93%. Ties select the first evaluated
checkpoint. Selection used four sampled attempts per dev course. The final
evaluation used one greedy and 16 sampled attempts from each of the frozen
404 spawns. Higher sustained throughput than the gate forecast shortened the run.

Sampled solve rate and mean route progress

| Suite | Old Voxel | 5M Runway | Diverse Voxel best-dev | Diverse Voxel final |
| --- | ---: | ---: | ---: | ---: |
| Dev (188) | 38.93% / 47.53% | 78.86% / 82.78% | 77.49% / 81.10% | 77.56% / 81.00% |
| Held-out (188) | 38.76% / 49.44% | 78.96% / 83.02% | 78.79% / 82.38% | 79.12% / 82.68% |
| Held-out unseen occupancy (154) | 39.69% / 52.72% | 83.32% / 88.28% | 81.37% / 85.76% | 81.74% / 86.09% |
| Sealed V3 (28) | 68.08% / 78.42% | 64.51% / 74.03% | 70.54% / 78.52% | 70.98% / 78.92% |

Greedy solve rate

| Suite | Old Voxel | 5M Runway | Diverse Voxel best-dev | Diverse Voxel final |
| --- | ---: | ---: | ---: | ---: |
| Dev (188) | 39.89% | 79.79% | 81.91% | 82.98% |
| Held-out (188) | 37.77% | 78.19% | 83.51% | 86.17% |
| Held-out unseen occupancy (154) | 37.66% | 82.47% | 87.01% | 90.26% |
| Sealed V3 (28) | 57.14% | 60.71% | 57.14% | 57.14% |

Diverse Voxel best-dev changed held-out sampled solve by +40.03 points
against Old Voxel and -0.17 points against 5M Runway. Its Sealed V3
score was 70.54%. The final checkpoint scored 70.98% against the 65.08%
retention floor. Final changed held-out sampled solve by +40.36 points
against Old Voxel and +0.17 points against 5M Runway.
These results use one PPO training seed.

#### Held-out mechanic buckets

Each cell gives a sampled solve rate. Mechanic buckets may overlap.

| Held-out bucket | Attempts per actor | Old Voxel | 5M Runway | Diverse Voxel best-dev | Diverse Voxel final |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4+0 | 288 | 7.64% | 40.97% | 42.36% | 43.06% |
| 3+1 | 320 | 15.31% | 46.88% | 47.81% | 48.44% |
| 4x1 | 64 | 0.00% | 50.00% | 50.00% | 60.94% |
| 2bc-gap3 | 128 | 0.00% | 92.97% | 87.50% | 90.62% |
| 3bc-gap3 | 256 | 24.61% | 37.11% | 41.41% | 40.62% |
| neo-1-aligned-dyp0 | 64 | 10.94% | 12.50% | 73.44% | 60.94% |
| neo-2-aligned-dyp0 | 128 | 0.00% | 3.91% | 38.28% | 37.50% |
| dense_multi_obstacle | 128 | 0.00% | 46.88% | 70.31% | 71.88% |
| sparse_route | 128 | 0.00% | 20.31% | 0.00% | 0.00% |

Both voxel checkpoints finished zero of the 128 sampled held-out sparse
attempts. The 5M Runway checkpoint finished 26 on those courses.

#### Dev learning curve and cumulative PLR shares

[Learning curve and benchmark chart](../artifacts/diverse-voxel-10k/learning-curve.png)

| Policy ticks | Dev sampled solve | Dev progress | V1 | V2 | Hard gaps | Flat aligned Neos | Dense | Sparse |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,250,304 | 55.32% | 62.40% | 67.40% | 32.60% | 32.60% | 6.49% | 21.66% | 3.17% |
| 2,500,608 | 59.18% | 65.47% | 67.81% | 32.19% | 32.19% | 6.82% | 22.32% | 2.95% |
| 3,750,912 | 61.70% | 67.45% | 68.47% | 31.53% | 31.53% | 8.09% | 22.04% | 2.97% |
| 5,001,216 | 65.56% | 71.28% | 68.64% | 31.36% | 31.36% | 9.07% | 22.10% | 2.93% |
| 6,251,520 | 69.02% | 73.15% | 69.61% | 30.39% | 30.39% | 8.82% | 21.61% | 2.83% |
| 7,501,824 | 68.35% | 73.34% | 70.42% | 29.58% | 29.58% | 8.80% | 20.97% | 2.74% |
| 8,752,128 | 70.48% | 75.33% | 70.58% | 29.42% | 29.42% | 8.61% | 20.74% | 2.68% |
| 10,002,432 | 71.94% | 76.12% | 70.62% | 29.38% | 29.38% | 8.44% | 20.60% | 2.65% |
| 11,252,736 | 71.68% | 76.16% | 70.82% | 29.18% | 29.18% | 8.20% | 20.41% | 2.59% |
| 12,503,040 | 72.47% | 76.95% | 71.20% | 28.80% | 28.80% | 8.02% | 20.20% | 2.56% |
| 13,753,344 | 76.06% | 79.34% | 71.67% | 28.33% | 28.33% | 7.88% | 19.76% | 2.54% |
| 15,003,648 | 76.33% | 79.84% | 72.15% | 27.85% | 27.85% | 7.78% | 19.45% | 2.47% |
| 16,253,952 | 76.33% | 79.81% | 72.84% | 27.16% | 27.16% | 7.60% | 18.96% | 2.43% |
| 17,504,256 | 76.06% | 80.02% | 73.30% | 26.70% | 26.70% | 7.48% | 18.61% | 2.38% |
| 18,754,560 | 77.53% | 80.89% | 73.69% | 26.31% | 26.31% | 7.37% | 18.33% | 2.35% |
| 20,004,864 | 77.93% | 81.21% | 74.12% | 25.88% | 25.88% | 7.24% | 18.01% | 2.33% |
| 21,255,168 | 75.27% | 78.71% | 74.53% | 25.47% | 25.47% | 7.13% | 17.74% | 2.29% |
| 22,505,472 | 77.39% | 81.00% | 74.91% | 25.09% | 25.09% | 7.01% | 17.48% | 2.26% |
| 23,755,776 | 77.26% | 80.50% | 75.28% | 24.72% | 24.72% | 6.86% | 17.23% | 2.25% |
| 25,006,080 | 77.53% | 81.06% | 75.65% | 24.35% | 24.35% | 6.73% | 16.93% | 2.24% |
| 26,256,384 | 76.73% | 80.68% | 75.94% | 24.06% | 24.06% | 6.65% | 16.73% | 2.22% |
| 27,033,600 | 76.46% | 80.58% | 76.09% | 23.91% | 23.91% | 6.61% | 16.62% | 2.23% |

#### Commands and verification

Run these commands from the repository root with the project virtual environment active.

~~~powershell
$dataset = 'artifacts/diverse-plr/dataset'
$root = 'artifacts/diverse-voxel-10k'
$pool = "$root/train-pool-10k"
$receipt = 'research/data/diverse_voxel_train_10k_v1.json'
python research/run.py diverse_voxel_pool --dataset $dataset --out $pool --workers 10
python research/run.py diverse_voxel_pool --dataset $dataset --out $pool --workers 10 --expect $receipt --verify-only
python research/run.py run_diverse_voxel_10k
python artifacts/diverse-voxel-10k/independent-audit.py
.\scripts\setup-windows.ps1
$env:PARKOUR_V2_BATCH = 'artifacts/diverse-generator/batch-v2-reviewed'
.\scripts\verify-windows.ps1
~~~

The campaign runner records the exact PPO and evaluation arguments in
logs/commands.jsonl. The full run used the verified gate decision via
python research/run.py run_diverse_voxel_10k --phase full after rescheduling.
The baseline, gate, best-dev and final benchmark receipts
passed --verify-only. Native Windows setup and verification passed. The optional
graphics run was outside the command. An initial PPO test invocation lacked
HORIZON_RESOURCES. The configured suite passed 204 tests. Windows setup was
repeated with a direct process wait after a telemetry descendant held the
launcher open. One retry loaded the native Python module in the launcher
and hit a file lock. The final run used a standard-library-only launcher.

Open the best-dev actor in Parkour Studio with the voxel checkpoint override.

~~~powershell
$env:PARKOUR_EVAL3_CHECKPOINT = (Resolve-Path 'artifacts/diverse-voxel-10k/overnight/best-dev/actor.pt').Path
.\scripts\launch-minecraft.ps1
~~~
