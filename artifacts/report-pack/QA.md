# Evidence and media QA

Historical scope is repository history through `89b4bddc256cbe0c85ed57d136b182c077c98035`. The embedded Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. This review recounts the historical outcomes below and records the observed visual coverage.

## Evaluation cohorts

The review recounted original and offset greedy and sampled finishes from 21 campaign actor logs. Trial keys matched across actors within each suite, including cross-generation runs on an unchanged suite. Keys include course ID, pose, mode, sample index, world seed and pose seed. The diverse comparison independently checks per-attempt solves, route progress, the historical occupancy tag and the complete trial keys. Every checked actor in that comparison had 6,868 matched attempts across 404 courses. [Factual audit script](scripts/qa_evidence.py)

| Cohort | Courses | Trial protocol per course and actor | Defensible comparisons |
| --- | ---: | --- | --- |
| V2 final | 18 | Seed `302750411`, one greedy and 100 sampled at original spawn, plus 12 offset poses with one greedy and three sampled each | Original sampled finishes were V2 940/1,800, V3 1,083/1,800 and V4 1,241/1,800. Greedy was 9/18, 11/18 and 12/18. |
| V3 sealed, campaign protocol | 28 | Seed `907151983`, one greedy and 100 sampled at original spawn, plus 12 offset poses with one greedy and three sampled each | V3 matched clearance, V3 Runway and V4 had 1,508, 1,896 and 1,986 sampled finishes out of 2,800. Greedy was 18/28, 20/28 and 16/28. The original Overnight actor had 702/2,800 sampled and 9/28 greedy. |
| Overnight regression | 4 | Seed `11880381`, one greedy and 256 sampled at original spawn, plus 12 offset poses with one greedy and three sampled each | V3 Runway 254/1,024, V3 matched clearance 220/1,024 and V4 219/1,024 sampled. All three ran 1/4 greedy. The four-course mean hides dependence on Helix Spire. |
| Frozen diverse evaluation | 188 dev, 188 held-out, 28 V3 sealed | Seed `70123`, one greedy and 16 sampled from serialized spawn. The unseen-occupancy subset contains 154 held-out courses under the historical train manifest. | The retrospective Overnight Clearance, V2 and V3 checkpoints, the vocabulary-extended V3 warm start, original and upgraded Uniform/PLR, 5M Runway, Old Voxel and 10k Voxel share trial keys. |

The campaign offset bank uses a 0.15-block position radius and ±12° yaw. The 16-attempt evaluation reuses the same 28 V3 course definitions with a different seed and attempt plan. The original V3 Runway checkpoint scored 1,896/2,800 (67.71%) in the campaign and 309/448 (68.97%) in the retrospective diverse evaluation. Its PLR warm start shared the 16-attempt protocol and scored 296/448 (66.07%) after action-vocabulary extension. V4/Old Voxel scored 1,986/2,800 (70.93%) and 305/448 (68.08%) in the respective protocols. Treat `historical` as a per-run role. It identifies Overnight in the V3 campaign and V3 Runway in the V4 regressions. The matched 44-channel actor is likewise distinct from the historical Overnight clearance checkpoint. [V2 raw evaluation](../v2-campaign/sealed-eval/) · [V3 raw evaluation](../v3-campaign/sealed-eval/) · [V4 raw regression](../v4-voxel/regressions/) · [Retrospective V3 raw evaluation](receipts/matched/v3-runway/episodes.jsonl) · [Diverse raw evaluation](../diverse-plr/evaluation/)

## Seal integrity and training exposure

| Recomputed input | SHA-256 |
| --- | --- |
| [V2 final suite](../v2-campaign/final/suite.json) | `c6ae3bd830f8ecab32c6e39d4e734150cb1ef89ea5f2282bb2f84a69aeaa4d97` |
| [V3 sealed suite](../v3-campaign/sealed/suite.json) | `8ab2ec578bac7ce6b8c1b41fd433047cb1babf17f62baa4d5eda73b73ffa0797` |
| [Overnight holdout manifest](../night/holdout/MANIFEST.sha256) | `19a62b1575403016f1a5e4dbf3119dbe514541256d689525494df2242404fd60` |
| [Diverse frozen split](../diverse-plr/dataset/frozen.json) | `4cce3724fb6c5b1e461a50f927d5b2939ec3a57f396a4be7e36e66c47bd048ee` |

Both campaign freeze digests bind their suite and candidate checkpoint. The timestamps place the freeze before suite creation and evaluation. The audit checked the 46 campaign course sidecars, all eight Overnight manifest entries, the 28 V3 sealed witness files and the 34 source entries named in the V3 partition audit. Recomputing the V3 partition identities from the original sources reproduced the archived partition counts and disjointness on recorded course IDs, canonical geometry and source templates. V4 ran regressions on the published banks after its own freeze. The later 10k recipe used Sealed V3 as a go/no-go input, so its V3 figure is retention evidence on a reused bank. [V2 freeze](../v2-campaign/frozen/selection.json) · [V3 freeze](../v3-campaign/frozen/selection.json) · [V3 partition audit](../v3-campaign/sealed/split-audit.json) · [V4 freeze](../v4-voxel/frozen/selection.json) · [10k gate](../diverse-voxel-10k/gate-decision.json)

The original diverse split has zero shared full-course fingerprints. Its 16 shared train/dev occupancies cover 33 dev courses, and its 17 shared train/held-out occupancies cover 34 held-out courses. Stage A retained all 188 PPO training courses. Its witness BC and staged resets used the disjoint 154-course training subset, and its vocabulary used the 188-course population. Stage B's 1,090-course pool and the 10k pool each passed separate cross-partition fingerprint and occupancy audits against dev, held-out and Sealed V3. Stage B had 1,078 unique occupancies across its 1,090 courses. The 10k pool had 10,000 unique occupancies and consisted of 6,700 V1 and 3,300 V2 courses. The 10k audit also recomputed both identities on all 2,400 archived V3 train courses and checked their witness hashes. Both scaled recipes used 112 V3 train archive courses for KL. Keep the held-out unseen subgroup fixed at the historical 154 courses when comparing actors. [Stage B audit](../diverse-plr-scale/independent-audit.py) · [10k audit](../diverse-voxel-10k/independent-audit.py) · [10k bound pool receipt](../../research/data/diverse_voxel_train_10k_v1.json)

## Zero finishes, retention and tradeoffs

- Zero sampled full-course finishes can coexist with progress. The original PLR actor recorded 0/128 on held-out double Neos with 23.91% mean progress and 0/128 on sparse routes with 13.68% progress. Upgraded PLR still logged 0/128 on both, with 24.31% and 13.65% progress. The first PLR increased frontier rollout share from 15.67% to 27.08% over Uniform. Held-out sampled solve was 58.38% versus Uniform's 59.47%, while dev rose to 56.62% versus 53.82%. The original pair tests the combined rank discount, frontier prior and staleness mixture. The upgraded experiment combined several changes, including dropping the prior and adding witness BC and V3 KL. Staged starts entered the subsequent scaled experiment. These data support a difficult-course learning bottleneck despite increased exposure. They do not establish a single causal mechanism. [Original rollouts and evaluation](../diverse-plr/) · [Upgraded rollouts and evaluation](../diverse-plr-v2/)
- The matched V3 retention sequence for the Runway line is 296/448 at warm start, 161/448 and 218/448 after original Uniform and PLR, 283/448 and 278/448 after upgraded Uniform and PLR, and 289/448 after 5M. Recovery is relative to the earlier drops. For the separately warm-started Voxel line, Old Voxel set the floor at `305/448 − 3 pp = 65.08%`. The 589,824-tick gate passed with 319/448 (71.21%). Best-dev and final scored 316/448 (70.54%) and 318/448 (70.98%). Greedy V3 was 16/28 for Old Voxel, best-dev and final, versus 17/28 for 5M Runway. Voxel best-dev was chosen at window 6,512 (20,004,864 policy ticks) by the four-sample dev curve. Its 77.93% selection metric differs from the 77.49% post-selection 16-sample dev result. [5M episodes](../diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · [10k gate decision](../diverse-voxel-10k/gate-decision.json) · [Best-dev selection](../diverse-voxel-10k/overnight/best-dev/selection.json)
- The 5M Runway run used 1,090 training levels and exactly 5,000,000 policy ticks. The 10k Voxel run used 10,000 levels and 27,033,600 policy ticks. These are matched evaluations of different training recipes, warm starts, representations and budgets. Final Voxel was ahead 2,380 to 2,375 sampled solves out of 3,008 held-out attempts (+0.17 pp) and 162 to 147 greedy out of 188. It was behind Runway on the unseen subset in sampled solves (2,014 vs. 2,053 out of 2,464) and ahead greedily (139 vs. 127 out of 154). Best-dev scored 2,370/3,008 sampled and 157/188 greedy overall, with 2,005/2,464 sampled and 134/154 greedy on the unseen subset. Use the exact denominators and one-training-seed qualification. [5M summary](../diverse-plr-scale/stage-b-evaluation/summary.json) · [10k best-dev summary](../diverse-voxel-10k/overnight-best-dev-eval/summary.json) · [10k final summary](../diverse-voxel-10k/overnight-final-eval/summary.json)
- Held-out sampled double Neo counts were 5/128 Runway, 49/128 Voxel best-dev and 48/128 Voxel final. On sparse routes the same actors finished 26/128, 0/128 and 0/128, with mean progress 31.65%, 13.24% and 13.24%. A witness demonstrates that the geometry has a certified solution. Actor misses measure performance under the logged trial protocol. A selected replay illustrates one attempt. [5M raw episodes](../diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · [10k best-dev raw episodes](../diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · [10k final raw episodes](../diverse-voxel-10k/overnight-final-eval/episodes.jsonl)

## Media and delivery checks

`qa_assets.py` inventories PNG/SVG and MP4/GIF pairs, decodes each PNG, checks the PNG density metadata and SVG viewBox, checks every GIF frame delay and decoded MP4 presentation timestamp, and checks local gallery links and coverage. The 24 trajectory PNGs were visually inspected, alongside three frames from all 48 encoded videos. PNG labels and axes were legible at review scale. The sampled video frames showed the same tracks, results and terminal holds in MP4 and GIF. For 2bc and 3bc, overhead projection visually compresses the roof and the lower platform into one plane. The voxel view shows the gap and landing beneath the roof. In the remaining-failure plate the two traces largely overlap, which the separate video panels make clear. [Media audit script](scripts/qa_assets.py)

| Comparison | PNG reviewed | Frame indices reviewed in both video formats |
| --- | --- | --- |
| 2bc | [PNG](trajectories/2bc.png) | 0, 32, 64 |
| 3-plus-1 | [PNG](trajectories/3-plus-1.png) | 0, 31, 62 |
| 3bc | [PNG](trajectories/3bc.png) | 0, 30, 60 |
| 4-by-1 | [PNG](trajectories/4-by-1.png) | 0, 45, 90 |
| 4-plus-0 | [PNG](trajectories/4-plus-0.png) | 0, 35, 69 |
| checkpoint-recovery | [PNG](trajectories/checkpoint-recovery.png) | 0, 92, 183 |
| dense-8 | [PNG](trajectories/dense-8.png) | 0, 96, 192 |
| dense-9 | [PNG](trajectories/dense-9.png) | 0, 108, 216 |
| dense-11 | [PNG](trajectories/dense-11.png) | 0, 120, 240 |
| dense-12 | [PNG](trajectories/dense-12.png) | 0, 134, 268 |
| early-ordinary | [PNG](trajectories/early-ordinary.png) | 0, 117, 234 |
| flat-double-neo | [PNG](trajectories/flat-double-neo.png) | 0, 36, 72 |
| flat-single-neo | [PNG](trajectories/flat-single-neo.png) | 0, 46, 92 |
| ordinary | [PNG](trajectories/ordinary.png) | 0, 85, 170 |
| remaining-failure | [PNG](trajectories/remaining-failure.png) | 0, 39, 78 |
| runway-regression | [PNG](trajectories/runway-regression.png) | 0, 108, 215 |
| sparse-route | [PNG](trajectories/sparse-route.png) | 0, 112, 223 |
| sparse-route-2 | [PNG](trajectories/sparse-route-2.png) | 0, 107, 214 |
| v2-to-v3 | [PNG](trajectories/v2-to-v3.png) | 0, 102, 203 |
| v3-beam-rhythm | [PNG](trajectories/v3-beam-rhythm.png) | 0, 111, 221 |
| v3-beam-takeoff | [PNG](trajectories/v3-beam-takeoff.png) | 0, 131, 262 |
| v3-connected-strange | [PNG](trajectories/v3-connected-strange.png) | 0, 136, 271 |
| v3-to-v4 | [PNG](trajectories/v3-to-v4.png) | 0, 92, 183 |
| v3-wall-wrap | [PNG](trajectories/v3-wall-wrap.png) | 0, 90, 180 |

The replay manifest binds 48 trace files and their course sidecars to the checkpoint hashes, archived episode logs and paired trial keys. The QA script cross-checked frame indices, terminal outcome, and the receipt's Studio volume limits. The trajectory generator independently replayed the exported controls in native physics. A separate offscreen test in the staged Studio loaded all 48 at tick zero, advanced each cursor, and reached every recorded final tick, totaling 5,267 playback ticks. [Studio replay manifest](studio-replays/manifest.json) · [Offscreen playback receipt](receipts/studio-playback.json)

The first visual pass opened all 21 figure PNGs at up to 1,250 pixels wide. The early PLR comparison and Studio screenshot montage brought the total to 23. Both additions were inspected at the same scale. Changed visuals were checked again, and thumbnails for the other figures matched the version already inspected.

The final pass checked the assembled gallery and draft against the raw results. It reopened the Studio montage, validated all four framebuffer source hashes, and checked the corrected PLR diagram against both scaled run configs. The scorecard shows 12 distinct actor rows. The full-suite audit reads 13 entries because each of the original and upgraded experiments logs the same vocabulary-extended warm start. The historical TSV records 32 arm/suite combinations, including the gate's dev and V3 rows. The newer retrospective evaluations carry their own receipts.

| Figure | Finding |
| --- | --- |
| `benchmark-archived-suites` | The revised subtitle clears the column labels. |
| `held-out-mechanic-heatmaps` | The revised layout separates the subtitle from the axes. |
| `sealed-v3-diverse-retention` | The revised layout separates the subtitle from the columns. |
| `sealed-v3-seven-families` | The revised subtitle clears the panel heading. |
| `early-staged-progression` | The legend now clears the full-course line. |
| `plr-training-share` | The legend now clears the V1 curve. |
| `ppo-plr-bc-staged-kl` | The revised flow card identifies absolute GAE and the 30% staleness mixture. The removed solve-rate discount applied to the first PLR comparison. |
| `benchmark-frozen-spawns` | Revised render includes the retrospective Clearance, V2 and unextended V3 alongside the extended V3 warm start. |

## Commands and scope

| Command from repository root | Result |
| --- | --- |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/qa_evidence.py --v3-partitions` | Passed historical byte and log checks, all three retrospective rows, V3 partition recomputation and all 24 Studio replay pairs. All 13 actor entries matched every diverse trial key. An initial direct call to the historical split reader failed because it expects two benchmark entries. The audit narrows that mapping in memory to the two entries named by the original receipt. |
| `.\.venv\Scripts\python.exe artifacts/diverse-plr-scale/independent-audit.py` | Passed Stage B overlap, sampler/rollout, episodes and five dev curve receipt checks. Reported legacy occupancy overlaps and the Stage A PPO exposures. |
| `.\.venv\Scripts\python.exe artifacts/diverse-voxel-10k/independent-audit.py` | Passed byte-level pool/archive, training exposure, checkpoints and best-dev checks, including 8,800 windows, 10,000 levels visited, 133,599 staged resets and 11,081,869 restoration ticks on the full run. |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/qa_assets.py --ffmpeg .local/report-pack-tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe` | Passed all 142 media exports and 291 local gallery targets after assembly. An intermediate run returned 1 before the gallery existed. An earlier run during concurrent figure rendering also encountered a transient PNG read. |
| `.\.venv\Scripts\ruff.exe check artifacts/report-pack/scripts/qa_evidence.py artifacts/report-pack/scripts/qa_assets.py` | Passed the initial static checks. |
| `.\scripts\setup-windows.ps1` | Passed the C probe, editable native Python build, and staged Horizon client build. The existing unmanaged Python launcher and an unused method produced non-blocking warnings. |
| `$env:PARKOUR_V2_BATCH='artifacts/diverse-generator/batch-v2-reviewed'; .\scripts\verify-windows.ps1` | Passed the final run, including the generated V2 batch replay and 69 staged Studio tests. Earlier concurrent runs reached the build and failed with Windows error 32 because a native Python process still held the editable extension. A PowerShell stream-redirection attempt exited early on unittest's stderr. Verification passed after the native worker released the file and the script ran directly. The normal filter selected one Rust Python-feature test and excluded 16 others. The Studio filter excluded four tests. The opt-in Rust throughput benchmark and general `-Graphics` run were outside this command. |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/matched_benchmark.py` and the same command with `--verify-only` | Ran the frozen Clearance, V2 Route, and V3 Runway actors on all 404 matched spawns. The second command passed each published episode-log and aggregate receipt. |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/native_trajectories.py` | Reproduced all 24 selected pairs with identical archived terminal status, tick counts, and ordered landings. Reapplied all 48 action sequences in fresh native slots and checked the full trajectory. |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/render_trajectories.py --ffmpeg .local/report-pack-tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe` | Produced the 24 trajectory plates and 24 video pairs used in the final independent review. |
| `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/check_studio_replays.py --work .local/report-pack-studio-void-a --receipt .local/report-pack-studio-void-a.json --only <eight pair IDs>` and equivalents for batches `b` and `c` | All three batches exited 0. Their exact pair IDs and the client and generator digests are in the [playback receipt](receipts/studio-playback.json). Earlier runs in the synthetic test terrain exited 1 when background block changes cleared some active replays. The verifier now creates fresh disposable saves from the archived Void Parkour World generator settings and tests the same course and trace bytes. |

The archived evidence audit used the receipts produced during their respective campaigns. The new matched evaluations and native replay generation used the existing frozen actors. Historical retraining was outside this review.
