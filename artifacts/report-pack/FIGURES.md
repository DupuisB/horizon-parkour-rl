# Static figure evidence

Regenerate from the repository root with `.\.venv\Scripts\python.exe artifacts/report-pack/scripts/figure_pack.py`.
The generator reads the existing local experiment archives and tracked receipts. PNG exports use 300 DPI and SVG exports embed glyph paths. The byte digests and full Git receipts are in [figure-receipts.json](figures/figure-receipts.json).

## From native ticks to the 10k-course campaign

A Git-backed map from the first headless physics receipt through staged landing PPO, V2–V4 observation designs, certified geometry, diverse replay and the two scaled experiments. Dates are commit author dates and release integration points where indicated.

[PNG](figures/milestone-timeline.png) · [SVG](figures/milestone-timeline.svg)

Receipt inputs

- `0090255db11d3506516336138a91ab634f6f8d9e` · 2026-11-06 · feat: exercise the pinned Horizon controlled tick headlessly
- `8262af58943a9dbee22d5131053648773cb69479` · 2026-11-28 · feat(rl): add staged landings and native-duration PPO
- `4fa90097c3f781dc6d367dc760c1641fdb4aef6d` · 2026-12-04 · feat(observation): add route clearance ablation
- `b2eed2ec1495b75f2d3212cde1fcaf7da0f0085b` · 2026-12-04 · feat(observations): expose runway lip and obstacle clearance
- `62c3809bf3955bfad9c7300b5bab69fe0a78c5e7` · 2026-12-05 · feat(observation): encode target-aligned voxel occupancy
- `51e22e4925337943b3c09c59f5493930ef3cd5e9` · 2026-12-08 · Merge pull request #17 from DupuisB/feat/diverse-parkour-generator
- `1c253c3347270238391cb724c60a652fecbc1555` · 2026-12-08 · Merge pull request #20 from DupuisB/feat/diverse-plr-ppo
- `2ac10c91855ce645da2c8985264107ed27f38910` · 2026-12-08 · Merge pull request #19 from DupuisB/feat/diverse-plr-scale
- `d40bd89148f4bf11906641f9b14f80304d928b15` · 2026-12-09 · Merge pull request #21 from DupuisB/feat/diverse-voxel-10k

## One physics tick serves training and replay

The Course v1 definition feeds the Rust batch and pinned Horizon simulation. Python sends actions and learns from native observations through PyO3. Parkour Studio authors courses, controls the detached worker and displays its immutable ghost replays.

[PNG](figures/system-architecture.png) · [SVG](figures/system-architecture.svg)

Receipt inputs

- [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) · SHA-256 `87dede9b8185c9661a304a1dfc45356f3ec0e3199704aeba0ce09e69c80d07ed`
- [`docs/DECISIONS.md`](../../docs/DECISIONS.md) · SHA-256 `8614875743aa7d8da6bdd37b5befdc6cc121ecb9d6981eec9d226375eb32c157`
- [`src/environment.rs`](../../src/environment.rs) · SHA-256 `c5fa056dd824ff4f2b814d00b96f6be85a8d07e48dbf353ecede2ec23e86b9f7`
- [`src/python.rs`](../../src/python.rs) · SHA-256 `39f1e2674552c3ab317202e244b9bed1aca2718d67bdc267d967a8442d9ffbdd`
- [`research/data/parkour_feasibility_v1.json`](../../research/data/parkour_feasibility_v1.json) · SHA-256 `2ba398ef413738b28537cfcd9836aab5a30a2927ab7672f4b26a9ff9ef790cd4`

## Action v7 sends six controls to each native tick

Action v7 exposes longitudinal and lateral choices, three held buttons and a seven-way relative yaw increment. The arrow fan is expanded for legibility and the values come directly from the Rust action decoder.

[PNG](figures/action-v7-packet.png) · [SVG](figures/action-v7-packet.svg)

Receipt inputs

- [`src/python.rs`](../../src/python.rs) · SHA-256 `39f1e2674552c3ab317202e244b9bed1aca2718d67bdc267d967a8442d9ffbdd`
- [`src/environment.rs`](../../src/environment.rs) · SHA-256 `c5fa056dd824ff4f2b814d00b96f6be85a8d07e48dbf353ecede2ec23e86b9f7`
- [`docs/DECISIONS.md`](../../docs/DECISIONS.md) · SHA-256 `8614875743aa7d8da6bdd37b5befdc6cc121ecb9d6981eec9d226375eb32c157`

## Clearance probes, runway probes and voxel occupancy

An engineering schematic of the 44/89/103-channel clearance family, the 197-channel runway extension and the 1,513-value voxel representation. Voxel occupancy uses 8 height slices, 17 depth positions and 11 lateral positions alongside 17 scalars. Illustrated samples show structure without depicting a course replay.

[PNG](figures/observations-clearance-runway-voxel.png) · [SVG](figures/observations-clearance-runway-voxel.svg)

Receipt inputs

- [`docs/RL_ENVIRONMENT.md`](../../docs/RL_ENVIRONMENT.md) · SHA-256 `817b698976d178118cb2ae24a64be512a904c11ee2a0755799f66d71f6681fc9`
- [`src/python/clearance.rs`](../../src/python/clearance.rs) · SHA-256 `92c887b363b428fa1270710d8eb71166838bcead6fd262971909525f2f206b75`
- [`src/python/voxel.rs`](../../src/python/voxel.rs) · SHA-256 `9ee589b6e7fc9f7cebfc29bb11900af58d0b75fd858cf21094798302a6dcc4b9`

## How scaled PLR trains a warm-started PPO actor

Prioritized level replay uses mean absolute GAE and a 30% staleness mixture to select certified levels. Staged starts restore a native witness prefix. The policy update combines on-policy PPO with behavior cloning and KL rehearsal on archived V3 train states. Both scaled configurations pass the same stage probability and auxiliary weights shown. Evaluation starts at the serialized spawn.

[PNG](figures/ppo-plr-bc-staged-kl.png) · [SVG](figures/ppo-plr-bc-staged-kl.svg)

Receipt inputs

- [`docs/DECISIONS.md`](../../docs/DECISIONS.md) · SHA-256 `8614875743aa7d8da6bdd37b5befdc6cc121ecb9d6981eec9d226375eb32c157`
- [`research/scripts/diverse_ppo.py`](../../research/scripts/diverse_ppo.py) · SHA-256 `8243d7481cb3b43e3af32f69b89eb6524935bf556b221438cba36f5977cc009d`
- [`artifacts/diverse-plr-scale/stage-b/config.json`](../../artifacts/diverse-plr-scale/stage-b/config.json) · SHA-256 `170b5096e5781ba5841fb1a4a840bec2b7a4fd2958a3f6f739508b23541d9568`
- [`artifacts/diverse-voxel-10k/overnight/config.json`](../../artifacts/diverse-voxel-10k/overnight/config.json) · SHA-256 `fc0f576ff519cda654fe6797943963be0af431a85f03239e283fc911075ce65a`

## Early staged training stalled before full-course completion

Raw fixed-course evaluation traces for four early staged experiments. Each checkpoint used 100 sampled from-spawn attempts. Practice depth could exceed observed from-spawn landings. Across these plotted checkpoints the best sampled attempt reached three ordered landings and none finished the course.

[PNG](figures/early-staged-progression.png) · [SVG](figures/early-staged-progression.svg)

Receipt inputs

- [`artifacts/staged-course/evaluations.jsonl`](../../artifacts/staged-course/evaluations.jsonl) · SHA-256 `5b49d50927046a9a2dd0927376341fe0743cb042def631b046d59b7f72a902cb`
- [`artifacts/staged-course/course.json`](../../artifacts/staged-course/course.json) · SHA-256 `75c0bd07309fed2f026ba3874f1b726571cbe2ca95f1e128e3daf8fce61e7197`
- [`artifacts/staged-course/config.json`](../../artifacts/staged-course/config.json) · SHA-256 `1236385e0830fda46cf30116a08f249fb4eb8bd9c62cfd9d19ccf048ab537ee2`
- [`artifacts/staged-course-forward-probe/evaluations.jsonl`](../../artifacts/staged-course-forward-probe/evaluations.jsonl) · SHA-256 `73f71d0b0b260bec93db8f6e1f82aa2a300360adad647e8414c0a8a4e5b5f9fe`
- [`artifacts/staged-course-forward-probe/course.json`](../../artifacts/staged-course-forward-probe/course.json) · SHA-256 `75c0bd07309fed2f026ba3874f1b726571cbe2ca95f1e128e3daf8fce61e7197`
- [`artifacts/staged-course-forward-probe/config.json`](../../artifacts/staged-course-forward-probe/config.json) · SHA-256 `0429462449fd19375d7de70f1133a0a8cc1c10821cbd71bb8ceafd35b36f7a1d`
- [`artifacts/staged-course-longer/evaluations.jsonl`](../../artifacts/staged-course-longer/evaluations.jsonl) · SHA-256 `b91055d70b11aeeab4c5c59378fc0f107de69b83bf3183a58bbeef291a88fddf`
- [`artifacts/staged-course-longer/course.json`](../../artifacts/staged-course-longer/course.json) · SHA-256 `75c0bd07309fed2f026ba3874f1b726571cbe2ca95f1e128e3daf8fce61e7197`
- [`artifacts/staged-course-longer/config.json`](../../artifacts/staged-course-longer/config.json) · SHA-256 `10cbcf65aebe4ce3c9eff30751a4bcf17607b554fcfaa7c56a2891736b9acc0e`
- [`artifacts/staged-live-1/evaluations.jsonl`](../../artifacts/staged-live-1/evaluations.jsonl) · SHA-256 `0e29105ae56ba37817b0630aabe3f05905ecd39c471335437906039d047d8760`
- [`artifacts/staged-live-1/course.json`](../../artifacts/staged-live-1/course.json) · SHA-256 `75c0bd07309fed2f026ba3874f1b726571cbe2ca95f1e128e3daf8fce61e7197`
- [`artifacts/staged-live-1/config.json`](../../artifacts/staged-live-1/config.json) · SHA-256 `ebbcddbccc127bda8d69e09bfd26abed2b510b782a40512452860ea0eb2505ac`

## V2–V4 policy training on development courses

Selected recorded V2 route, V3 runway and V4 voxel training experiments. Each curve uses original-spawn sampled finishes divided by the replay budget at each checkpoint. The script checks course digests and attempts within each panel. The V4 follow-up continues training with a new local tick counter. These development runs use different courses or recipes across campaigns.

[PNG](figures/v2-v3-v4-development-progression.png) · [SVG](figures/v2-v3-v4-development-progression.svg)

Receipt inputs

- [`artifacts/v2-campaign/main-v3-clone-clearance/evaluations.jsonl`](../../artifacts/v2-campaign/main-v3-clone-clearance/evaluations.jsonl) · SHA-256 `e46069b111c5c2871e16d03415b37457cdf20a61050c7884520456312d65d196`
- [`artifacts/v2-campaign/main-v3-clone-clearance_3d_route/evaluations.jsonl`](../../artifacts/v2-campaign/main-v3-clone-clearance_3d_route/evaluations.jsonl) · SHA-256 `6b28e448c9f1aafdeaa08ff1c75bbe7e55c7300ce44694e6f7ea26b7a1729046`
- [`artifacts/v2-campaign/main-v3-ppo-clearance/evaluations.jsonl`](../../artifacts/v2-campaign/main-v3-ppo-clearance/evaluations.jsonl) · SHA-256 `91438e9d4cecd309c3dfab45a885f7f2ef9bcf5419f922463c973c5e2be1f5ff`
- [`artifacts/v2-campaign/main-v3-ppo-clearance_3d_route/evaluations.jsonl`](../../artifacts/v2-campaign/main-v3-ppo-clearance_3d_route/evaluations.jsonl) · SHA-256 `67402f55e33f7e857252c282591264f4d75cf3f32ddfcb89ab50a5c3a20ad508`
- [`artifacts/v3-campaign/full-01-clone-clearance/evaluations.jsonl`](../../artifacts/v3-campaign/full-01-clone-clearance/evaluations.jsonl) · SHA-256 `a2a1fd2f64482dcbd5586d4969502a98dd2227eae552c4ca78eb9e045651e8e9`
- [`artifacts/v3-campaign/full-01-clone-runway/evaluations.jsonl`](../../artifacts/v3-campaign/full-01-clone-runway/evaluations.jsonl) · SHA-256 `e936a6b1cbbcf11262db0ad042318b20004c7536fadd853c6691fbf6b2a49475`
- [`artifacts/v3-campaign/full-01-ppo-clearance/evaluations.jsonl`](../../artifacts/v3-campaign/full-01-ppo-clearance/evaluations.jsonl) · SHA-256 `cc4725de3d45f143d70ae535491fd800eb3473edd0263d2fd6e16f136b5b5cd4`
- [`artifacts/v3-campaign/full-01-ppo-runway/evaluations.jsonl`](../../artifacts/v3-campaign/full-01-ppo-runway/evaluations.jsonl) · SHA-256 `db1b7dd5c122c1685300cbddc6c1fb671195a6e879dcea48dc6bb287e00a5812`
- [`artifacts/v4-voxel/clone-compact/evaluations.jsonl`](../../artifacts/v4-voxel/clone-compact/evaluations.jsonl) · SHA-256 `705801fac13d9fa20a992ed6dfc2e7a20480ffac4f06bd37f320ef3a3f509d7a`
- [`artifacts/v4-voxel/clone-deep/evaluations.jsonl`](../../artifacts/v4-voxel/clone-deep/evaluations.jsonl) · SHA-256 `192ade8e1508a2c8f7f250b08c55ce79c4ce5af87512c4abdf26b922b6236b78`
- [`artifacts/v4-voxel/ppo/evaluations.jsonl`](../../artifacts/v4-voxel/ppo/evaluations.jsonl) · SHA-256 `ae52efd55b0a807f3c1cd615d90fe0a52a88baac4fb350cb955840956f132b33`
- [`artifacts/v4-voxel/follow-up/evaluations.jsonl`](../../artifacts/v4-voxel/follow-up/evaluations.jsonl) · SHA-256 `faa1fdb78afff1c9d815dece6de3f8b482dd57adc75bc6ce970d27f17bba017a`

## Development audits before checkpoint freeze

The first six recorded rows from each development ranking, or every row when fewer exist. Colors mark the leading recorded entry. The campaigns applied their own qualification or robustness rules before freeze, and the values do not constitute a common cross-model metric.

[PNG](figures/development-checkpoint-audits.png) · [SVG](figures/development-checkpoint-audits.svg)

Receipt inputs

- [`artifacts/v2-campaign/development-shortlist.json`](../../artifacts/v2-campaign/development-shortlist.json) · SHA-256 `873cab4e16210f4b126685aafd963219e9f91609a24d72993156041b2b33699e`
- [`artifacts/v3-campaign/final-development-ranking.json`](../../artifacts/v3-campaign/final-development-ranking.json) · SHA-256 `8be0f6e0efa4da9c70ad2e13f0a30e7e32f9fbecd75b4f0448c73802e99c56db`
- [`artifacts/v4-voxel/development-ranking.json`](../../artifacts/v4-voxel/development-ranking.json) · SHA-256 `b0827d250b2faf1e144ff542af6856dc093ae7321040d2170900688d101d3a9e`

## 5M Runway and 27M Voxel learning curves

Sampled solve and mean route progress from each run's four-sample development monitor. The first maximum marks the 27M best-dev checkpoint. The independently rerun 16-sample rates appear in the frozen-spawn benchmark.

[PNG](figures/diverse-learning-curves.png) · [SVG](figures/diverse-learning-curves.svg)

Receipt inputs

- [`artifacts/diverse-plr-scale/stage-b/learning-curve.jsonl`](../../artifacts/diverse-plr-scale/stage-b/learning-curve.jsonl) · SHA-256 `56360edf3d3772acef7f5d799a0ce891beeeca11ce3baeee47ec5efe9a0cb22a`
- [`artifacts/diverse-plr-scale/stage-b/summary.json`](../../artifacts/diverse-plr-scale/stage-b/summary.json) · SHA-256 `09f910d31c24bd31b904773c0c3f5abace314ea1ad49141fd3c19aaa94e0b525`
- [`artifacts/diverse-voxel-10k/overnight/learning-curve.jsonl`](../../artifacts/diverse-voxel-10k/overnight/learning-curve.jsonl) · SHA-256 `fecb8909b8564d9795bdf3c73e149f023cae8a4c6a4f346d8d4707a56716e06a`
- [`artifacts/diverse-voxel-10k/overnight/summary.json`](../../artifacts/diverse-voxel-10k/overnight/summary.json) · SHA-256 `dec6f101337cf670af625a331c6b299941d4a772271209f049e5ca71c6c50716`

## How PLR spent the training budget

Cumulative sampled policy-tick share by generator and mechanically tagged groups. Reports are aligned to each run's actual policy ticks with separate horizontal scales. Hard-gaps and V2 curves coincide for the 27M run by definition of its logged tags, and other mechanical labels can overlap.

[PNG](figures/plr-training-share.png) · [SVG](figures/plr-training-share.svg)

Receipt inputs

- [`artifacts/diverse-plr-scale/stage-b/learning-curve.jsonl`](../../artifacts/diverse-plr-scale/stage-b/learning-curve.jsonl) · SHA-256 `56360edf3d3772acef7f5d799a0ce891beeeca11ce3baeee47ec5efe9a0cb22a`
- [`artifacts/diverse-voxel-10k/overnight/learning-curve.jsonl`](../../artifacts/diverse-voxel-10k/overnight/learning-curve.jsonl) · SHA-256 `fecb8909b8564d9795bdf3c73e149f023cae8a4c6a4f346d8d4707a56716e06a`

## Clearance, Runway and voxel on archived final suites

Original-spawn solve rates for the archived V2 Final and Sealed V3 protocols. The original 44-channel clearance checkpoint, V2 matched 44-channel control, V2 route clearance, V3 runway clearance and V4 Old Voxel are shown where receipts exist. The V2 Route × Sealed V3 cell has no matching receipt. Compare within each course bank and account for the per-checkpoint temperatures.

[PNG](figures/benchmark-archived-suites.png) · [SVG](figures/benchmark-archived-suites.svg)

Receipt inputs

- [`artifacts/v2-campaign/sealed-eval/historical/config.json`](../../artifacts/v2-campaign/sealed-eval/historical/config.json) · SHA-256 `be139aaf8b6080ef11c6e1188cbf0b78455e57fce62af1b34c5d0264cd515050`
- [`artifacts/v2-campaign/sealed-eval/historical/summary.json`](../../artifacts/v2-campaign/sealed-eval/historical/summary.json) · SHA-256 `74c1149b9f2675d5f03601aee5434133b8f0cb2d0f1e5cb7462b8d4fc800e13e`
- [`artifacts/v2-campaign/sealed-eval/matched_baseline/config.json`](../../artifacts/v2-campaign/sealed-eval/matched_baseline/config.json) · SHA-256 `3fccaebf5cd0a7cc653a640ad9ae3d199c7653ee44a308d32fc7a5926b655ee1`
- [`artifacts/v2-campaign/sealed-eval/matched_baseline/summary.json`](../../artifacts/v2-campaign/sealed-eval/matched_baseline/summary.json) · SHA-256 `cb2d1df876a1cd2aff3e4e43f1a7ef3fcf8d984eff845d543fa2fbd72125b8a3`
- [`artifacts/v2-campaign/sealed-eval/candidate/config.json`](../../artifacts/v2-campaign/sealed-eval/candidate/config.json) · SHA-256 `3d8bc57a360b6da9f5bd335d0bb46e2fb82d35877e6646d3217951d3f51bc0a8`
- [`artifacts/v2-campaign/sealed-eval/candidate/summary.json`](../../artifacts/v2-campaign/sealed-eval/candidate/summary.json) · SHA-256 `c1246b9472c4c7a0001b415937bd584150f74fd6f20ef67cf25b1d1a0ca4b4f4`
- [`artifacts/v4-voxel/regressions/v2-final/historical/config.json`](../../artifacts/v4-voxel/regressions/v2-final/historical/config.json) · SHA-256 `c02c4068e32d62859771c39899b407dd6b8d3685d8da26cfac95e5ca69720344`
- [`artifacts/v4-voxel/regressions/v2-final/historical/summary.json`](../../artifacts/v4-voxel/regressions/v2-final/historical/summary.json) · SHA-256 `92c72204fc5db2d3c837985d6d69fc343bf04f6d8dbef1915b8178e18eb86e6d`
- [`artifacts/v4-voxel/regressions/v2-final/candidate/config.json`](../../artifacts/v4-voxel/regressions/v2-final/candidate/config.json) · SHA-256 `ba8d4934457fe158c2c508ca94b33fff0889c65d18815cb46797bdc1e691aefa`
- [`artifacts/v4-voxel/regressions/v2-final/candidate/summary.json`](../../artifacts/v4-voxel/regressions/v2-final/candidate/summary.json) · SHA-256 `8bf4fd59d6bd9cc75bc5f3f079d83483227fb6f5a0838969856eafe69ae8aeaf`
- [`artifacts/v3-campaign/sealed-eval/historical/config.json`](../../artifacts/v3-campaign/sealed-eval/historical/config.json) · SHA-256 `ae0638b310123dfbc373c248cdfa42cedb77c7586f3f4cd893670ecad4932890`
- [`artifacts/v3-campaign/sealed-eval/historical/summary.json`](../../artifacts/v3-campaign/sealed-eval/historical/summary.json) · SHA-256 `7d8087c4006682ab4cd3722319a99b5f1629ceefe2402c16abfcde8740bcc231`
- [`artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/config.json) · SHA-256 `e1261e6e8eccf94d079f82929269eeba7bd59a14c851547222485988a1819e20`
- [`artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json) · SHA-256 `e505eab700986824039e985a0e1562e198ca60f9774e29a25e7d6c5e3795b4bf`
- [`artifacts/v4-voxel/regressions/v3-sealed/historical/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/historical/config.json) · SHA-256 `c3282683637738eb4a4460346ff3c14893f3404ce4ef8f6391f4a271f8a192a7`
- [`artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json) · SHA-256 `75024483d1d85024d872daa987bc6c5e398aa895c1662f4510a8e254dbcbbdc7`
- [`artifacts/v4-voxel/regressions/v3-sealed/candidate/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/candidate/config.json) · SHA-256 `197a4bfe225a6ce5e82cb5b521a6bc3cc29c8de3325939f332b8b361b02fd7a4`
- [`artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json) · SHA-256 `872deba6267034e98660d3c48f255f3b6617f238995afcff676955b5a9c94330`

## Sealed V3 by course family

The original 100-sample-per-course Sealed V3 evaluation compares 44-channel historical and matched checkpoints, the 197-channel runway actor and the compact V4 voxel actor. V4 gained on beams and both Neo directions while losing finishes on wall wraps. The sampled and greedy rates are distinct measurements.

[PNG](figures/sealed-v3-seven-families.png) · [SVG](figures/sealed-v3-seven-families.svg)

Receipt inputs

- [`artifacts/v2-campaign/sealed-eval/historical/config.json`](../../artifacts/v2-campaign/sealed-eval/historical/config.json) · SHA-256 `be139aaf8b6080ef11c6e1188cbf0b78455e57fce62af1b34c5d0264cd515050`
- [`artifacts/v2-campaign/sealed-eval/historical/summary.json`](../../artifacts/v2-campaign/sealed-eval/historical/summary.json) · SHA-256 `74c1149b9f2675d5f03601aee5434133b8f0cb2d0f1e5cb7462b8d4fc800e13e`
- [`artifacts/v2-campaign/sealed-eval/matched_baseline/config.json`](../../artifacts/v2-campaign/sealed-eval/matched_baseline/config.json) · SHA-256 `3fccaebf5cd0a7cc653a640ad9ae3d199c7653ee44a308d32fc7a5926b655ee1`
- [`artifacts/v2-campaign/sealed-eval/matched_baseline/summary.json`](../../artifacts/v2-campaign/sealed-eval/matched_baseline/summary.json) · SHA-256 `cb2d1df876a1cd2aff3e4e43f1a7ef3fcf8d984eff845d543fa2fbd72125b8a3`
- [`artifacts/v2-campaign/sealed-eval/candidate/config.json`](../../artifacts/v2-campaign/sealed-eval/candidate/config.json) · SHA-256 `3d8bc57a360b6da9f5bd335d0bb46e2fb82d35877e6646d3217951d3f51bc0a8`
- [`artifacts/v2-campaign/sealed-eval/candidate/summary.json`](../../artifacts/v2-campaign/sealed-eval/candidate/summary.json) · SHA-256 `c1246b9472c4c7a0001b415937bd584150f74fd6f20ef67cf25b1d1a0ca4b4f4`
- [`artifacts/v4-voxel/regressions/v2-final/historical/config.json`](../../artifacts/v4-voxel/regressions/v2-final/historical/config.json) · SHA-256 `c02c4068e32d62859771c39899b407dd6b8d3685d8da26cfac95e5ca69720344`
- [`artifacts/v4-voxel/regressions/v2-final/historical/summary.json`](../../artifacts/v4-voxel/regressions/v2-final/historical/summary.json) · SHA-256 `92c72204fc5db2d3c837985d6d69fc343bf04f6d8dbef1915b8178e18eb86e6d`
- [`artifacts/v4-voxel/regressions/v2-final/candidate/config.json`](../../artifacts/v4-voxel/regressions/v2-final/candidate/config.json) · SHA-256 `ba8d4934457fe158c2c508ca94b33fff0889c65d18815cb46797bdc1e691aefa`
- [`artifacts/v4-voxel/regressions/v2-final/candidate/summary.json`](../../artifacts/v4-voxel/regressions/v2-final/candidate/summary.json) · SHA-256 `8bf4fd59d6bd9cc75bc5f3f079d83483227fb6f5a0838969856eafe69ae8aeaf`
- [`artifacts/v3-campaign/sealed-eval/historical/config.json`](../../artifacts/v3-campaign/sealed-eval/historical/config.json) · SHA-256 `ae0638b310123dfbc373c248cdfa42cedb77c7586f3f4cd893670ecad4932890`
- [`artifacts/v3-campaign/sealed-eval/historical/summary.json`](../../artifacts/v3-campaign/sealed-eval/historical/summary.json) · SHA-256 `7d8087c4006682ab4cd3722319a99b5f1629ceefe2402c16abfcde8740bcc231`
- [`artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/config.json) · SHA-256 `e1261e6e8eccf94d079f82929269eeba7bd59a14c851547222485988a1819e20`
- [`artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json) · SHA-256 `e505eab700986824039e985a0e1562e198ca60f9774e29a25e7d6c5e3795b4bf`
- [`artifacts/v4-voxel/regressions/v3-sealed/historical/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/historical/config.json) · SHA-256 `c3282683637738eb4a4460346ff3c14893f3404ce4ef8f6391f4a271f8a192a7`
- [`artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json) · SHA-256 `75024483d1d85024d872daa987bc6c5e398aa895c1662f4510a8e254dbcbbdc7`
- [`artifacts/v4-voxel/regressions/v3-sealed/candidate/config.json`](../../artifacts/v4-voxel/regressions/v3-sealed/candidate/config.json) · SHA-256 `197a4bfe225a6ce5e82cb5b521a6bc3cc29c8de3325939f332b8b361b02fd7a4`
- [`artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json) · SHA-256 `872deba6267034e98660d3c48f255f3b6617f238995afcff676955b5a9c94330`

## Cross-model benchmark on frozen spawns

The shared 404-spawn benchmark compares twelve checkpoints or arms, including retrospective Overnight clearance, V2 Route and V3 Runway. V3 vocab. extended is the distinct early PLR warm start. It includes dev, overall held-out, held-out unseen occupancy, and Sealed V3. The unseen subset uses the original diverse training manifest as its reference. The script verifies identical course fingerprints and attempt seeds across arms and checks raw solve counts against each summary.

[PNG](figures/benchmark-frozen-spawns.png) · [SVG](figures/benchmark-frozen-spawns.svg)

Receipt inputs

- [`artifacts/report-pack/receipts/matched/clearance/summary.json`](../../artifacts/report-pack/receipts/matched/clearance/summary.json) · SHA-256 `144f979cdc2c0ccf917a8bf5a6431cf250ba06e1a5c9713e029fbe5f7f6ed186`
- [`artifacts/report-pack/receipts/matched/clearance/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/clearance/episodes.jsonl) · SHA-256 `13fa02544e5c5ed93003f38d840fad29eb1c3616da36e502beec0e5f4f54e294`
- [`artifacts/report-pack/receipts/matched/v2/summary.json`](../../artifacts/report-pack/receipts/matched/v2/summary.json) · SHA-256 `1ca2a685f49020e534ff7f111bec8554eea277fb2ea2135bc47936bf78925123`
- [`artifacts/report-pack/receipts/matched/v2/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v2/episodes.jsonl) · SHA-256 `8ccc0d0ea5dff36f64409231acc6eb65fa999fded1a770e841d2c94c5bee3f99`
- [`artifacts/report-pack/receipts/matched/v3-runway/summary.json`](../../artifacts/report-pack/receipts/matched/v3-runway/summary.json) · SHA-256 `b044e223c593ebb6bf3c796863842db6defde026d7d9a9d0aa7dd929f4598744`
- [`artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl) · SHA-256 `a673323142ac3778e76b3335c1e082e6ff6f9e062e4cf985f212ea8dc1373363`
- [`artifacts/diverse-plr/evaluation/summary.json`](../../artifacts/diverse-plr/evaluation/summary.json) · SHA-256 `c24acb0f1168d9ad5f1fdbf7c9ec7dc5724d0eb44991fb778e92c70bdf8eaa42`
- [`artifacts/diverse-plr/evaluation/episodes.jsonl`](../../artifacts/diverse-plr/evaluation/episodes.jsonl) · SHA-256 `ffcdfac30ccbb696a6496413ffbdca52257b1b3c63debc313626bc8ab42086f6`
- [`artifacts/diverse-plr-v2/evaluation/summary.json`](../../artifacts/diverse-plr-v2/evaluation/summary.json) · SHA-256 `4250962109558450234def8eb57b61c75f1e35999100a50ccf0e4795e37e031e`
- [`artifacts/diverse-plr-v2/evaluation/episodes.jsonl`](../../artifacts/diverse-plr-v2/evaluation/episodes.jsonl) · SHA-256 `66e008b3998ea71a21b9f7725528177570eea1b93a480135a169057b6d17ab1c`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/summary.json`](../../artifacts/diverse-plr-scale/stage-b-evaluation/summary.json) · SHA-256 `b6a522ce1e4126ceb26c399cf748b500093828768ca94ab626239fa90a819be0`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl`](../../artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · SHA-256 `e85aef96882e0b97401e80a0d988363f0540feb5de09f9a483fbab3705e440c3`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json) · SHA-256 `b5a155b0a03760313dbf306b0bbb51e0602d7f4096b4ffc68b4b993b7b60c12e`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl) · SHA-256 `e2bf977fcd4d4e9bb1355b8113ee60fbcbd930518ec7f961f6b1f70bf996b12f`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json) · SHA-256 `1e0cae49eaa34618ce476ac34d6dbcac8b9f9fc54fcead2b39d2e094f6249478`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · SHA-256 `951c3fd27986b1d91b2b0b47984762b6ea69eb7ef14160c869d5dfe339525550`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-final-eval/summary.json) · SHA-256 `2191ef90c680859edf5a39bfb4578f6819ee6ff42ee0c0f8e5b1cf45d42041e7`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl) · SHA-256 `0f7bec5a5235ac9e12ce646dc66629714219c955c2f0272300d838fab33cbcd0`

## Held-out mechanics across checkpoints

Nine certified mechanic buckets for the matched 188-course held-out suite. Numbers at left are attempts per checkpoint. The higher 27M flat aligned Neo and dense-course rates coexist with zero sparse-route finishes for either voxel checkpoint.

[PNG](figures/held-out-mechanic-heatmaps.png) · [SVG](figures/held-out-mechanic-heatmaps.svg)

Receipt inputs

- [`artifacts/report-pack/receipts/matched/clearance/summary.json`](../../artifacts/report-pack/receipts/matched/clearance/summary.json) · SHA-256 `144f979cdc2c0ccf917a8bf5a6431cf250ba06e1a5c9713e029fbe5f7f6ed186`
- [`artifacts/report-pack/receipts/matched/clearance/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/clearance/episodes.jsonl) · SHA-256 `13fa02544e5c5ed93003f38d840fad29eb1c3616da36e502beec0e5f4f54e294`
- [`artifacts/report-pack/receipts/matched/v2/summary.json`](../../artifacts/report-pack/receipts/matched/v2/summary.json) · SHA-256 `1ca2a685f49020e534ff7f111bec8554eea277fb2ea2135bc47936bf78925123`
- [`artifacts/report-pack/receipts/matched/v2/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v2/episodes.jsonl) · SHA-256 `8ccc0d0ea5dff36f64409231acc6eb65fa999fded1a770e841d2c94c5bee3f99`
- [`artifacts/report-pack/receipts/matched/v3-runway/summary.json`](../../artifacts/report-pack/receipts/matched/v3-runway/summary.json) · SHA-256 `b044e223c593ebb6bf3c796863842db6defde026d7d9a9d0aa7dd929f4598744`
- [`artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl) · SHA-256 `a673323142ac3778e76b3335c1e082e6ff6f9e062e4cf985f212ea8dc1373363`
- [`artifacts/diverse-plr/evaluation/summary.json`](../../artifacts/diverse-plr/evaluation/summary.json) · SHA-256 `c24acb0f1168d9ad5f1fdbf7c9ec7dc5724d0eb44991fb778e92c70bdf8eaa42`
- [`artifacts/diverse-plr/evaluation/episodes.jsonl`](../../artifacts/diverse-plr/evaluation/episodes.jsonl) · SHA-256 `ffcdfac30ccbb696a6496413ffbdca52257b1b3c63debc313626bc8ab42086f6`
- [`artifacts/diverse-plr-v2/evaluation/summary.json`](../../artifacts/diverse-plr-v2/evaluation/summary.json) · SHA-256 `4250962109558450234def8eb57b61c75f1e35999100a50ccf0e4795e37e031e`
- [`artifacts/diverse-plr-v2/evaluation/episodes.jsonl`](../../artifacts/diverse-plr-v2/evaluation/episodes.jsonl) · SHA-256 `66e008b3998ea71a21b9f7725528177570eea1b93a480135a169057b6d17ab1c`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/summary.json`](../../artifacts/diverse-plr-scale/stage-b-evaluation/summary.json) · SHA-256 `b6a522ce1e4126ceb26c399cf748b500093828768ca94ab626239fa90a819be0`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl`](../../artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · SHA-256 `e85aef96882e0b97401e80a0d988363f0540feb5de09f9a483fbab3705e440c3`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json) · SHA-256 `b5a155b0a03760313dbf306b0bbb51e0602d7f4096b4ffc68b4b993b7b60c12e`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl) · SHA-256 `e2bf977fcd4d4e9bb1355b8113ee60fbcbd930518ec7f961f6b1f70bf996b12f`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json) · SHA-256 `1e0cae49eaa34618ce476ac34d6dbcac8b9f9fc54fcead2b39d2e094f6249478`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · SHA-256 `951c3fd27986b1d91b2b0b47984762b6ea69eb7ef14160c869d5dfe339525550`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-final-eval/summary.json) · SHA-256 `2191ef90c680859edf5a39bfb4578f6819ee6ff42ee0c0f8e5b1cf45d42041e7`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl) · SHA-256 `0f7bec5a5235ac9e12ce646dc66629714219c955c2f0272300d838fab33cbcd0`

## Sealed V3 retention in the diverse benchmark

Sealed V3 family solve rates computed directly from serialized-spawn episode rows and frozen family membership. The 16-sample results describe the common diverse-protocol rerun and use a distinct sampling assignment from the archived 100-sample rates.

[PNG](figures/sealed-v3-diverse-retention.png) · [SVG](figures/sealed-v3-diverse-retention.svg)

Receipt inputs

- [`artifacts/report-pack/receipts/matched/clearance/summary.json`](../../artifacts/report-pack/receipts/matched/clearance/summary.json) · SHA-256 `144f979cdc2c0ccf917a8bf5a6431cf250ba06e1a5c9713e029fbe5f7f6ed186`
- [`artifacts/report-pack/receipts/matched/clearance/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/clearance/episodes.jsonl) · SHA-256 `13fa02544e5c5ed93003f38d840fad29eb1c3616da36e502beec0e5f4f54e294`
- [`artifacts/report-pack/receipts/matched/v2/summary.json`](../../artifacts/report-pack/receipts/matched/v2/summary.json) · SHA-256 `1ca2a685f49020e534ff7f111bec8554eea277fb2ea2135bc47936bf78925123`
- [`artifacts/report-pack/receipts/matched/v2/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v2/episodes.jsonl) · SHA-256 `8ccc0d0ea5dff36f64409231acc6eb65fa999fded1a770e841d2c94c5bee3f99`
- [`artifacts/report-pack/receipts/matched/v3-runway/summary.json`](../../artifacts/report-pack/receipts/matched/v3-runway/summary.json) · SHA-256 `b044e223c593ebb6bf3c796863842db6defde026d7d9a9d0aa7dd929f4598744`
- [`artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl) · SHA-256 `a673323142ac3778e76b3335c1e082e6ff6f9e062e4cf985f212ea8dc1373363`
- [`artifacts/diverse-plr/evaluation/summary.json`](../../artifacts/diverse-plr/evaluation/summary.json) · SHA-256 `c24acb0f1168d9ad5f1fdbf7c9ec7dc5724d0eb44991fb778e92c70bdf8eaa42`
- [`artifacts/diverse-plr/evaluation/episodes.jsonl`](../../artifacts/diverse-plr/evaluation/episodes.jsonl) · SHA-256 `ffcdfac30ccbb696a6496413ffbdca52257b1b3c63debc313626bc8ab42086f6`
- [`artifacts/diverse-plr-v2/evaluation/summary.json`](../../artifacts/diverse-plr-v2/evaluation/summary.json) · SHA-256 `4250962109558450234def8eb57b61c75f1e35999100a50ccf0e4795e37e031e`
- [`artifacts/diverse-plr-v2/evaluation/episodes.jsonl`](../../artifacts/diverse-plr-v2/evaluation/episodes.jsonl) · SHA-256 `66e008b3998ea71a21b9f7725528177570eea1b93a480135a169057b6d17ab1c`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/summary.json`](../../artifacts/diverse-plr-scale/stage-b-evaluation/summary.json) · SHA-256 `b6a522ce1e4126ceb26c399cf748b500093828768ca94ab626239fa90a819be0`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl`](../../artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · SHA-256 `e85aef96882e0b97401e80a0d988363f0540feb5de09f9a483fbab3705e440c3`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json) · SHA-256 `b5a155b0a03760313dbf306b0bbb51e0602d7f4096b4ffc68b4b993b7b60c12e`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl) · SHA-256 `e2bf977fcd4d4e9bb1355b8113ee60fbcbd930518ec7f961f6b1f70bf996b12f`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json) · SHA-256 `1e0cae49eaa34618ce476ac34d6dbcac8b9f9fc54fcead2b39d2e094f6249478`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · SHA-256 `951c3fd27986b1d91b2b0b47984762b6ea69eb7ef14160c869d5dfe339525550`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-final-eval/summary.json) · SHA-256 `2191ef90c680859edf5a39bfb4578f6819ee6ff42ee0c0f8e5b1cf45d42041e7`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl) · SHA-256 `0f7bec5a5235ac9e12ce646dc66629714219c955c2f0272300d838fab33cbcd0`
- [`artifacts/v3-campaign/sealed/suite.json`](../../artifacts/v3-campaign/sealed/suite.json) · SHA-256 `8ab2ec578bac7ce6b8c1b41fd433047cb1babf17f62baa4d5eda73b73ffa0797`

## Early PLR changed where the training budget went

Within each fixed-budget early experiment, both arms started from the same V3 actor and share the 16-sample evaluation protocol. V1 PLR raised frontier share more than V2 PLR did. The final grouped bars describe training allocation, while the preceding groups describe sampled evaluation finishes.

[PNG](figures/early-plr-uniform-comparisons.png) · [SVG](figures/early-plr-uniform-comparisons.svg)

Receipt inputs

- [`artifacts/diverse-plr/evaluation/summary.json`](../../artifacts/diverse-plr/evaluation/summary.json) · SHA-256 `c24acb0f1168d9ad5f1fdbf7c9ec7dc5724d0eb44991fb778e92c70bdf8eaa42`
- [`artifacts/diverse-plr/uniform/summary.json`](../../artifacts/diverse-plr/uniform/summary.json) · SHA-256 `a78d63e5ac25f450c01a7f5db2780003f89f1685c7ba20793f19c922ee543968`
- [`artifacts/diverse-plr/plr/summary.json`](../../artifacts/diverse-plr/plr/summary.json) · SHA-256 `206e780112eb4d3d45d55dc83a767f354b6627b123b319e4e964f59ae0822dee`
- [`artifacts/diverse-plr-v2/evaluation/summary.json`](../../artifacts/diverse-plr-v2/evaluation/summary.json) · SHA-256 `4250962109558450234def8eb57b61c75f1e35999100a50ccf0e4795e37e031e`
- [`artifacts/diverse-plr-v2/uniform/summary.json`](../../artifacts/diverse-plr-v2/uniform/summary.json) · SHA-256 `f72fcb07b8ed5328193ca4e9b79cb075bd58367ef780db9bcb676d2a2d660b4b`
- [`artifacts/diverse-plr-v2/plr/summary.json`](../../artifacts/diverse-plr-v2/plr/summary.json) · SHA-256 `c066f0a6c1983ab242288546c4e6986a3d51164a719921194ef4222789770c24`

## Why episodes ended before the finish

Original-spawn Sealed V3 failure reasons and diverse held-out terminal statuses, each divided by all sampled attempts within its own evaluation. The archived panel groups infrequent reasons as Other. The diverse panel uses the recorded fell and truncated statuses.

[PNG](figures/failure-outcomes.png) · [SVG](figures/failure-outcomes.svg)

Receipt inputs

- [`artifacts/v3-campaign/sealed-eval/historical/summary.json`](../../artifacts/v3-campaign/sealed-eval/historical/summary.json) · SHA-256 `7d8087c4006682ab4cd3722319a99b5f1629ceefe2402c16abfcde8740bcc231`
- [`artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/matched_baseline/summary.json) · SHA-256 `e505eab700986824039e985a0e1562e198ca60f9774e29a25e7d6c5e3795b4bf`
- [`artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/historical/summary.json) · SHA-256 `75024483d1d85024d872daa987bc6c5e398aa895c1662f4510a8e254dbcbbdc7`
- [`artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json`](../../artifacts/v4-voxel/regressions/v3-sealed/candidate/summary.json) · SHA-256 `872deba6267034e98660d3c48f255f3b6617f238995afcff676955b5a9c94330`
- [`artifacts/report-pack/receipts/matched/clearance/summary.json`](../../artifacts/report-pack/receipts/matched/clearance/summary.json) · SHA-256 `144f979cdc2c0ccf917a8bf5a6431cf250ba06e1a5c9713e029fbe5f7f6ed186`
- [`artifacts/report-pack/receipts/matched/clearance/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/clearance/episodes.jsonl) · SHA-256 `13fa02544e5c5ed93003f38d840fad29eb1c3616da36e502beec0e5f4f54e294`
- [`artifacts/report-pack/receipts/matched/v2/summary.json`](../../artifacts/report-pack/receipts/matched/v2/summary.json) · SHA-256 `1ca2a685f49020e534ff7f111bec8554eea277fb2ea2135bc47936bf78925123`
- [`artifacts/report-pack/receipts/matched/v2/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v2/episodes.jsonl) · SHA-256 `8ccc0d0ea5dff36f64409231acc6eb65fa999fded1a770e841d2c94c5bee3f99`
- [`artifacts/report-pack/receipts/matched/v3-runway/summary.json`](../../artifacts/report-pack/receipts/matched/v3-runway/summary.json) · SHA-256 `b044e223c593ebb6bf3c796863842db6defde026d7d9a9d0aa7dd929f4598744`
- [`artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl`](../../artifacts/report-pack/receipts/matched/v3-runway/episodes.jsonl) · SHA-256 `a673323142ac3778e76b3335c1e082e6ff6f9e062e4cf985f212ea8dc1373363`
- [`artifacts/diverse-plr/evaluation/summary.json`](../../artifacts/diverse-plr/evaluation/summary.json) · SHA-256 `c24acb0f1168d9ad5f1fdbf7c9ec7dc5724d0eb44991fb778e92c70bdf8eaa42`
- [`artifacts/diverse-plr/evaluation/episodes.jsonl`](../../artifacts/diverse-plr/evaluation/episodes.jsonl) · SHA-256 `ffcdfac30ccbb696a6496413ffbdca52257b1b3c63debc313626bc8ab42086f6`
- [`artifacts/diverse-plr-v2/evaluation/summary.json`](../../artifacts/diverse-plr-v2/evaluation/summary.json) · SHA-256 `4250962109558450234def8eb57b61c75f1e35999100a50ccf0e4795e37e031e`
- [`artifacts/diverse-plr-v2/evaluation/episodes.jsonl`](../../artifacts/diverse-plr-v2/evaluation/episodes.jsonl) · SHA-256 `66e008b3998ea71a21b9f7725528177570eea1b93a480135a169057b6d17ab1c`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/summary.json`](../../artifacts/diverse-plr-scale/stage-b-evaluation/summary.json) · SHA-256 `b6a522ce1e4126ceb26c399cf748b500093828768ca94ab626239fa90a819be0`
- [`artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl`](../../artifacts/diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · SHA-256 `e85aef96882e0b97401e80a0d988363f0540feb5de09f9a483fbab3705e440c3`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/summary.json) · SHA-256 `b5a155b0a03760313dbf306b0bbb51e0602d7f4096b4ffc68b4b993b7b60c12e`
- [`artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/baseline-voxel-eval/episodes.jsonl) · SHA-256 `e2bf977fcd4d4e9bb1355b8113ee60fbcbd930518ec7f961f6b1f70bf996b12f`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/summary.json) · SHA-256 `1e0cae49eaa34618ce476ac34d6dbcac8b9f9fc54fcead2b39d2e094f6249478`
- [`artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · SHA-256 `951c3fd27986b1d91b2b0b47984762b6ea69eb7ef14160c869d5dfe339525550`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/summary.json`](../../artifacts/diverse-voxel-10k/overnight-final-eval/summary.json) · SHA-256 `2191ef90c680859edf5a39bfb4578f6819ee6ff42ee0c0f8e5b1cf45d42041e7`
- [`artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl`](../../artifacts/diverse-voxel-10k/overnight-final-eval/episodes.jsonl) · SHA-256 `0f7bec5a5235ac9e12ce646dc66629714219c955c2f0272300d838fab33cbcd0`

## Seven axes of native feasibility and publication

The original Phase 0 and two follow-up feasibility receipts classify concrete specimens under pinned Horizon physics. The certified V1 manifest counts a course once per represented axis. This compares the scope of the feasibility tests with the breadth of the published batch.

[PNG](figures/seven-axis-feasibility.png) · [SVG](figures/seven-axis-feasibility.svg)

Receipt inputs

- [`research/data/parkour_feasibility_v1.json`](../../research/data/parkour_feasibility_v1.json) · SHA-256 `2ba398ef413738b28537cfcd9836aab5a30a2927ab7672f4b26a9ff9ef790cd4`
- [`research/data/parkour_feasibility_rhythm_v1.json`](../../research/data/parkour_feasibility_rhythm_v1.json) · SHA-256 `b5460bee59a3ce305ef5ae4b32bbd084a1f2de8a1ed9a423f56118f828df7a4e`
- [`research/data/parkour_feasibility_publication_v1.json`](../../research/data/parkour_feasibility_publication_v1.json) · SHA-256 `91ce91c654b8589c091c62b694fa8769b2b026758a01d0b67218b3168de71956`
- [`artifacts/diverse-generator/batch-v1-certified/summary.json`](../../artifacts/diverse-generator/batch-v1-certified/summary.json) · SHA-256 `fe227a3d78a38b99a7a38399e57753e97ceeb91335a1193c8023cb69e7aa8f12`
- [`artifacts/diverse-generator/batch-v1-certified/manifest.jsonl`](../../artifacts/diverse-generator/batch-v1-certified/manifest.jsonl) · SHA-256 `b2bb2f6fd9a1e79ccb16e6132717a034224b1ca3aff5e482dab84da1810e1a05`

## All 44 measured gap and elevation cells were published

Phase 0 gap/elevation cells colored by the strongest classification recorded for a concrete specimen. A dot marks each of the 44 verified gap cells populated by the certified V1 batch. Blank-color cells had no Phase 0 specimen for that horizontal gap and elevation pair.

[PNG](figures/gap-elevation-44-cells.png) · [SVG](figures/gap-elevation-44-cells.svg)

Receipt inputs

- [`research/data/parkour_feasibility_v1.json`](../../research/data/parkour_feasibility_v1.json) · SHA-256 `2ba398ef413738b28537cfcd9836aab5a30a2927ab7672f4b26a9ff9ef790cd4`
- [`artifacts/diverse-generator/batch-v1-certified/summary.json`](../../artifacts/diverse-generator/batch-v1-certified/summary.json) · SHA-256 `fe227a3d78a38b99a7a38399e57753e97ceeb91335a1193c8023cb69e7aa8f12`

## Certified training pool balance

Training course counts and shares from the committed 1,090-course and 10,000-course pool freezes. V1 and V2 partition both pools. Mechanic bars are observed label counts, which can exceed the dedicated quota because a course can satisfy several mechanic tags.

[PNG](figures/certified-pool-balance.png) · [SVG](figures/certified-pool-balance.svg)

Receipt inputs

- [`research/data/diverse_plr_scale_train_v1.json`](../../research/data/diverse_plr_scale_train_v1.json) · SHA-256 `73679cd19dafd4d05a115cba1057e1c74d6f26684b2fcadfce06cf39cb18ec85`
- [`research/data/diverse_voxel_train_10k_v1.json`](../../research/data/diverse_voxel_train_10k_v1.json) · SHA-256 `aade57aa87a761191cd1f06ff51e2a6a81bcba6308505ace765bc2508df490c9`

## Dedicated quotas and observed mechanic counts

The 10k freeze separates dedicated quota slots from every observed occurrence of the same mechanics. Narrow counts such as sparse routes match their quotas, while common tags such as 3+1 can occur across many quota groups.

[PNG](figures/voxel-pool-quotas.png) · [SVG](figures/voxel-pool-quotas.svg)

Receipt inputs

- [`research/data/diverse_voxel_train_10k_v1.json`](../../research/data/diverse_voxel_train_10k_v1.json) · SHA-256 `aade57aa87a761191cd1f06ff51e2a6a81bcba6308505ace765bc2508df490c9`

## Generator iteration and rejected candidates

Fixed-seed V1 revisions show how the rejection diagnoses changed as the generator and oracle were refined. The final V1 batch fills all 140 requested slots. The reviewed V2 batch filled all 48 slots and recorded seven candidate failures across bounded search and aligned-Neo certification.

[PNG](figures/generator-rejections.png) · [SVG](figures/generator-rejections.svg)

Receipt inputs

- [`artifacts/diverse-generator/batch-v1/summary.json`](../../artifacts/diverse-generator/batch-v1/summary.json) · SHA-256 `d3b39c1b9b926731467cbfc947cdf3095caea7957b21e5799201cece06430f65`
- [`artifacts/diverse-generator/batch-tiered/summary.json`](../../artifacts/diverse-generator/batch-tiered/summary.json) · SHA-256 `618bb8d4786d038187aa8568dec7ba29a5e810e9afdf8092a04a95597fac9116`
- [`artifacts/diverse-generator/batch-reviewed/summary.json`](../../artifacts/diverse-generator/batch-reviewed/summary.json) · SHA-256 `16f7b28af397b7eb0687383f1d58228aebb17a9e97b89eca275ccce34094893f`
- [`artifacts/diverse-generator/batch-final/summary.json`](../../artifacts/diverse-generator/batch-final/summary.json) · SHA-256 `210a5e33867e979c4086513d56040a8d596815353661c52d7f27a459d80b7a7e`
- [`artifacts/diverse-generator/batch-v1-certified/summary.json`](../../artifacts/diverse-generator/batch-v1-certified/summary.json) · SHA-256 `fe227a3d78a38b99a7a38399e57753e97ceeb91335a1193c8023cb69e7aa8f12`
- [`artifacts/diverse-generator/batch-v2-reviewed/summary.json`](../../artifacts/diverse-generator/batch-v2-reviewed/summary.json) · SHA-256 `593241145930d00ed8f6632f619cfe216cdc48183f974079c9272fcf57588209`
