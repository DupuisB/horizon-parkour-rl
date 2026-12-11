# INF8250AE fixed-course benchmark receipt

Audited 180 runs and 53,460 evaluation episodes. Each learned policy received 491,520 native training ticks per course and seed. Shaped PPO is shared across the two experiments.

Benchmark checkout base `f4fe6793f05a33591798daed0a445d06ad914653`. The manifest records the SHA-256 of each training script used for the run. Horizon pin `41f822b659789780f58d32c63ddfb6887ea1b8bf`.

## Reproduce on Windows

```powershell
.\scripts\setup-windows.ps1
uv pip install --python .\.venv\Scripts\python.exe matplotlib==3.11.2
.\.venv\Scripts\python.exe research/run.py paper_multiseed pilot --ticks 491520 --eval-every 61440 --workers 12
.\.venv\Scripts\python.exe research/run.py paper_multiseed sweep --ticks 491520 --eval-every 61440 --a2c-recipe adam --workers 12
.\.venv\Scripts\python.exe research/run.py paper_multiseed_report --pilot-root artifacts/paper-multiseed-v2/pilot --archived-a2c-root artifacts/paper-multiseed/sweep --pilot-workers 12 --workers 12 --receipts research/paper-multiseed
.\.venv\Scripts\python.exe research/run.py plot_paper_multiseed --receipts research/paper-multiseed --out artifacts/paper-multiseed-v2/figures
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p 'test_paper_multiseed*.py' -v
.\.venv\Scripts\python.exe -m ruff check python/horizon_parkour research/scripts/paper_multiseed*.py research/scripts/plot_paper_multiseed.py tests/ppo/test_paper_multiseed*.py
.\.venv\Scripts\python.exe -m ty check
.\scripts\verify-windows.ps1
```

Completed seed directories are published atomically and skipped on rerun with identical inputs. Interrupted seeds restart from tick zero and leave their partial logs in hidden attempt directories. The receipts audit the complete run matrix, checkpoint and log hashes, A2C optimizer update counts, episode counts and RNG schedule.

## Pilot

Seed 100 screened the same A2C settings on both courses and was excluded from sweep estimates. All A2C candidates used five steps per slot. RMSprop uses the SB3 defaults for advantage normalization and GAE, with the same gamma as the other arms. Adam used normalized advantages and GAE 0.95 in both candidates.

Pilot checkpoint ticks were 0, 61,440, 122,880, 184,320, 245,760, 307,200, 368,640, 430,080, 491,520. Elapsed run seconds include evaluation and checkpoint writing. Throughput uses training seconds only.

| Course | Method | Sampled finishes / 32 in checkpoint order | Elapsed seconds | Training ticks/s |
| --- | --- | --- | ---: | ---: |
| two-platform-gap | A2C Adam (entropy 0.015) | 8, 2, 9, 26, 28, 3, 28, 18, 32 | 2730.5 | 183.1 |
| two-platform-gap | A2C Adam (entropy 0) | 8, 13, 18, 32, 32, 32, 32, 32, 32 | 2744.2 | 182.3 |
| two-platform-gap | A2C RMSprop (entropy 0) | 8, 9, 31, 0, 0, 0, 0, 0, 0 | 2748.3 | 189.2 |
| two-platform-gap | REINFORCE | 8, 4, 11, 27, 31, 31, 31, 31, 32 | 2580.5 | 195.1 |
| two-platform-gap | PPO | 8, 2, 31, 32, 32, 32, 32, 32, 32 | 2832.2 | 176.3 |
| two-platform-gap | PPO sparse | 8, 4, 7, 26, 30, 31, 32, 32, 32 | 2825.8 | 177.3 |
| diagonal-jump | A2C Adam (entropy 0.015) | 0, 0, 0, 0, 20, 16, 31, 0, 31 | 2723.8 | 183.6 |
| diagonal-jump | A2C Adam (entropy 0) | 0, 0, 2, 9, 32, 32, 32, 32, 32 | 2737.1 | 182.4 |
| diagonal-jump | A2C RMSprop (entropy 0) | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 2706.1 | 184.6 |
| diagonal-jump | REINFORCE | 0, 1, 2, 0, 0, 1, 1, 2, 0 | 2588.2 | 193.9 |
| diagonal-jump | PPO | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 2839.3 | 181.9 |
| diagonal-jump | PPO sparse | 0, 0, 0, 0, 0, 0, 0, 0, 0 | 2846.8 | 187.9 |

The sweep used A2C Adam (entropy 0) across all three courses and 491,520 ticks per learner and seed.

The final design initializes all learned actors with a shared, course-independent keyboard prior. The original benchmark selected that prior using PPO on seed 100.

## Hyperparameters

| Setting | Value |
| --- | --- |
| Environment | Action v7 (3, 3, 2, 2, 2, 7), Observation v6, scored_deadline_v1 (600 ticks) |
| Actor | FullMapExtractorV2, shared features, 128 × 128 actor MLP, six categorical heads |
| Actor-critic | Same shared extractor, separate 128 × 128 value MLP for PPO/A2C |
| Profiles | Easy/medium A0 vs A1, hard G0 vs G2 |
| Training | CPU, single-thread deterministic PyTorch per worker, 8 Horizon slots |
| Common | Gamma 0.995, grad norm 0.5 |
| Actor initialization | Log prior biases for 60% forward, 70% zero strafe, 45% jump, 75% sprint, 8% crouch and 40% zero yaw. Full six-head probability vectors are in `summary.json`. |
| PPO | 128 steps × 8 slots, batch 256, 4 epochs, Adam (3e-4, epsilon 1e-5), entropy 0.015, GAE 0.95, clip 0.2, value coefficient 0.5 |
| A2C | 5 steps × 8 slots, Adam (0.0003, epsilon 1e-5), entropy 0, GAE 0.95, normalized advantages, value coefficient 0.5, 12,288 full-batch updates per seed |
| REINFORCE | At least 1,024 ticks per update when possible, then finish in-flight episodes. One Adam step (3e-4, epsilon 1e-5) over complete trajectories, entropy 0.015. Discounted reward-to-go, prior-update EMA moments (decay 0.9, scale floor 0.1), no learned critic. Incomplete checkpoint tails count against budget. |
| Checkpoints | 0, 61,440, 122,880, 184,320, 245,760, 307,200, 368,640, 430,080, 491,520 |
| Training seeds | 101–110 |
| Evaluation | 1 greedy + 32 sampled episodes per checkpoint, from original spawn |
| Evaluation RNG | World seeds 92611–92643, policy seed 61337 + replicate seed, same at each checkpoint |
| Random | Independently uniform Action v7 heads. Greedy ties select the first index. |
| Scripted | Aim with quantized yaw at the public finish or active route hint. Sprint when aligned, jump as short velocity-based lookahead loses local support, release forward near predicted landing. |

## Experiment 1 — final sampled results

Completion is native finishes per attempt. Each table cell shows the mean ± SE across seed means. Finish ticks condition on success and include only seeds with at least one finish. `summary.json` gives both 95% intervals, available seed counts, and greedy results.

| Course | Method | Completion (%) | 95% bootstrap CI (%) | Greedy finishes / 10 | Finish ticks | Finish-tick 95% CI | Route progress (%) | Shaped return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| two-platform-gap | Random | 0.94 ± 0.48 | [0.00, 1.88] | 0 | 105.67 ± 57.74 | [43.00, 221.00] | 0.94 ± 0.48 | -0.13 ± 0.05 |
| two-platform-gap | Scripted | 100.00 ± 0.00 | [100.00, 100.00] | 10 | 20.00 ± 0.00 | [20.00, 20.00] | 100.00 ± 0.00 | 9.98 ± 0.00 |
| two-platform-gap | REINFORCE | 87.19 ± 5.34 | [76.88, 96.25] | 6 | 20.76 ± 1.43 | [18.12, 23.43] | 87.19 ± 5.34 | 8.67 ± 0.54 |
| two-platform-gap | A2C | 69.38 ± 15.15 | [39.38, 98.12] | 7 | 18.14 ± 0.55 | [17.29, 19.14] | 69.38 ± 15.15 | 6.79 ± 1.58 |
| two-platform-gap | PPO | 100.00 ± 0.00 | [100.00, 100.00] | 10 | 21.84 ± 1.44 | [19.10, 24.50] | 100.00 ± 0.00 | 9.98 ± 0.00 |
| diagonal-jump | Random | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 0.00 ± 0.00 | -0.21 ± 0.00 |
| diagonal-jump | Scripted | 100.00 ± 0.00 | [100.00, 100.00] | 10 | 17.00 ± 0.00 | [17.00, 17.00] | 100.00 ± 0.00 | 9.98 ± 0.00 |
| diagonal-jump | REINFORCE | 33.12 ± 7.91 | [19.06, 48.12] | 0 | 20.20 ± 1.53 | [17.72, 23.19] | 33.12 ± 7.91 | 3.16 ± 0.81 |
| diagonal-jump | A2C | 17.50 ± 11.60 | [0.00, 41.56] | 2 | 32.09 ± 14.96 | [17.09, 62.00] | 17.50 ± 11.60 | 1.52 ± 1.19 |
| diagonal-jump | PPO | 39.69 ± 16.20 | [10.00, 69.69] | 4 | 24.63 ± 1.94 | [20.70, 27.12] | 39.69 ± 16.20 | 3.73 ± 1.68 |
| six-jump-guided | Random | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 0.10 ± 0.07 | -0.55 ± 0.02 |
| six-jump-guided | Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 83.33 ± 0.00 | 8.07 ± 0.00 |
| six-jump-guided | REINFORCE | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 19.01 ± 1.09 | 2.01 ± 0.09 |
| six-jump-guided | A2C | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 20.42 ± 7.03 | 2.12 ± 0.57 |
| six-jump-guided | PPO | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | — | 81.04 ± 0.70 | 7.72 ± 0.08 |

## Experiment 2 — final reward ablation

Both PPO arms use the same shaped evaluator within each course. The common sparse score is also archived per seed. The G0/G2 contrast changes progress, terminal coefficients and crouch costs together. A1 and G2 return scales differ across courses.

| Course | PPO training reward | Completion (%) | 95% bootstrap CI (%) | Finish ticks | Finish-tick 95% CI | Common shaped return | Route progress (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| two-platform-gap | Sparse | 99.69 ± 0.31 | [99.06, 100.00] | 22.40 ± 1.47 | [19.70, 25.10] | 9.95 ± 0.03 | 99.69 ± 0.31 |
| two-platform-gap | Shaped | 100.00 ± 0.00 | [100.00, 100.00] | 21.84 ± 1.44 | [19.10, 24.50] | 9.98 ± 0.00 | 100.00 ± 0.00 |
| diagonal-jump | Sparse | 19.69 ± 13.13 | [0.00, 49.06] | 17.79 ± 0.76 | [17.03, 18.55] | 1.76 ± 1.34 | 19.69 ± 13.13 |
| diagonal-jump | Shaped | 39.69 ± 16.20 | [10.00, 69.69] | 24.63 ± 1.94 | [20.70, 27.12] | 3.73 ± 1.68 | 39.69 ± 16.20 |
| six-jump-guided | Sparse | 0.00 ± 0.00 | [0.00, 0.00] | — | — | -7.63 ± 0.85 | 0.00 ± 0.00 |
| six-jump-guided | Shaped | 0.00 ± 0.00 | [0.00, 0.00] | — | — | 7.72 ± 0.08 | 81.04 ± 0.70 |

## Paired completion checks

The independent unit is the seed. SE uses sample standard deviation divided by √N. The intervals are percentile bootstrap (20,000 seed resamples) and two-sided Student t. Paired differences use an exact two-sided sign-flip test under sign exchangeability, Holm-adjusted within each experiment (30 comparisons in Experiment 1 and three for Experiment 2 completion). Endpoint touching counts as overlap. Course instructions rule out superiority claims whenever arm CIs overlap. With ten pairs, the smallest two-sided sign-flip p is 2/1,024. Over 30 tests the minimum Holm-adjusted p is 0.0586, so Experiment 1 cannot reach a 0.05 family-wise threshold with this test.

| Experiment | Course | Right − left | Completion Δ (percentage points) | Paired 95% bootstrap CI | Holm p | Arm CI overlaps (bootstrap / t) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| exp1 | two-platform-gap | Scripted − Random | 99.06 ± 0.48 | [98.12, 100.00] | 0.0586 | no / no |
| exp1 | two-platform-gap | REINFORCE − Random | 86.25 ± 5.38 | [75.94, 95.62] | 0.0586 | no / no |
| exp1 | two-platform-gap | A2C − Random | 68.44 ± 15.40 | [38.12, 97.50] | 0.3594 | no / no |
| exp1 | two-platform-gap | PPO − Random | 99.06 ± 0.48 | [98.12, 100.00] | 0.0586 | no / no |
| exp1 | two-platform-gap | REINFORCE − Scripted | -12.81 ± 5.34 | [-23.12, -3.75] | 1.0000 | no / no |
| exp1 | two-platform-gap | A2C − Scripted | -30.63 ± 15.15 | [-60.62, -1.88] | 1.0000 | no / yes |
| exp1 | two-platform-gap | PPO − Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | two-platform-gap | A2C − REINFORCE | -17.81 ± 18.51 | [-54.06, 14.06] | 1.0000 | yes / yes |
| exp1 | two-platform-gap | PPO − REINFORCE | 12.81 ± 5.34 | [3.75, 23.12] | 1.0000 | no / no |
| exp1 | two-platform-gap | PPO − A2C | 30.63 ± 15.15 | [1.88, 60.62] | 1.0000 | no / yes |
| exp1 | diagonal-jump | Scripted − Random | 100.00 ± 0.00 | [100.00, 100.00] | 0.0586 | no / no |
| exp1 | diagonal-jump | REINFORCE − Random | 33.12 ± 7.91 | [19.06, 48.12] | 0.0977 | no / no |
| exp1 | diagonal-jump | A2C − Random | 17.50 ± 11.60 | [0.00, 41.56] | 1.0000 | yes / yes |
| exp1 | diagonal-jump | PPO − Random | 39.69 ± 16.20 | [10.00, 69.69] | 1.0000 | no / no |
| exp1 | diagonal-jump | REINFORCE − Scripted | -66.88 ± 7.91 | [-80.94, -51.88] | 0.0586 | no / no |
| exp1 | diagonal-jump | A2C − Scripted | -82.50 ± 11.60 | [-100.00, -58.44] | 0.0977 | no / no |
| exp1 | diagonal-jump | PPO − Scripted | -60.31 ± 16.20 | [-90.00, -30.31] | 0.3594 | no / no |
| exp1 | diagonal-jump | A2C − REINFORCE | -15.62 ± 13.00 | [-38.75, 9.38] | 1.0000 | yes / yes |
| exp1 | diagonal-jump | PPO − REINFORCE | 6.56 ± 15.37 | [-21.88, 35.31] | 1.0000 | yes / yes |
| exp1 | diagonal-jump | PPO − A2C | 22.19 ± 19.74 | [-15.00, 59.38] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | Scripted − Random | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | REINFORCE − Random | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | A2C − Random | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | PPO − Random | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | REINFORCE − Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | A2C − Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | PPO − Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | A2C − REINFORCE | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | PPO − REINFORCE | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp1 | six-jump-guided | PPO − A2C | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |
| exp2 | two-platform-gap | PPO − PPO sparse | 0.31 ± 0.31 | [0.00, 0.94] | 1.0000 | yes / yes |
| exp2 | diagonal-jump | PPO − PPO sparse | 20.00 ± 13.34 | [-0.31, 49.69] | 1.0000 | yes / yes |
| exp2 | six-jump-guided | PPO − PPO sparse | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |

The common shaped-return contrasts form a secondary family of three comparisons.

| Course | Shaped-trained − sparse-trained return | Paired 95% bootstrap CI | Holm p | Arm CI overlaps (bootstrap / t) |
| --- | ---: | ---: | ---: | --- |
| two-platform-gap | 0.03 ± 0.03 | [-0.00, 0.10] | 0.8398 | yes / yes |
| diagonal-jump | 1.98 ± 1.38 | [-0.15, 5.05] | 0.8398 | yes / yes |
| six-jump-guided | 15.35 ± 0.87 | [13.72, 16.99] | 0.0059 | no / no |

## Late-checkpoint learning

The table reports the last three sampled completion means. The paired bootstrap interval describes the observed change across that window. Zero completion on the guided course can coexist with increasing ordered route progress.

| Course | Method | Last three completion means (%) | Paired 95% CI for change (pp) |
| --- | --- | ---: | ---: |
| two-platform-gap | REINFORCE | 82.50 → 84.38 → 87.19 | [1.56, 8.44] |
| two-platform-gap | A2C | 50.31 → 63.44 → 69.38 | [-0.62, 47.81] |
| two-platform-gap | PPO | 100.00 → 99.38 → 100.00 | [0.00, 0.00] |
| two-platform-gap | PPO sparse | 99.69 → 99.38 → 99.69 | [-0.94, 0.94] |
| diagonal-jump | REINFORCE | 22.81 → 30.31 → 33.12 | [2.19, 19.38] |
| diagonal-jump | A2C | 19.38 → 10.62 → 17.50 | [-38.75, 34.69] |
| diagonal-jump | PPO | 37.81 → 39.38 → 39.69 | [-0.62, 5.00] |
| diagonal-jump | PPO sparse | 19.69 → 19.69 → 19.69 | [0.00, 0.00] |
| six-jump-guided | REINFORCE | 0.00 → 0.00 → 0.00 | [0.00, 0.00] |
| six-jump-guided | A2C | 0.00 → 0.00 → 0.00 | [0.00, 0.00] |
| six-jump-guided | PPO | 0.00 → 0.00 → 0.00 | [0.00, 0.00] |
| six-jump-guided | PPO sparse | 0.00 → 0.00 → 0.00 | [0.00, 0.00] |

The paired bootstrap interval for late completion change was above zero for REINFORCE on two-platform-gap, REINFORCE on diagonal-jump.

The A2C diagnostic compares the archived 128-step configuration with the selected five-step configuration on the same seeds. Training budgets are printed in the figure. The configurations differ in more than rollout length, so the comparison describes the whole recipe change.

## Interpretation limits

- The three hand-authored courses are fixed training and evaluation tasks. Treat this as a within-course benchmark with fixed spawns and geometry.
- Baselines have zero training ticks and use the same scheduled evaluations. The scripted controller uses observable geometry, velocity, support and hints. It repeats a deterministic trajectory when the world reset has no effect. Zero-width all-zero or all-one CIs cannot establish equivalence.
- Greedy and sampled results stay separate. The 32 sampled attempts estimate each seed’s policy success and do not enlarge the training-seed sample size. For Autonomous tasks route progress is the native finish indicator. For Guided it includes ordered landings and the finish.
- The methods share policy capacity and a native training tick budget. The pilot screened three A2C settings on one seed. Late-checkpoint changes describe the observed window. The experiment does not estimate asymptotic performance or generalization to new courses.
- The benchmark code and receipts were produced with AI assistance. Course-report prose remains team-authored.

Figures are generated under `artifacts/paper-multiseed-v2/figures` in 300 DPI PNG and SVG. Ribbons and error bars show one seed-level SE on either side of the mean. Dots in the final comparison, ablation, and A2C diagnostic represent individual seeds. Use `seeds.csv` for per-seed trajectories and `summary.json` for the audit and final intervals.

## Method references

- [Horizon at the pinned revision](https://github.com/ludovic111/horizon/commit/41f822b659789780f58d32c63ddfb6887ea1b8bf)
- [Williams (1992), REINFORCE](https://doi.org/10.1007/BF00992696)
- [Mnih et al. (2016), advantage actor-critic](https://proceedings.mlr.press/v48/mniha16.html)
- [Schulman et al. (2017), PPO](https://arxiv.org/abs/1707.06347)
- [Patterson et al. (2024), empirical design](https://www.jmlr.org/papers/v25/23-0183.html)
