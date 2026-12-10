# INF8250AE fixed-course benchmark receipt

Audited 180 runs and 35,640 evaluation episodes. Each learned policy received 163,840 native training ticks per course and seed. Shaped PPO is shared across the two experiments.

Benchmark source commit `07b1c534b17e07c30282fcd8f372e3d34544e09a`. Horizon pin `41f822b659789780f58d32c63ddfb6887ea1b8bf`.

## Reproduce on Windows

```powershell
.\scripts\setup-windows.ps1
.\.venv\Scripts\python.exe research/run.py paper_multiseed pilot --ticks 163840 --eval-every 32768 --workers 3 --root artifacts/paper-multiseed/locomotion-pilot
.\.venv\Scripts\python.exe research/run.py paper_multiseed sweep --ticks 163840 --eval-every 32768 --workers 8
$initialPilotArgs = @()
if (Test-Path artifacts/paper-multiseed/budget-pilot/pilot/manifest.json) {
    $initialPilotArgs = @('--initial-pilot-root', 'artifacts/paper-multiseed/budget-pilot/pilot')
}
.\.venv\Scripts\python.exe research/run.py paper_multiseed_report --pilot-root artifacts/paper-multiseed/locomotion-pilot/pilot @initialPilotArgs --workers 8 --receipts research/paper-multiseed
.\.venv\Scripts\python.exe research/run.py plot_paper_multiseed --receipts research/paper-multiseed
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p 'test_paper_multiseed*.py' -v
.\.venv\Scripts\python.exe -m ruff check python/horizon_parkour scripts research tests/ppo/test_paper_multiseed.py tests/ppo/test_paper_multiseed_report.py
.\.venv\Scripts\python.exe -m ty check
.\scripts\verify-windows.ps1
```

Completed seed directories are published atomically and skipped on rerun with identical inputs. Interrupted seeds restart from tick zero and leave their partial logs in hidden attempt directories. The receipts audit the complete run matrix, checkpoint and log hashes, episode counts and RNG schedule.

## Pilot

| Course | Tick | Sampled finishes / 32 | Ordered progress | Shaped return |
| --- | ---: | ---: | ---: | ---: |
| two-platform-gap | 0 | 8 | 0.250 | 2.326 |
| two-platform-gap | 32,768 | 6 | 0.188 | 1.691 |
| two-platform-gap | 65,536 | 5 | 0.156 | 1.372 |
| two-platform-gap | 98,304 | 26 | 0.812 | 8.062 |
| two-platform-gap | 131,072 | 30 | 0.938 | 9.339 |
| two-platform-gap | 163,840 | 31 | 0.969 | 9.658 |
| diagonal-jump | 0 | 0 | 0.000 | -0.212 |
| diagonal-jump | 32,768 | 2 | 0.062 | 0.422 |
| diagonal-jump | 65,536 | 0 | 0.000 | -0.217 |
| diagonal-jump | 98,304 | 0 | 0.000 | -0.212 |
| diagonal-jump | 131,072 | 0 | 0.000 | -0.204 |
| diagonal-jump | 163,840 | 0 | 0.000 | -0.226 |
| six-jump-guided | 0 | 0 | 0.026 | 0.482 |
| six-jump-guided | 32,768 | 0 | 0.115 | 1.338 |
| six-jump-guided | 65,536 | 0 | 0.333 | 3.160 |
| six-jump-guided | 98,304 | 0 | 0.453 | 4.165 |
| six-jump-guided | 131,072 | 0 | 0.464 | 4.345 |
| six-jump-guided | 163,840 | 0 | 0.505 | 4.672 |

Pilot seed 100 was excluded from all sweep estimates. Pilot training seconds per course and training throughput are recorded in `summary.json`.

The original SB3-initialized PPO pilot yielded zero sampled finishes on each course at 196,608 ticks. Its audit is in `summary.json`. To reproduce that pilot, run the command below from benchmark source commit `2de5048` in a separate checkout with Horizon and the prepared resources configured as in the Windows setup guide.

```powershell
.\.venv\Scripts\python.exe research/run.py paper_multiseed pilot --ticks 196608 --eval-every 32768 --workers 3 --root artifacts/paper-multiseed/budget-pilot
```

The final design initializes all learned actors with a shared, course-independent keyboard prior. The choice was made on pilot seed 100 before the sweep.

## Hyperparameters

| Setting | Value |
| --- | --- |
| Environment | Action v7 (3, 3, 2, 2, 2, 7), Observation v6, scored_deadline_v1 (600 ticks) |
| Actor | FullMapExtractorV2, shared features, 128 × 128 actor MLP, six categorical heads |
| Actor-critic | Same shared extractor, separate 128 × 128 value MLP for PPO/A2C |
| Profiles | Easy/medium A0 vs A1, hard G0 vs G2 |
| Training | CPU, single-thread deterministic PyTorch per worker, 8 Horizon slots |
| Common | Adam (3e-4, epsilon 1e-5), gamma 0.995, entropy coefficient 0.015, grad norm 0.5 |
| Actor initialization | Log prior biases for 60% forward, 70% zero strafe, 45% jump, 75% sprint, 8% crouch and 40% zero yaw. Full six-head probability vectors are in `summary.json`. |
| PPO | 128 steps × 8 slots, batch 256, 4 epochs, GAE 0.95, clip 0.2, value coefficient 0.5 |
| A2C | 128 steps × 8 slots, one full-batch update, GAE 0.95, normalized advantage, value coefficient 0.5 |
| REINFORCE | At least 1,024 ticks per update when possible, then finish in-flight episodes. One Adam step over complete trajectories. Discounted reward-to-go, prior-update EMA moments (decay 0.9, scale floor 0.1), no learned critic. Incomplete checkpoint tails count against budget. |
| Checkpoints | 0, 32,768, 65,536, 98,304, 131,072, 163,840 |
| Training seeds | 101–110 |
| Evaluation | 1 greedy + 32 sampled episodes per checkpoint, from original spawn |
| Evaluation RNG | World seeds 92611–92643, policy seed 61337 + replicate seed, same at each checkpoint |
| Random | Independently uniform Action v7 heads. Greedy ties select the first index. |
| Scripted | Aim with quantized yaw at the public finish or active route hint. Sprint when aligned, jump as short velocity-based lookahead loses local support, release forward near predicted landing. |

## Experiment 1 — final sampled results

Completion is native finishes per attempt. Each table cell shows the mean ± SE across seed means. Finish ticks condition on success and include only seeds with at least one finish. `summary.json` gives both 95% intervals, available seed counts, and greedy results.

| Course | Method | Completion (%) | 95% bootstrap CI (%) | Greedy finishes / 10 | Finish ticks | Route progress (%) | Shaped return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| two-platform-gap | Random | 0.94 ± 0.48 | [0.00, 1.88] | 0 | 105.67 ± 57.74 | 0.94 ± 0.48 | -0.13 ± 0.05 |
| two-platform-gap | Scripted | 100.00 ± 0.00 | [100.00, 100.00] | 10 | 20.00 ± 0.00 | 100.00 ± 0.00 | 9.98 ± 0.00 |
| two-platform-gap | REINFORCE | 39.69 ± 5.37 | [30.00, 50.00] | 2 | 21.37 ± 1.47 | 39.69 ± 5.37 | 3.83 ± 0.55 |
| two-platform-gap | A2C | 8.75 ± 1.02 | [6.88, 10.62] | 0 | 31.02 ± 1.71 | 8.75 ± 1.02 | 0.67 ± 0.10 |
| two-platform-gap | PPO | 89.38 ± 4.52 | [80.00, 96.88] | 10 | 23.73 ± 1.13 | 89.38 ± 4.52 | 8.89 ± 0.46 |
| diagonal-jump | Random | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 0.00 ± 0.00 | -0.21 ± 0.00 |
| diagonal-jump | Scripted | 100.00 ± 0.00 | [100.00, 100.00] | 10 | 17.00 ± 0.00 | 100.00 ± 0.00 | 9.98 ± 0.00 |
| diagonal-jump | REINFORCE | 7.81 ± 3.88 | [1.56, 15.94] | 0 | 22.65 ± 2.91 | 7.81 ± 3.88 | 0.58 ± 0.39 |
| diagonal-jump | A2C | 1.88 ± 0.69 | [0.62, 3.12] | 0 | 44.00 ± 8.22 | 1.88 ± 0.69 | -0.03 ± 0.07 |
| diagonal-jump | PPO | 15.31 ± 9.46 | [0.62, 35.94] | 1 | 153.55 ± 124.49 | 15.31 ± 9.46 | 1.33 ± 0.97 |
| six-jump-guided | Random | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 0.10 ± 0.07 | -0.55 ± 0.02 |
| six-jump-guided | Scripted | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 83.33 ± 0.00 | 8.07 ± 0.00 |
| six-jump-guided | REINFORCE | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 11.98 ± 1.64 | 1.43 ± 0.14 |
| six-jump-guided | A2C | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 4.84 ± 0.74 | 0.80 ± 0.07 |
| six-jump-guided | PPO | 0.00 ± 0.00 | [0.00, 0.00] | 0 | — | 52.45 ± 1.88 | 4.87 ± 0.17 |

## Experiment 2 — final reward ablation

Both PPO arms use the same shaped evaluator within each course. The common sparse score is also archived per seed. The G0/G2 contrast changes progress, terminal coefficients and crouch costs together. A1 and G2 return scales differ across courses.

| Course | PPO training reward | Completion (%) | 95% bootstrap CI (%) | Common shaped return | Route progress (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| two-platform-gap | Sparse | 94.38 ± 2.37 | [89.69, 98.44] | 9.40 ± 0.24 | 94.38 ± 2.37 |
| two-platform-gap | Shaped | 89.38 ± 4.52 | [80.00, 96.88] | 8.89 ± 0.46 | 89.38 ± 4.52 |
| diagonal-jump | Sparse | 12.19 ± 8.13 | [0.00, 30.31] | 1.00 ± 0.83 | 12.19 ± 8.13 |
| diagonal-jump | Shaped | 15.31 ± 9.46 | [0.62, 35.94] | 1.33 ± 0.97 | 15.31 ± 9.46 |
| six-jump-guided | Sparse | 0.00 ± 0.00 | [0.00, 0.00] | -6.82 ± 0.69 | 0.00 ± 0.00 |
| six-jump-guided | Shaped | 0.00 ± 0.00 | [0.00, 0.00] | 4.87 ± 0.17 | 52.45 ± 1.88 |

## Paired completion checks

The independent unit is the seed. SE uses sample standard deviation divided by √N. The intervals are percentile bootstrap (20,000 seed resamples) and two-sided Student t. Paired differences use an exact two-sided sign-flip test under sign exchangeability, Holm-adjusted within each experiment (30 comparisons in Experiment 1 and three for Experiment 2 completion). Endpoint touching counts as overlap. Course instructions rule out superiority claims whenever arm CIs overlap. With ten pairs, the smallest two-sided sign-flip p is 2/1,024. Over 30 tests the minimum Holm-adjusted p is 0.0586, so Experiment 1 cannot reach a 0.05 family-wise threshold with this test.

| Experiment | Course | Right − left | Completion Δ (percentage points) | Paired 95% bootstrap CI | Holm p | Arm CI overlaps (bootstrap / t) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| exp1 | two-platform-gap | Scripted − Random | 99.06 ± 0.48 | [98.12, 100.00] | 0.0586 | no / no |
| exp1 | two-platform-gap | REINFORCE − Random | 38.75 ± 5.59 | [28.75, 49.38] | 0.0586 | no / no |
| exp1 | two-platform-gap | A2C − Random | 7.81 ± 1.16 | [5.62, 10.00] | 0.0742 | no / no |
| exp1 | two-platform-gap | PPO − Random | 88.44 ± 4.84 | [78.44, 96.25] | 0.0586 | no / no |
| exp1 | two-platform-gap | REINFORCE − Scripted | -60.31 ± 5.37 | [-70.00, -50.00] | 0.0586 | no / no |
| exp1 | two-platform-gap | A2C − Scripted | -91.25 ± 1.02 | [-93.12, -89.38] | 0.0586 | no / no |
| exp1 | two-platform-gap | PPO − Scripted | -10.62 ± 4.52 | [-20.00, -3.12] | 0.2656 | no / no |
| exp1 | two-platform-gap | A2C − REINFORCE | -30.94 ± 5.81 | [-41.88, -20.31] | 0.0742 | no / no |
| exp1 | two-platform-gap | PPO − REINFORCE | 49.69 ± 5.30 | [40.00, 59.69] | 0.0586 | no / no |
| exp1 | two-platform-gap | PPO − A2C | 80.62 ± 4.70 | [70.94, 88.12] | 0.0586 | no / no |
| exp1 | diagonal-jump | Scripted − Random | 100.00 ± 0.00 | [100.00, 100.00] | 0.0586 | no / no |
| exp1 | diagonal-jump | REINFORCE − Random | 7.81 ± 3.88 | [1.56, 15.94] | 1.0000 | no / yes |
| exp1 | diagonal-jump | A2C − Random | 1.88 ± 0.69 | [0.62, 3.12] | 1.0000 | no / no |
| exp1 | diagonal-jump | PPO − Random | 15.31 ± 9.46 | [0.62, 35.94] | 1.0000 | no / yes |
| exp1 | diagonal-jump | REINFORCE − Scripted | -92.19 ± 3.88 | [-98.44, -84.06] | 0.0586 | no / no |
| exp1 | diagonal-jump | A2C − Scripted | -98.12 ± 0.69 | [-99.38, -96.88] | 0.0586 | no / no |
| exp1 | diagonal-jump | PPO − Scripted | -84.69 ± 9.46 | [-99.38, -64.06] | 0.0586 | no / no |
| exp1 | diagonal-jump | A2C − REINFORCE | -5.94 ± 3.97 | [-14.06, 0.62] | 1.0000 | yes / yes |
| exp1 | diagonal-jump | PPO − REINFORCE | 7.50 ± 6.46 | [-2.50, 20.94] | 1.0000 | yes / yes |
| exp1 | diagonal-jump | PPO − A2C | 13.44 ± 9.55 | [-1.56, 34.06] | 1.0000 | yes / yes |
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
| exp2 | two-platform-gap | PPO − PPO sparse | -5.00 ± 5.65 | [-16.25, 4.38] | 0.9375 | yes / yes |
| exp2 | diagonal-jump | PPO − PPO sparse | 3.12 ± 1.47 | [0.62, 5.94] | 0.3750 | yes / yes |
| exp2 | six-jump-guided | PPO − PPO sparse | 0.00 ± 0.00 | [0.00, 0.00] | 1.0000 | yes / yes |

The common shaped-return contrasts form a secondary family of three comparisons.

| Course | Shaped-trained − sparse-trained return | Paired 95% bootstrap CI | Holm p | Arm CI overlaps (bootstrap / t) |
| --- | ---: | ---: | ---: | --- |
| two-platform-gap | -0.51 ± 0.58 | [-1.66, 0.45] | 0.4238 | yes / yes |
| diagonal-jump | 0.34 ± 0.15 | [0.08, 0.63] | 0.0508 | yes / yes |
| six-jump-guided | 11.69 ± 0.79 | [10.43, 13.30] | 0.0059 | no / no |

## Interpretation limits

- The three hand-authored courses are fixed training and evaluation tasks. Treat this as a within-course benchmark with fixed spawns and geometry.
- Baselines have zero training ticks and use the same scheduled evaluations. The scripted controller uses observable geometry, velocity, support and hints. It repeats a deterministic trajectory when the world reset has no effect. Zero-width all-zero or all-one CIs cannot establish equivalence.
- Greedy and sampled results stay separate. The 32 sampled attempts estimate each seed’s policy success and do not enlarge the training-seed sample size. For Autonomous tasks route progress is the native finish indicator. For Guided it includes ordered landings and the finish.
- This is a matched policy-capacity and sample-budget comparison of fixed hyperparameter choices. The common initialization and budget were selected using PPO. Sensitivity to alternative hyperparameters and generalization to new courses were outside this experiment.
- The benchmark code and receipts were produced with AI assistance. Course-report prose remains team-authored.

Figures are generated under `artifacts/paper-multiseed/figures/` in 300 DPI PNG and SVG. Use `seeds.csv` for per-seed trajectories and `summary.json` for the audit and final intervals.

## Method references

- [Horizon at the pinned revision](https://github.com/horizon-rust/horizon/commit/41f822b659789780f58d32c63ddfb6887ea1b8bf)
- [Williams (1992), REINFORCE](https://doi.org/10.1007/BF00992696)
- [Mnih et al. (2016), advantage actor-critic](https://proceedings.mlr.press/v48/mniha16.html)
- [Schulman et al. (2017), PPO](https://arxiv.org/abs/1707.06347)
- [Patterson et al. (2024), empirical design](https://www.jmlr.org/papers/v25/23-0183.html)
