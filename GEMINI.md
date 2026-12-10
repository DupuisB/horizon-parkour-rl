# Agent guide

Build a reproducible parkour research environment using Horizon's controlled physics tick. The code and datasets of Horizon and the benchmark are read-only references.

- Read the relevant project documentation before coding. Keep the change within the requested scope.
- `README.md` defines project goals, `docs/ARCHITECTURE.md` describes the components, and `docs/DECISIONS.md` records tradeoffs. The Rust foundation is in `src/`. See `docs/WINDOWS.md` for setup and verification.
- Prefer the simplest correct design, small testable interfaces, deterministic behavior, and few dependencies. Avoid premature optimization. Record consequential decisions.
- Reuse Horizon physics; do not rewrite or extract it without explicit approval. Preserve reference commit `41f822b659789780f58d32c63ddfb6887ea1b8bf`; identify API dependencies explicitly. Do not change the original Horizon checkout or baseline evidence. Document any needed upstream change.
- Before reporting a milestone complete, run `scripts/setup-windows.ps1`, `scripts/verify-windows.ps1`, and milestone-specific acceptance tests. Report exact commands, failures, skips, and limitations. A documented roadmap is not an accepted milestone; acceptance requires user approval.
- Make atomic commits regularly: commit each coherent, independently reviewable unit of work as soon as it is complete and appropriately verified. Use descriptive messages; do not combine unrelated changes or include someone else's unapproved work. Report verification failures and do not commit broken work unless explicitly requested. Respect instructions to avoid commits, keep changes reviewable, and never rewrite existing history.
- Report changes, files modified, commands and results, known limitations, current Git commit, and the recommended next action. Use Conventional Commits.

## Course context and grading requirements (`docs/gradescope/`)

This codebase backs the **INF8250AE (Reinforcement Learning, 2026 Fall)** course project (*Learning Minecraft Parkour with Reinforcement Learning*, Polytechnique Montréal / Mila, Prof. Amir-massoud Farahmand).

- **Source documents**:
  - `docs/gradescope/project.pdf`: Official project instructions (version 2026-11-06).
  - `docs/gradescope/submission_proposal.pdf`: Graded proposal (5/5 pts) by Benjamin Dupuis, Edouard Pompée, Gaël Liénard, and Victor Woelffel.
- **Deliverables & grading**:
  - Proposal (5%, Nov 16, 2026) and Report + reproducible Source Code (25%, Dec 11, 2026); ~15 points are reserved for workshop/conference-level excellence.
  - **Report format**: 6–8 pages (LaTeX / NeurIPS style encouraged, large margins). Required sections: *Problem Definition and Motivation*, *Summary of Prior Work*, *Your Contributions* (MDP specification, codebase usage, algorithms/experimental design, baseline comparisons), *Negative Results* (optional but encouraged, with failure analysis), *Conclusions*, and *Individual Contributions* (detailed role per team member; all four members must participate in writing).
- **Academic integrity & LLM policy**:
  - LLMs may assist with code and revising human-written prose, but **must not** write the majority of the report ("no AI slop"; authors must own every claim and reasoning). Transparently disclose AI usage for simulation/infrastructure code as committed in the proposal.
- **Scientific & statistical expectations**:
  - Follow empirical RL best practices (Patterson et al., 2024): run multiple independent seeds (~10+ runs as a rough rule of thumb), report mean performance with confidence intervals / standard error ($\sigma/\sqrt{N}$), and do not claim one method outperforms another when intervals overlap.
  - Compare multiple RL algorithms (at least 2–3, e.g., PPO, A2C, REINFORCE as proposed) and non-RL/non-learning baselines (random, scripted controller, pathfinding references such as Baritone). Report **actual course completion** separately from intermediate shaped rewards.
- **Proposal grader feedback to address in the final report**:
  1. Fix broken repository links (annotated on the Horizon reference in Section 1) and verify all URLs.
  2. Explicitly cite all algorithms, baselines, and prior systems referenced (PPO, A2C, REINFORCE, Baritone, MineRL, Malmo, Horizon, Patterson et al. 2024, etc.).
  3. Justify observation representation vs. compute cost (pixel inputs vs. structured clearance/voxel/full-map observations).

## Prior research and report pack (`artifacts/report-pack/`)

Another agent compiled an audited historical synthesis, benchmark recount, figure/video suite, and QA pack under `artifacts/report-pack/` (covering history through cutoff commit `89b4bddc256cbe0c85ed57d136b182c077c98035` on 9 Dec 2026, with Horizon pinned at `41f822b659789780f58d32c63ddfb6887ea1b8bf`, Minecraft Java 26.3, followed by report-pack commits `afe82bc`..`3eff819`). Because `artifacts/` is gitignored, links into `artifacts/` only resolve in workspaces with the local evidence archive.

- **Key documents**:
  - `artifacts/report-pack/REPORT_BRIEF.md`: Chronology and technical rationale across M0–M7, Studio/Windows migration, Action v1→v7, Observation v6 / Clearance (44→197 ch) / Voxel (`8×17×11`), Campaign V2/V3/V4, Diverse Generator V1/V2, Matched PLR V1/V2, Stage A/B 5M Runway PLR, and Diverse Voxel 10k (27M ticks).
  - `artifacts/report-pack/QA.md`: Independent recount of 21 campaign logs and 13 matched diverse entries (6,868 attempts across 404 courses at seed `70123`), SHA-256 freeze/seal audits, cross-split occupancy/fingerprint checks, and exact verification command logs.
  - `artifacts/report-pack/FIGURES.md`, `GALLERY.md`, and `BLOG_DRAFT.md`: 23 static figure sets (`figures/`), 24 trajectory plates (`trajectories/`), 24 MP4/GIF video pairs (`videos/`), 48 Studio replays (`studio-replays/`), machine-readable audits (`receipts/`), and regeneration/QA scripts (`scripts/`). Treat `BLOG_DRAFT.md` as evidence/reference only; do not copy LLM-authored text into the course report.
- **Key benchmark facts & caveats**:
  - **Keep cohorts separate**: Original 100-sample campaign banks (V2 final: 18 courses, seed `302750411`; Sealed V3: 28 courses, seed `907151983`) use different schedules from the shared 16-sample frozen diverse benchmark (404 courses at seed `70123`: 188 dev, 188 held-out including 154 historical unseen-occupancy, 28 Sealed V3).
  - **Held-out cross-model snapshot (188 courses, seed `70122` training / `70123` eval)**: 5M Stage B Runway PLR (1,090 train courses, 5,000,000 ticks) scored 78.96% sampled (`2,375/3,008`), 78.19% greedy (`147/188`), 83.32% unseen-occupancy sampled (`2,053/2,464`), `26/128` sparse routes, and `5/128` flat double Neos. Diverse Voxel 10k final (10,000 train courses, 27,033,600 ticks) scored 79.12% sampled (`2,380/3,008`), 86.17% greedy (`162/188`), 81.74% unseen-occupancy sampled (`2,014/2,464`), `0/128` sparse routes, `48/128` flat double Neos, and `92/128` dense routes (vs. `60/128` for Runway).
  - **Known evidence gaps vs. course requirements**: (1) diverse/scaled comparisons currently use a single training seed and vary in warm start, pool size, and tick budget — matched multi-seed runs and non-PPO/non-RL baselines are needed for causal claims and confidence intervals; (2) `Sealed V3` was reused as a go/no-go gate in the 10k run (`71.21%` vs. `65.08%` floor), so fresh transfer claims require a newly sealed post-selection test bank; (3) M3 local-player parity retains the documented minor wall-contact/sprint limitation.
