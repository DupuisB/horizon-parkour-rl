# Agent guide

Build a reproducible parkour research environment using Horizon's controlled physics tick. The code and datasets of Horizon and the benchmark are read-only references.

- Read the relevant milestone in `docs/MILESTONES.md` before coding. Work on one milestone; do not silently expand scope.
- `docs/SPEC.md` defines goals, `docs/ARCHITECTURE.md` distinguishes proposed from existing components, `docs/DECISIONS.md` records tradeoffs, and `docs/BASELINE.md` cites benchmark evidence. `src/` is the small Rust foundation; `scripts/` holds checks.
- Prefer the simplest correct design, small testable interfaces, deterministic behavior, and few dependencies. Avoid premature optimization. Record consequential decisions.
- Reuse Horizon physics; do not rewrite or extract it without explicit approval. Preserve reference commit `41f822b659789780f58d32c63ddfb6887ea1b8bf`; identify API dependencies explicitly. Do not change the original Horizon checkout or baseline evidence. Document any needed upstream change.
- Before reporting a milestone complete, run setup, `scripts/verify.sh`, and milestone-specific acceptance tests. Report exact commands, failures, skips, and limitations. A documented roadmap is not an accepted milestone; acceptance requires user approval.
- Make atomic commits regularly: commit each coherent, independently reviewable unit of work as soon as it is complete and appropriately verified. Use descriptive messages; do not combine unrelated changes or include someone else's unapproved work. Report verification failures and do not commit broken work unless explicitly requested. Respect instructions to avoid commits, keep changes reviewable, and never rewrite existing history.
- Report changes, files modified, commands and results, known limitations, current Git commit, and the recommended next action.
- Ensure regular and atomical commits. Use conventional commits.