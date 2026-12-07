# Agent guide

Build a reproducible parkour research environment using Horizon's controlled physics tick. The code and datasets of Horizon and the benchmark are read-only references.

- Read the relevant project documentation before coding. Keep the change within the requested scope.
- `README.md` defines project goals, `docs/ARCHITECTURE.md` describes the components, and `docs/DECISIONS.md` records tradeoffs. The Rust foundation is in `src/`. See `docs/WINDOWS.md` for setup and verification.
- Prefer the simplest correct design, small testable interfaces, deterministic behavior, and few dependencies. Avoid premature optimization. Record consequential decisions.
- Reuse Horizon physics; do not rewrite or extract it without explicit approval. Preserve reference commit `41f822b659789780f58d32c63ddfb6887ea1b8bf`; identify API dependencies explicitly. Do not change the original Horizon checkout or baseline evidence. Document any needed upstream change.
- Before reporting a milestone complete, run `scripts/setup-windows.ps1`, `scripts/verify-windows.ps1`, and milestone-specific acceptance tests. Report exact commands, failures, skips, and limitations. A documented roadmap is not an accepted milestone; acceptance requires user approval.
- Make atomic commits regularly: commit each coherent, independently reviewable unit of work as soon as it is complete and appropriately verified. Use descriptive messages; do not combine unrelated changes or include someone else's unapproved work. Report verification failures and do not commit broken work unless explicitly requested. Respect instructions to avoid commits, keep changes reviewable, and never rewrite existing history.
- Report changes, files modified, commands and results, known limitations, current Git commit, and the recommended next action. Use Conventional Commits.