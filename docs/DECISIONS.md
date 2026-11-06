# Architecture decisions

## Separate repository — final
Rationale: independent research history and no changes to the reference checkout. Alternative: develop inside Horizon; rejected to preserve separation.

## Reuse controlled tick — provisional
Rationale: measured existing composed tick and existing parity work. Alternatives: rewrite or extract physics; defer both until evidence justifies a change and approval is given.

## Pin Horizon — final
M2a pins `horizon-client-lib` and `horizon-core` as Git dependencies at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. Cargo resolves the sibling crates from that source. The consuming workspace repeats Horizon's `[patch.crates-io]` entries for `naga`, `wgpu-hal` and `libmimalloc-sys` using the same Git revision because Cargo applies patches only at the root. Cargo resolved and built the patched packages and records their sources in `Cargo.lock`.

The baseline's path-based setup would require a separate checkout and revision validation for each build. A pinned Git dependency lets Cargo acquire and verify the source directly. The opt-in `horizon` feature keeps client compilation and game data out of course-only verification, while Cargo still resolves the dependency graph in the shared lockfile.

## Determinism — provisional
Explicitly own and reset relevant player, world and RNG state; verify repeatability rather than assuming cross-platform bit identity. Alternative: best-effort nondeterminism; rejected for validation.

## Course format v1 — implemented in M1

The [course format](COURSE_FORMAT.md) uses strict, versioned JSON with explicit block placements and coordinate-sorted output. Explicit geometry lets later tools reconstruct a generated course independently of generator code or seed. A closed list of two full blocks keeps format validation independent of Horizon's registry. Registry resolution and player-sized collision checks belong to the future loader and environment.
