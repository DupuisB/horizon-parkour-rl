# Architecture decisions

## Separate repository — final
Rationale: independent research history and no changes to the reference checkout. Alternative: develop inside Horizon; rejected to preserve separation.

## Reuse controlled tick — provisional
Rationale: measured existing composed tick and existing parity work. Alternatives: rewrite or extract physics; defer both until evidence justifies a change and approval is given.

## Pin Horizon — final
Reference: `41f822b659789780f58d32c63ddfb6887ea1b8bf`. No moving branches. The existing benchmark uses sibling path dependencies and workspace-local Cargo patches for naga, wgpu-hal and mimalloc. A path alone is not reproducible.

Recommended next step: acquire a separate checkout at the exact commit (or an explicitly pinned Git dependency), apply the upstream workspace's local Cargo patches at the consuming workspace, retain a lockfile, and verify that dependency source and patches resolve at that same commit. Evaluate Cargo Git workspace and patch resolution in M2 before choosing a concrete integration. A separately maintained fork pinned by full commit is an option if upstream accessibility or changes require it; no fork is required yet. A future upstream physics crate could reduce the closure, but does not exist today. Git availability, patch behavior and the repository's external game-resource requirements remain unverified for this project. M0 intentionally has no Horizon Cargo dependency, so its lockfile does not pin Horizon; the reference hash is a documented target, not an enforced dependency.

## Determinism — provisional
Explicitly own and reset relevant player, world and RNG state; verify repeatability rather than assuming cross-platform bit identity. Alternative: best-effort nondeterminism; rejected for validation.

## Course format v1 — implemented in M1

The [course format](COURSE_FORMAT.md) uses strict, versioned JSON with explicit block placements and coordinate-sorted output. Explicit geometry lets later tools reconstruct a generated course independently of generator code or seed. A closed list of two full blocks keeps format validation independent of Horizon's registry. Registry resolution and player-sized collision checks belong to the future loader and environment.
