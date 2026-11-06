#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo_args=(--locked)
case "${1:-}" in
  '') ;;
  --horizon) cargo_args+=(--features horizon) ;;
  *) printf 'Usage: %s [--horizon]\n' "$0" >&2; exit 2 ;;
esac
for file in AGENTS.md README.md Cargo.toml Cargo.lock rust-toolchain.toml docs/SPEC.md docs/ARCHITECTURE.md docs/MILESTONES.md docs/DECISIONS.md docs/BASELINE.md docs/COURSE_FORMAT.md docs/HORIZON_INTEGRATION.md docs/ENVIRONMENT.md scripts/setup.sh scripts/benchmark.sh tests/tooling.sh; do
  [[ -s "$file" ]] || { printf 'Missing or empty required file: %s\n' "$file" >&2; exit 1; }
done
./scripts/setup.sh
cargo metadata --locked --no-deps --format-version 1 >/dev/null
cargo fmt --all -- --check
cargo check --workspace --all-targets "${cargo_args[@]}"
cargo clippy --workspace --all-targets "${cargo_args[@]}" -- -D warnings
cargo test --workspace "${cargo_args[@]}"
./tests/tooling.sh
if [[ "${1:-}" == --horizon ]]; then
  printf 'Project verification passed, including the Horizon movement and environment tests.\n'
else
  printf 'Course and tooling verification passed. Run %s --horizon with prepared resources to verify the controlled tick.\n' "$0"
fi
