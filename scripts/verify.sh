#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for file in AGENTS.md README.md Cargo.toml Cargo.lock rust-toolchain.toml docs/SPEC.md docs/ARCHITECTURE.md docs/MILESTONES.md docs/DECISIONS.md docs/BASELINE.md docs/COURSE_FORMAT.md scripts/setup.sh scripts/benchmark.sh tests/tooling.sh; do
  [[ -s "$file" ]] || { printf 'Missing or empty required file: %s\n' "$file" >&2; exit 1; }
done
./scripts/setup.sh
cargo metadata --locked --no-deps --format-version 1 >/dev/null
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
./tests/tooling.sh
printf 'Project verification passed, including course tests and benchmark wrapper failure paths.\n'
