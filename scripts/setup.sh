#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in git cargo rustc rustfmt cargo-clippy; do
  command -v "$tool" >/dev/null || { printf 'Missing required tool: %s (install Rust 1.99.1 with rustfmt and clippy)\n' "$tool" >&2; exit 1; }
done
version=$(rustc --version)
[[ "$version" == 'rustc 1.99.1 '* ]] || { printf 'Expected Rust 1.99.1, got %s\n' "$version" >&2; exit 1; }
horizon=${HORIZON_DIR:-../horizon}
if git -C "$horizon" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  commit=$(git -C "$horizon" rev-parse HEAD)
  printf 'Horizon reference available: %s (%s)\n' "$horizon" "$commit"
  [[ "$commit" == 41f822b659789780f58d32c63ddfb6887ea1b8bf ]] || printf 'Warning: checkout differs from the reference commit; M2 must use the pinned commit.\n' >&2
else
  printf 'Horizon checkout not found at %s; optional for M0, required for later integration.\n' "$horizon"
fi
printf 'Rust and required M0 tools available: %s\n' "$version"
