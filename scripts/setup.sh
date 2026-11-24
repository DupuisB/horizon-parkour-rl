#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in git cargo rustc rustfmt cargo-clippy; do
  command -v "$tool" >/dev/null || { printf 'Missing required tool: %s (install Rust 1.99.1 with rustfmt and clippy)\n' "$tool" >&2; exit 1; }
done
version=$(rustc --version)
[[ "$version" == 'rustc 1.99.1 '* ]] || { printf 'Expected Rust 1.99.1, got %s\n' "$version" >&2; exit 1; }
compiler=${CC:-cc}
probe_dir=$(mktemp -d)
trap 'rm -rf -- "$probe_dir"' EXIT
printf 'int main(void) { return 0; }\n' > "$probe_dir/probe.c"
if ! "$compiler" "$probe_dir/probe.c" -o "$probe_dir/probe"; then
  printf 'C compiler/linker check failed for %s. Install a native C toolchain (for example, build-essential on Ubuntu) or set CC to a working compiler executable.\n' "$compiler" >&2
  exit 1
fi
if [[ -n "${HORIZON_DIR:-}" ]]; then
  horizon=$HORIZON_DIR
elif [[ -d "$PWD/minecraft/horizon" ]]; then
  horizon="$PWD/minecraft/horizon"
else
  horizon=../horizon
fi
if git -C "$horizon" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  commit=$(git -C "$horizon" rev-parse HEAD)
  printf 'Horizon reference available: %s (%s)\n' "$horizon" "$commit"
  [[ "$commit" == 41f822b659789780f58d32c63ddfb6887ea1b8bf ]] || printf 'Warning: checkout differs from the reference commit. Cargo uses the pinned Git dependency.\n' >&2
else
  printf 'Optional Horizon reference checkout not found at %s.\n' "$horizon"
fi
printf 'Required Rust and Git tools available: %s. C compiler/linker probe passed.\n' "$version"
