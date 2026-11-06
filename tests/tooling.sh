#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if output=$(CC=/nonexistent ./scripts/setup.sh 2>&1); then
  printf 'setup unexpectedly accepted a missing compiler\n' >&2; exit 1
fi
if [[ "$output" != *'C compiler/linker check failed for /nonexistent'* ]]; then
  printf 'setup did not diagnose the missing compiler\n%s\n' "$output" >&2; exit 1
fi
if env -u HORIZON_RESOURCES ./scripts/benchmark.sh >/dev/null 2>&1; then
  printf 'benchmark unexpectedly accepted missing resources\n' >&2; exit 1
fi
if HORIZON_RESOURCES=/nonexistent HORIZON_BASELINE_BINARY=/nonexistent ./scripts/benchmark.sh >/dev/null 2>&1; then
  printf 'benchmark unexpectedly accepted a missing executable\n' >&2; exit 1
fi
if HORIZON_RESOURCES=/nonexistent HORIZON_BASELINE_BINARY=/bin/true ./scripts/benchmark.sh >/dev/null 2>&1; then
  printf 'benchmark unexpectedly accepted missing movement data\n' >&2; exit 1
fi
printf 'Tooling failure-path tests passed.\n'
