#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HORIZON_RESOURCES:?set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle}"
export PYO3_PYTHON
PYO3_PYTHON=$(command -v python)
cargo clippy --locked --features python --all-targets -- -D warnings
cargo test --locked --features python --lib python::tests
cargo build --locked --features horizon --example python-oracle --bin parkour-reachability
python -m unittest discover -s tests/python -v
