#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HORIZON_RESOURCES:?set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle}"
if [[ ${1:-} != "" && ${1:-} != "--ppo" ]] || [[ $# -gt 1 ]]; then
    echo "Usage: $0 [--ppo]" >&2
    exit 2
fi
export PYO3_PYTHON
PYO3_PYTHON=$(command -v python)
python -m unittest discover -s tests/rewards -v
cargo clippy --locked --features python --all-targets -- -D warnings
cargo test --locked --features python --lib python::tests
targets=(--example python-oracle --bin parkour-reachability)
if [[ ${1:-} == "--ppo" ]]; then
    targets+=(--bin parkour-benchmark)
fi
cargo build --locked --features horizon "${targets[@]}"
python -m unittest discover -s tests/python -v
if [[ ${1:-} == "--ppo" ]]; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        python -m unittest discover -s tests/ppo -v
fi
