# M6a1 fixed-policy baseline evaluation

## Protocol

The evaluation used all 160 training, 20 validation and 20 evaluation courses in `m5b2-v1`, in manifest order within each split. The existing Rust benchmark CLI reconstructed and checked each course against its recorded geometry hash. Each policy ran once per course per pass with seed `20261106`, a 40-tick episode limit and failure below Y = 60. The evaluator used the public Python batch API with one slot per course in a split, stepping each slot until its terminal or truncated result. [Frozen benchmark](CALIBRATION.md#frozen-benchmark-and-evidence), [policy interface](PYTHON_RL.md).

- **Inactive** holds no keys on any tick.
- **Random** samples each of the four action components independently and uniformly every tick. It uses NumPy PCG64 initialized by the evaluation seed and the split index (0 training, 1 validation, 2 evaluation).
- **Scripted** uses the M2 hand-authored gap fixture route on every course. It holds no keys on ticks 1–2, holds forward from tick 3 onward, adds sprint from tick 6 onward and presses jump on tick 9 only. [M2 fixture route](ENVIRONMENT.md#scripted-validation).

The fixture route, random distribution and seed, and episode limits were fixed in evaluator commit `867c8a3f04a4a733427bbf6121e11e70b36f4fff` before running the validation and evaluation splits. The evaluator uses the course IDs, split assignments, categories and reconstructed geometry. Witness actions and landing traces are kept in their separate M5b2 archive.

## Results by split

| Split | Policy | Success | Failure | Truncation | Mean ticks | Mean return |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Training | Random | 0.62% | 41.25% | 58.13% | 36.12 | -0.406 |
| Training | Scripted | 16.25% | 79.38% | 4.38% | 25.21 | -0.631 |
| Validation | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Validation | Random | 0.00% | 30.00% | 70.00% | 35.15 | -0.300 |
| Validation | Scripted | 10.00% | 90.00% | 0.00% | 22.60 | -0.800 |
| Evaluation | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Evaluation | Random | 0.00% | 45.00% | 55.00% | 34.40 | -0.450 |
| Evaluation | Scripted | 10.00% | 90.00% | 0.00% | 26.50 | -0.800 |

## Held-out evaluation by jump category

| Category | Policy | Success | Failure | Truncation | Mean ticks | Mean return |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Basic straight (4) | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Basic straight (4) | Random | 0.00% | 50.00% | 50.00% | 33.75 | -0.500 |
| Basic straight (4) | Scripted | 50.00% | 50.00% | 0.00% | 22.00 | 0.000 |
| Long straight (3) | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Long straight (3) | Random | 0.00% | 66.67% | 33.33% | 37.00 | -0.667 |
| Long straight (3) | Scripted | 0.00% | 100.00% | 0.00% | 27.67 | -1.000 |
| Basic diagonal (6) | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Basic diagonal (6) | Random | 0.00% | 16.67% | 83.33% | 36.67 | -0.167 |
| Basic diagonal (6) | Scripted | 0.00% | 100.00% | 0.00% | 27.67 | -1.000 |
| Extended diagonal (7) | Inactive | 0.00% | 0.00% | 100.00% | 40.00 | 0.000 |
| Extended diagonal (7) | Random | 0.00% | 57.14% | 42.86% | 31.71 | -0.571 |
| Extended diagonal (7) | Scripted | 0.00% | 100.00% | 0.00% | 27.57 | -1.000 |

The JSON includes exact counts and rates, per-category results for every split, and split-by-policy throughput and trace hashes. [Machine-readable results](m6a1-baselines.json).

## Throughput and replay

Each pass applied 20,186 ticks across 600 episodes. Aggregate throughput was 202.2k and 188.7k ticks/s in the first process and 190.4k and 193.1k ticks/s in the second. The measurement divides applied ticks by time spent inside the Python batch's `step` calls, including validation, the Rust tick, feature construction and result assembly. It excludes course export, resources, world construction, resets, policy computation, trace hashing and reporting.

Each process reset and replayed every policy with the same seed. All nine split-by-policy trace hashes matched within and across both processes, as did all counts, rates, lengths and returns. The hash includes the initial observation and each round's active mask, actions, observations, rewards, completed ticks and statuses.

The run used a release build on CPU 0 of an Intel Core Ultra 7 255H under x86-64 WSL2, Rust 1.99.1, the Zig 0.14.1 C compiler wrapper and the prepared Minecraft Java 26.3 bundle. The results cover one policy seed and same-build replay. The benchmark covers witnessed-reachable level single jumps. Multi-platform completion, broader vanilla parity, other hosts and cross-build determinism remain open. The scripted baseline uses no lateral steering.

## Verification and reproduction

The Python interface is at `f1488518a4d149fb1f12fe0d8f97a275e97816e2` and the evaluator is at `867c8a3f04a4a733427bbf6121e11e70b36f4fff`. From the repository root with uv, Rust and the [prepared resource bundle](HORIZON_INTEGRATION.md), run:

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/26.3
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv python install 3.12.14
uv lock --check
uv sync --locked --no-install-project
. .venv/bin/activate
maturin develop --release --locked
./scripts/verify.sh
./scripts/verify.sh --horizon
./scripts/verify-python.sh
cargo build --release --locked --features horizon --bin parkour-benchmark
mkdir -p artifacts
taskset -c 0 python scripts/evaluate-baselines.py --split training --output artifacts/m6a1-training-smoke.json
taskset -c 0 python scripts/evaluate-baselines.py --split all --seed 20261106 --output artifacts/m6a1-baselines.json
taskset -c 0 python scripts/evaluate-baselines.py --split all --seed 20261106 --output artifacts/m6a1-baselines-repeat.json
git diff --check
git diff --exit-code 8302559 -- benchmark
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short
```

`taskset -c 0` pins these measurements to CPU 0. The evaluator defaults to training and requires an explicit split selection to include the held-out evaluation set. Supply `--exporter` if the benchmark CLI was built outside the default target directory.

```sh
python - <<'PY'
import json
from pathlib import Path

def untimed(path):
    report = json.loads(Path(path).read_text())
    report.pop("aggregate_ticks_per_second")
    for policies in report["results"].values():
        for policy in policies.values():
            policy.pop("step_seconds")
            policy.pop("ticks_per_second")
    return report

assert untimed("artifacts/m6a1-baselines.json") == untimed("artifacts/m6a1-baselines-repeat.json")
PY
```

Setup and plain verification passed with 24 Rust correctness tests. Horizon verification passed 59 correctness tests and skipped three legacy opt-in throughput tests. Python verification passed six Python tests and one Rust test that induced a Horizon tick error inside a batch. Early Python verification exposed a status-byte decoding bug and two issues in the fault test's type and error assertion. These were corrected before the final runs. Release builds succeeded with the linker's deprecated optimization warning.

The benchmark diff was empty against `8302559` and the manifest SHA-256 matched `98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c`. The reference checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. All six files passed `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` against the original baseline's resource hashes.
