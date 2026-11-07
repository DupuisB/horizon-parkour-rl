# M8c1 — Browse saved training snapshots in Horizon

The user accepted M8c1 against `6729540e7c2e9eb6ae0177f1019e967acbf0f4ac`
on the verification below. The graphical client indexed three experiments
and 76 snapshots, matched the six-jump training metrics to the durable
records, and replayed early, intermediate and completed attempts while
the player retained independent Creative movement.

The native Parkour AI mod browses saved runs in an integrated Creative
Overworld. Select an evaluation snapshot to play it with the M8b ghost
renderer. The browser reads a local index and the recorded M1 course and M7
trajectory. It keeps the archive's positions, yaw and native outcome.

## Build and open the six-jump experiment

Use the prepared Minecraft 26.3 resources and the Rust toolchain from
[M8a0](M8A0_NATIVE_MOD.md). Run these commands from the repository root.

```sh
export HORIZON_RESOURCES="$PWD/.local/m8a0/resources-26.3"
export PARKOUR_EXPERIMENT_DIR="$PWD/artifacts"
./scripts/setup.sh
python3 scripts/index-runs.py --root "$PARKOUR_EXPERIMENT_DIR" \
  --run six-jump-stopped=six-jump/run-20261107T053840.721748Z-oj27eiqq \
  --run six-jump-long=six-jump/run-20261107T053814.055286Z-fikxmlb3 \
  --run ceiling-two-jump=six-jump/run-20261107T055440.256349Z-uivkcwf3
./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-M8c1-Review --seed 42 --creative \
  --render-distance 4 --width 960 --height 640
```

`--run` takes the short ID you want in chat and a run directory relative to
`--root`. It can be repeated. The command atomically replaces
`parkour-runs.json` at the root with the requested set. Keep the index root
above the archive directories. `PARKOUR_EXPERIMENT_DIR` defaults to
`$PWD/artifacts`. The recorded evaluation IDs and archive directory IDs
are preserved in the [index used for verification](evidence/m8c1/parkour-runs.json).

In a fresh, disposable test world, enter the following commands. They
clear the occupied coordinates and place the eight blocks at the
archived positions. The two andesite ledges sit outside the replay
volume.

```text
/tp @s 10.5 99 10.5
/time set noon
/fill -7 54 -7 10 96 29 minecraft:air
/fill 6 63 -2 8 63 26 minecraft:polished_andesite
/fill -5 58 0 -3 58 7 minecraft:polished_andesite
/fill 0 63 0 0 63 1 minecraft:stone
/setblock 0 63 4 minecraft:stone
/setblock 0 63 8 minecraft:stone
/setblock 0 64 11 minecraft:stone
/setblock 3 64 14 minecraft:stone
/setblock 3 64 18 minecraft:stone
/setblock 3 64 23 minecraft:stone
/tp @s 6.5 64 8.5 74.744881 24.682490
```

Use chat to browse. Page numbers start at 1. Wait for the index-ready
message after refreshing. The first `list` also starts a refresh if the
index has yet to load.

```text
/parkour runs refresh
/parkour runs list
/parkour runs show six-jump-stopped
/parkour runs snapshots six-jump-stopped
/parkour runs snapshots six-jump-stopped 3
/parkour runs report six-jump-stopped
```

`show` gives run status, course, elapsed time, environment ticks, furthest
recorded route progress and full-course completion counts from the latest
evaluation. The HUD gives the chosen run, snapshot, training step, native
outcome and replay cursor. Open the printed HTML report path in a browser
for reward and PPO curves.

```text
/tp @s -4.5 59 2.5 -71.492895 3.194966
/parkour runs play six-jump-stopped early
/parkour replay pause
/parkour replay step
/parkour replay reset
/parkour replay restart
/tp @s 6.5 64 13.5 69.670410 38.133697
/parkour runs play six-jump-stopped eval-000000131072-sampled-11
/tp @s 6.5 64 21.5 58.765484 -2.852854
/parkour runs play six-jump-stopped best
/parkour replay stop
```

Use the exact snapshot ID or an available `early`, `best`, `latest`
or `final` alias. Selection starts playback from tick 0 after the
course check. `reset` holds tick 0, `restart` plays from tick 0, and
`play` resumes or starts from tick 0 at the end of the trace. The
legacy [replay pair commands](M8B_NATIVE_REPLAY.md) and
[course export commands](M8A_COURSE_AUTHORING.md) remain available.

## Archive formats and index v1

| Data | Overnight archive | Earlier PPO examples inspected |
| --- | --- | --- |
| Experiment, course and configuration | Timestamped `run-*` directory, `course.json`, `config.json` (schema 1, seed, PPO, reward and evaluation settings), `provenance.json` (course SHA-256 and Horizon pin). Early runs derive the course ID from the M1 file. | M6a2 uses its output folder, `config.json` and `provenance.json` with course split IDs and seeds. M6b4 includes per-course evaluation IDs and corresponding M1 files for selected attempts. |
| Start, elapsed time and ticks | UTC timestamp in the directory ID. The atomically written `state.json` records elapsed seconds, native environment ticks, optimized ticks, current status and high-water progress. `worker.lock` distinguishes a live run from an interrupted one. | M6a2 records the step and per-window elapsed time in numbered metrics JSON. M6a6 has `wall-time.json`. M6b4 records segment duration, additional native ticks and cumulative model step in `training/training.json`. |
| Reward, completion and progress | `training-updates.jsonl`, `training-episodes.jsonl`, `evaluations.jsonl` and `evaluation-episodes.jsonl`. Completed evaluations include counts for greedy and sampled full-course attempts and a representative replay ID. | Numbered M6a2 metrics and evaluation JSON. M6a6 archives a learning-curve CSV/SVG and evaluation summaries. M6b4 archives training windows, evaluation episodes and protocols. Metrics covering multiple geometries have their own evaluation denominators. |
| Checkpoints and trajectories | `checkpoints.jsonl` identifies saved ZIPs, hashes and ticks. The state records best and latest checkpoint references. `replays.jsonl` links saved attempt IDs and roles to uncompressed M7 JSON. | M6a2 and M6a6 use numbered ZIPs with metric-side checksums. Some traces are standalone M7 JSON, others are collections compressed with gzip. M6b4 pairs selected uncompressed episodes with their M1 courses. |
| Reports | Standalone `report.html` if generated. | Earlier evidence uses Markdown, plots and JSON/CSV summaries. |

The offline adapter joins the overnight heartbeat, completed evaluations,
checkpoint journal and replay journal. It uses one archived representative
attempt per evaluation. It verifies the checkpoint SHA-256 and the trace's
course ID, terminal outcome, completeness and look data before publishing
a snapshot. A partial JSONL tail is ignored. Rows past the captured
heartbeat's tick counts become eligible on a later rebuild. Run-level
completion counts and high-water progress come from their archived sources.
The three-run index is 45,995 bytes and references the original files.

The v1 JSON has a `version` and a `runs` array. Each entry has an
operator-selected `id`, its original `archive_id`, `course_id`,
`course` artifact reference, `status`, `env_ticks`, `elapsed_seconds`,
`best_progress`, optional seed, UTC start time, config/report/metric
paths, best/latest checkpoint paths, `latest_evaluation` and
`snapshots`. `latest_evaluation` carries the evaluation's
`training_ticks` and optional `sampled` and `greedy` pairs of
`successes` and `episodes`. A snapshot has its `id`, `training_ticks`,
native `outcome`, `progress`, `trajectory` artifact reference,
optional `checkpoint` and `tags`. Missing statistics appear as
`unavailable` in chat. Progress fractions use the range 0 through 1.

Both artifact references contain a relative `path` and lower-case
`sha256`. The course SHA-256 covers the exact M1 file, including
absolute geometry, spawn and goal. Reformatting the course changes this
fingerprint. Playback independently checks the authoritative world's
loaded blocks and air. The mod resolves nested paths beneath the open
configured directory, rejects links and non-regular files, and caps
index, course and trace reads at 4 MiB each. Refresh checks reference
availability on a worker. Selection verifies both content hashes and
runs the shared M7 validator on a worker before handing the replay to the
server. A missing or modified file cannot activate a ghost. An index
refresh failure leaves the previous catalog available.

A manually prepared v1 index can reference any compatible uncompressed
M7 recording, including the legacy traces without per-tick yaw. The
automatic adapter reads the overnight layout only. Compressed
multi-episode archives and checkpoints without saved evaluations need a
separate offline export before they can appear as playable snapshots.
The verified six-jump archives already have compatible traces. A browser
refresh reads the published index, so refresh active external runs by
rerunning the offline indexer first. The interrupted six-jump run has
no saved HTML report or final snapshot.

## Graphical verification

Used authenticated Xvfb on `127.0.0.1:95` with Mesa Lavapipe, a 960 × 640
window, and the staged Horizon client at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`. Start the display and
client from the repository root with the same resources and index
environment as the build.

```sh
export DISPLAY=127.0.0.1:95 WGPU_BACKEND=vulkan
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
export XDG_RUNTIME_DIR="$PWD/.local/m8a0/xvfb-runtime"
export XAUTHORITY="$XDG_RUNTIME_DIR/m8c1.xauth"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8c1/courses"
export HORIZON_TELEMETRY_URL=off HORIZON_NO_DISCORD=1
unset WAYLAND_DISPLAY
install -d -m 700 "$XDG_RUNTIME_DIR" "$PARKOUR_EXPORT_DIR"
touch "$XAUTHORITY"
chmod 600 "$XAUTHORITY"
xauth -f "$XAUTHORITY" add "$DISPLAY" MIT-MAGIC-COOKIE-1 "$(mcookie)"
Xvfb :95 -screen 0 1024x768x24 -nolisten unix -nolisten local -listen tcp -auth "$XAUTHORITY" &
display_pid=$!
trap 'kill "$display_pid"; wait "$display_pid" 2>/dev/null || :; unlink "$XAUTHORITY"' EXIT
for _ in {1..30}; do
  if xprop -root >/dev/null 2>&1; then break; fi
  sleep 0.2
done
xprop -root
./scripts/native-client.sh launch --world Parkour-M8c1-Review --seed 42 --creative \
  --render-distance 4 --width 960 --height 640 --control-socket "$XDG_RUNTIME_DIR/m8c1.sock"
```

With the client running in a fresh test world, run the graphical
harness from a second terminal with the same display environment.
Choose a fresh `PARKOUR_EXPORT_DIR` for each check because M8a saves
exclusively.

```sh
python3 tests/graphics/m8c1.py "$XDG_RUNTIME_DIR/m8c1.sock" \
  "$PARKOUR_EXPERIMENT_DIR" artifacts/m8c1/graphics
```

The stopped run listed 14 snapshots and showed a duration of 5m 52.3s,
1,690,504 environment ticks and 100% best route progress. Its latest
evaluation at 1,689,600 optimized ticks recorded 15/15 sampled and 1/1
greedy completions. The 904-tick difference was the discarded partial
rollout. The harness compared the displayed values against the archived
heartbeat and evaluation.

| Snapshot | Training step | Archived progress | Observed terminal tick and outcome |
| --- | ---: | ---: | --- |
| Early sampled | 0 | 17.2% | 110, fell |
| Intermediate sampled | 131,072 | 55.0% | 61, fell |
| Best and final greedy | 1,689,600 | 100.0% | 74, success |

The harness checked exact recorded positions and yaw at the start and
end of each attempt and at selected paused ticks. It verified keyboard
movement of the real player during playback, pause, step, reset,
restart, stop, missing IDs, traversal rejection, the wrong course and
unexpected blocks in required air. M8a re-exported the same eight blocks,
spawn and goal in this client.

[Training history](evidence/m8c1/training-history.png),
[early ghost](evidence/m8c1/early-ghost.png),
[final ghost](evidence/m8c1/final-ghost.png),
[in-game transcript](evidence/m8c1/in-game-transcript.json).

## Automated verification

Verified on Fedora under WSL with Rust 1.99.1, Python 3.12.14 and the
prepared 26.3 resources. Used `RUST_TEST_THREADS=1` and
`CARGO_BUILD_JOBS=4`. This machine used the existing rustup installation
under `.local/m8a0/toolchain/`.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh`, `./scripts/verify.sh`, `./scripts/verify.sh --horizon` | Passed. 33 default and 69 Horizon tests. Three opt-in throughput tests were skipped. |
| `bash -n scripts/native-client.sh` and `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs` | Passed. |
| `./scripts/native-client.sh test` and `./scripts/native-client.sh build` | Passed. 11 native tests covered v1 parsing, ordering, statistics, identity, missing and modified files, traversal, legacy traces and the M8b cursor and geometry tests. The staged lockfile matched the original pin. |
| `python3 -m unittest discover -s tests/archive -v` | Five passed. Covered the durable heartbeat cutoff, completion counts, partial JSONL rows and missing, incompatible, or corrupt snapshots and checkpoints. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` and `cargo test --locked --features viewer --bin replay-viewer` | Passed, including eight standalone viewer tests. |
| `uv lock --check`, `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out artifacts/m8c1/wheels`, `./scripts/verify-python.sh` | Passed with the rebuilt wheel extracted to `artifacts/m8c1/python` on `PYTHONPATH` and Python's library directory on `LD_LIBRARY_PATH`. One native fault test and 13 Python tests passed. |
| [PPO regression discovery](M8B_NATIVE_REPLAY.md#verification) using the rebuilt wheel | 30 passed. The optimizer-training smoke test was excluded to honor the training constraint. |
| `./scripts/benchmark.sh 1 1`, `cargo build --locked --features horizon --bin parkour-benchmark`, `target/debug/parkour-benchmark check benchmark/m5b2-v1` | Passed. The existing baseline binary reproduced its 64-tick episode and isolation check. The frozen verifier checked 1,140 cases, 200 witnesses and their perturbation sample. The baseline binary's provenance was outside the check. |
| `git diff --exit-code b35d720 -- benchmark experiments fixtures`, before/after SHA-256 checks, tracked experiment `SHA256SUMS` checks and prepared resource hashes | Passed. The original Horizon checkout was clean at its pin. |

The integrity check recorded SHA-256 for 523 files before work began
and compared them afterward. It covered the local overnight and ceiling
smoke archives, tracked experiments and the frozen benchmark.

```sh
find artifacts/six-jump artifacts/ceiling-smoke.I3PvbU experiments benchmark \
  -type f -print0 | sort -z | xargs -0 sha256sum > artifacts/m8c1/archive-before.sha256
# After the checks
sha256sum -c artifacts/m8c1/archive-before.sha256
git diff --exit-code b35d720 -- benchmark experiments fixtures
git -C ../horizon rev-parse HEAD
git -C ../horizon status --porcelain=v1 --untracked-files=all
cmp ../horizon/Cargo.lock .local/m8a0/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.lock
for list in experiments/*/SHA256SUMS; do
  (cd "${list%/*}" && sha256sum -c SHA256SUMS)
done
(cd .local/m8a0/resources-26.3 && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
```

The first native test build caught a worker result type mismatch.
The first graphical harness run matched live playback and exposed a
signed-zero formatting assumption in its spawn assertion. The corrected
native build and graphical harness passed, including re-export.
