# M3 parkour physics validation

The environment regression suite is at `eefce597c75ff392d629d96165f9ceca8518dd38` and `6b18d4bdc877c5ede86d11087ec930c1ebc5416a`, based on the M2b implementation `589cfa750d70d9c0b23e18fd6165c6a670e64345`. M2b acceptance was recorded in `e0e1e74d066b20d699247b29eb7c3993f235985a`. The suite uses the controlled tick from Horizon `41f822b659789780f58d32c63ddfb6887ea1b8bf`. The original Horizon checkout was clean at that revision before and after the runs.

## Lifecycle and native physics

| Scenario | Result |
| --- | --- |
| Walk, sprint and jump across the original two-platform gap | Takeoff at tick 9. Grounded on goal cobblestone at tick 20, reward +1. |
| Sprint across the same gap without jumping | Airborne below Y = 60 at tick 21, failure and reward −1. |
| Narrow the goal to its first row | Airborne over the goal. Lands on the adjacent non-goal row at tick 20 and truncates with reward 0. |
| Drop onto the flat fixture's goal and its boundaries | A landing at the minimum X or Z counts. At the exclusive maxima and with only foot overlap outside the rectangle, contact does not count. Landing on the adjacent non-goal block, spawning at rest on the goal, and walking onto it stay running. |
| Jump from rest, turn and steer in air, then hold jump | Takeoff without horizontal motion, air steering toward +X, and more than 30 landings before truncation at tick 512. |
| Jump under a ceiling and sprint into a wall | Vertical collision without ground contact on takeoff. Horizontal collision and position limited by the wall. The flat fixture variant adds three stone blocks. |
| Sneak backwards toward the platform edge | Crouched, grounded, and held at the edge with the feet center beyond the platform. |
| Episode limits and finished steps | The exact limit truncates with reward 0 unless success or failure occurs on that tick. Rejected steps after every finished outcome return `EpisodeFinished` without a reward or changes to the compared state. Reset restores tick 0 and permits stepping again. |

The differential tests run five scripts for 20, 21, 48, 48 and 512 ticks. A separately constructed native player takes one direct controlled tick for each adapter step. The paths share the course-to-world loader. A separate test reads back the four fixture layouts and checks the two-platform gap is air. The native player clock advances once per environment tick. The tests compare all observation fields, outcome, reward, ground and support, all four native collision flags, jump and sprint history and timers, crouch and pose, input vectors, fall distance, health, clocks and RNG state. Native floating-point fields in the captured movement state are compared by bits. Observation and result equality use exact value comparisons. The wall stop coordinate and the existing reference tick-63 position use `1e-9` blocks of tolerance. The production goal height check uses its existing `1e-6` tolerance.

The 649 direct tick comparisons matched. Each script replayed 32 times from reset, for 160 resets and 20,768 replayed ticks without a divergence. Failures identify the scenario and first mismatching tick and, for replays, the reset number. A separate test consumes the RNG before reset and checks both the restored seed-42 state and the next two Gaussian outputs, including the cached second draw. This verifies repeatability on the same build and bundle. No environment correctness bug was reproduced, so the milestone adds regression coverage and documents the existing finished-step contract.

## Vanilla evidence

The registered-world edge-backoff harness passed against both checksum-verified Minecraft Java 26.3 JARs. It matched 27,109,699 output lines per side across 42,083 fixtures, including stone support, ledge backoff under crouch conditions, chunk edges and diagonal motion. This checks vanilla `Player.maybeBackOffFromEdge` and its resident block collision queries against the corresponding Horizon composition. The oracle supplies entity and border context. The report's Rust output SHA-256 is `867e26dc548afc0e892725e62091517032f18e9de6cf9b796a44e37c32464f7c`.

The client sprint scene harness exited 1 on an exact comparison mismatch. Comparing the complete traces found 989 of 1,036 fixtures and 424,489 of 424,684 output lines matched. The matched cases include all 12 walking and sprint start, stop and double-tap scripts, all 12 zero-yaw open sprint-jump cases and all 12 zero-yaw sprint-jump cases with a low stone ceiling. This is scoped vanilla evidence for those sequences, including takeoffs and landings.

The first mismatch was fixture 842, controlled tick 13, output line 321898. A forward sprint from `(12.5, 4, 0)` hit the stone block at `(12, 4, 3)`. Position, velocity and the other collision flags matched. Horizon reported a minor collision and the vanilla oracle reported false. The oracle runs the vanilla `LocalPlayer` input prefix but moves a `ServerPlayer` actor. The pinned JAR's `javap -p -c` output shows that the server actor inherits `Entity.isHorizontalCollisionMinor`, which returns false, while `LocalPlayer` overrides it. Horizon runs the local-player minor collision rule. The vanilla oracle dropped sprint on tick 14 while Horizon stayed sprinting. The stone-wall fixture's position and velocity matched throughout.

Across the other open and ceiling sprint-jump cases with mismatches, positions matched and the largest absolute per-axis velocity difference was about `1.97e-18` blocks per tick. A slab case diverged after a minor-contact mismatch and reached a position difference of about `0.03925` blocks. Slabs are outside the course format. The remaining exact trace differences include sprint state, movement statistics and exhaustion. Vanilla parity for minor wall contact and post-contact sprinting remains unresolved for a full `LocalPlayer` movement oracle. The project regression pins Horizon's first minor wall contact and next-tick sprint state. A future upstream oracle could exercise `LocalPlayer`'s collision classification during movement to resolve the discrepancy.

Both harnesses used JDK 25.0.4.1 and an isolated source tree extracted with `git -C ../horizon archive 41f822b659789780f58d32c63ddfb6887ea1b8bf | tar -x -C "$scratch"`. In that tree, `.local/minecraft/26.3` used the launcher's pinned manifest, JARs and libraries, and `.local/horizon-client/26.3` pointed to the prepared bundle. The first sprint scene invocation stopped at a missing Linux native library in the Windows launcher cache. The rerun used a scratch library directory with the existing libraries and the missing Linux libraries fetched and SHA-1 checked against the manifest. Commands from the scratch tree were

```sh
export CARGO_TARGET_DIR="$PWD/target"
python3 tools/test_world_edge_backoff_parity.py
python3 tools/test_native_scene_motion.py --sprint-input --no-default-features
```

The vanilla checks run Horizon's probes independently of this environment. The gap routes, goal rules, episode outcomes, rewards, and deterministic resets are tested against Horizon or the environment contract.

## Project verification

Run from the project root on Linux/WSL with Rust 1.99.1 and the Zig 0.14.1 C compiler wrapper. These runs used the prepared 26.3 launcher bundle from the baseline with display variables unset. All six baseline resource hashes matched.

```sh
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
unset DISPLAY WAYLAND_DISPLAY
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --lib environment::tests::validation -- --nocapture
cargo test --locked --features horizon --lib environment::tests::validation::wall_ceiling_and_sneak_edge_match_native -- --exact --nocapture
cargo test --locked --features horizon --test horizon_movement --test parkour_environment -- --nocapture
taskset -c 0 ./scripts/benchmark.sh 1 1
git diff --exit-code 589cfa750d70d9c0b23e18fd6165c6a670e64345 -- src/environment.rs tests/horizon_movement.rs
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short
```

Setup passed. Plain verification passed 18 course and fixture tests and the tooling failure checks. Horizon verification passed 34 correctness tests and ignored the opt-in release throughput benchmark. The focused commands passed three differential tests and 11 integration tests, respectively. The existing baseline executable passed its 64-tick movement and replay smoke checks. Its build provenance remains unverified.

The following test exited 101 with a diagnostic on each of three runs. With `HORIZON_RESOURCES` unset, it requested the prepared bundle. With the variable pointing to temporary directories symlinking all top-level bundle entries except `movement-properties.nbt` or `cached-collision.nbt`, it reported the missing movement table or the collision load failure, respectively.

```sh
cargo test --locked --features horizon --lib environment::tests::validation::gap_walk_sprint_jump_and_fall_match_native -- --exact
```

## Remaining scope and risks

- Course format v1 supports static stone and cobblestone with air between blocks. Fluids, partial and moving blocks, climbables, other entities, vehicles and live world updates are outside this environment's physics domain.
- Reachability evidence covers the scripted gap route and the flat test scenarios. Diagonal-jump and platform-sequence fixture placement was verified separately. More complex ledge contacts, block heights, headings and routes remain untested.
- Lethal landings, non-finite native state and partially failed native ticks were not induced. The fall test exercises the configured height cutoff. Determinism across different builds, platforms and freshly prepared bundles remains unverified.
