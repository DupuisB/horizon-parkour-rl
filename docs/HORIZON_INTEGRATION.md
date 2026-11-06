# Headless Horizon movement test

The `horizon_movement` test links `horizon-client-lib` with audio and controllers disabled, and uses `horizon-core` for `Vec3`. Both crates and the three upstream Cargo patches resolve from Horizon revision `41f822b659789780f58d32c63ddfb6887ea1b8bf`. Builds still compile the client library's rendering and networking dependencies. The test calls `Assets::load`, `collisions::load` and `MotionResources::load` to bind the prepared game tables. It initializes a `World` with four empty chunks and a stone floor, then creates `PlayerMotion` and steps it via `MotionWorld::controlled_simulation_tick` with `sprint::Keys` and an empty entity slice. These entry points are public at the pinned revision.

## Resources and commands

Point `HORIZON_RESOURCES` at the root of a prepared Minecraft Java Edition 26.3 bundle. For an existing Horizon launcher installation, look for the folder ending in `.local/horizon-client/26.3` that contains `horizon-resources.json`. Keep the bundle together so Horizon can resolve its prepared data. The loaders read these tables.

- Registry and block facts from `horizon-resources.json`, `facts.json`, `block-tags.json`, `block-behaviours.json` and `gameplay-facts.json`.
- Collision and movement data from `cached-collision.nbt`, `attributes.json`, `movement-properties.nbt` and `landing-definitions.json`.
- Player health and damage data from `player-float-ids.json`, `damage-catalog.json` and any prepared damage definitions and tags.

The test runs without a display, game server or audio device.

To prepare a fresh bundle, install Python 3.10+ and JDK 25, play Minecraft Java 26.3 once in the official launcher, and obtain that version's server jar using `downloads.server.url` in the launcher's `versions/26.3/26.3.json`. From this project root, prepare into a private local directory using a separate checkout of the pinned Horizon source. Substitute your absolute paths for `GAME_DIR` and `SERVER_JAR`.

```sh
GAME_DIR=/absolute/path/to/minecraft
SERVER_JAR=/absolute/path/to/server.jar
export HORIZON_RESOURCES="$PWD/.local/horizon-client/26.3"
git init .local/horizon-preparer
git -C .local/horizon-preparer fetch --depth=1 https://github.com/ludovic111/horizon.git 41f822b659789780f58d32c63ddfb6887ea1b8bf
git -C .local/horizon-preparer checkout --detach FETCH_HEAD
(
  cd .local/horizon-preparer
  cargo run --release --locked -p horizon-prepare -- --prepare \
    --minecraft-dir "$GAME_DIR" --server-jar "$SERVER_JAR" --output "$HORIZON_RESOURCES"
)
```

From this project root, with Rust 1.99.1, a native C toolchain and the resource path set, run

```sh
./scripts/setup.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --test horizon_movement -- --nocapture
```

Plain `./scripts/verify.sh` verifies the course and tooling. With `--horizon`, verification also runs the controlled movement, episode, isolation and batch tests. The tests fail if `HORIZON_RESOURCES` is unset or required game files are unavailable. The environment uses the same public resource loaders, chunk placement and controlled tick APIs. It names the collision registry type from the already-transitive `horizon-world` crate, pinned directly at the same revision. [Environment API](ENVIRONMENT.md).

## Reference comparison

The first 64 ticks use the [baseline](BASELINE.md) platform, world seed, spawn and keys. The test checks forward walking, 58 sprint ticks and four takeoffs on ticks 12, 26, 40 and 54. It compares the tick-63 position against `(0.5, 64.49520087700593, 19.449894318810372)` within `1e-9` per axis. The baseline counted the spawn's first ground contact as one of its four landings. The test counts that contact separately and releases the keys after tick 63 to observe the fourth jump land on stone. The trace reports position, velocity, grounded and sprinting flags, and the support block. It also checks that the world revision stays fixed. The loop calls the tick directly without real-time pacing. This comparison covers the static platform scenario.

The Linux/WSL verification used Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, and the baseline's existing launcher bundle. All six hashes in the baseline's `resource-hashes.txt` matched. Setup, both verification modes and the focused test passed. The focused test ran with display variables unset. Its observed tick-63 position matched the baseline exactly, and the four jumps landed at ticks 23, 37, 51 and 65, all at Y = 64. Running the same test with the resource variable unset or with `movement-properties.nbt` omitted produced the expected failures. Fresh resource preparation and other host platforms remain unverified.
