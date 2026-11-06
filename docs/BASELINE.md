# Reference baseline

Evidence inspected in the sibling `horizon-rl-baseline` directory: `README.md`, `src/main.rs`, `Cargo.toml`, `Cargo.lock`, `baseline-{1,2}.txt`, `baseline-time-{1,2}.txt`, `allocations.txt`, `hardware.txt`, `toolchain.txt`, `resource-hashes.txt`, and `profile-notes.txt`. The files remain there; they are not copied or committed here. Their continued availability is external to this repository.

Horizon commit: `41f822b659789780f58d32c63ddfb6887ea1b8bf`. On Intel Core Ultra 7 255H under WSL2, Rust 1.99.1, Zig 0.14.1, release opt-level 3, thin LTO, one codegen unit, default mimalloc, audio/controllers disabled, no configured target-cpu=native, pinned to CPU 0. Prepared 26.3 resources were read from the user's Windows launcher installation; initialization depends on filesystem cache and storage.

The harness calls the full controlled tick headlessly on a 7×32 stone platform. Each 64-tick episode resets the player and RNG; actions walk, sprint and jump. Validation observed four jumps, ground contacts, repeatable selected final state and two sequentially interleaved states. It is not a gap-jumping, multi-threaded or end-to-end RL benchmark.

Two processes, five samples each, 320,000 ticks per sample: 3.2 million steps in 13.086296 measured seconds, approximately 244,531 ticks/s and 4.09 µs/tick; range 207,420–267,884 ticks/s. Tick timing excludes reset. Peak RSS was approximately 168 MiB; 1,000 initial player clones increased RSS by roughly 5.6 MiB, not a full environment estimate. A separately instrumented run recorded 6.59 allocation/reallocation requests and 1,996 requested bytes per tick, not retained bytes. Profiled collision scan iterator bodies were 29.62% of sampled user-CPU self time; this is not a complete physics-versus-other split.

Original commands, from the baseline README (use its complete environment setup):

```sh
cargo build --release --locked --manifest-path ../horizon-rl-baseline/Cargo.toml
/usr/bin/time -v taskset -c 0 ../horizon-rl-baseline/horizon-rl-benchmark "$RESOURCE_DIR" 5000 5
cargo build --release --locked --manifest-path ../horizon-rl-baseline/Cargo.toml --features alloc-count
```

Those original build commands write to the benchmark's target directory and are recorded as evidence, not instructions to modify the read-only reference. This project's `scripts/benchmark.sh` runs its already-built binary only, using `HORIZON_RESOURCES`; binary provenance is not independently verified. See the sibling README for the original complete commands, paths and raw reports. Prepared resources and the benchmark executable are external and may be unavailable on another machine. No benchmark is run by correctness verification.
