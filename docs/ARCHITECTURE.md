# Proposed architecture

**Existing reference.** Horizon's `MotionWorld::controlled_simulation_tick` combines player input, movement and collision with other systems. The separate baseline invokes it directly using a mutable scene and prepared 26.3 resources.

**Implemented in M1**. The Rust `course` module describes static geometry independently of rendering and simulation and provides validated JSON I/O. See the [course format](COURSE_FORMAT.md).

**Implemented in M2a.** The feature-gated movement test links pinned Horizon crates and uses the same public tick and resource loaders as the baseline. It steps one player on an in-memory stone platform and inspects player state after each tick. See the [integration guide](HORIZON_INTEGRATION.md).

**Proposed environment**. The environment owns the player state and the mutable world and RNG state needed by the controlled tick. Reset restores all relevant state. A small step interface accepts an action and produces an observation plus status. The action and observation schemas and simulation mechanics remain open.

Initially each environment is independent and stepped sequentially. Later work may share immutable geometry after proving ownership and isolation. Replay records course identity, initial state, actions and version information sufficient for verification; a future Horizon visualization reconstructs courses and trajectories. Python/PyTorch integration is a later boundary, not part of the current workspace.

Horizon currently binds the tick to a concrete mutable world and resource tables. Its client library brings rendering and network dependencies at build time even when no renderer or server runs. No standalone physics crate is currently assumed. See [decisions](DECISIONS.md) for acquisition and pinning.
