# Specification

## Long-term objectives

Build a headless, accelerated parkour environment using Horizon-compatible movement and collisions, deterministic reset, procedural courses, independent environments, batched actions and observations, trajectory recording, Horizon visualization, and eventually Python/PyTorch integration. Validate trajectories against the pinned Horizon reference.

## Initial MVP

Represent a small static course deterministically; run one player through Horizon's existing controlled tick; expose reset and step with explicit state, actions and observations; compare deterministic trajectories against the reference. The course domain, supported mechanics and correctness tolerances must be specified as work proceeds.

## Non-goals for M0

No course implementation, physics implementation or extraction, training system, Python interface, reward design, generator, replay viewer or live server. Do not commit Minecraft assets or player data.

## Open decisions

Horizon acquisition and API boundary; block and course format; resource provisioning; action and observation schema; deterministic scope and tolerance; reset ownership and RNG; Python binding and batching strategy; replay format and visualization path. Resolve these in the relevant milestone rather than prescribing an RL algorithm now.
