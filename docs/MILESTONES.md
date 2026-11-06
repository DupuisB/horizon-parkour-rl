# Milestones

Status: M0 is ready for review only after its checks and initial commit; acceptance requires user approval. M1–M7 are not started. Later commands are targets to implement, not existing commands.

## M0 — Reproducible project foundation
Objective: independent, reviewable workspace with reference evidence. Dependencies: Rust and Git; Horizon and benchmark are read-only references. Scope/deliverables: repository, documentation, setup, verification, benchmark wrapper and initial commit. Non-goals: course or simulator implementation. Acceptance: clean independent Git repo, all specified documents and roadmap, exact reference and dependency limitations documented, setup and verification pass or external blocker explicitly reported, benchmark evidence cited, commit created. Verification: `./scripts/setup.sh` and `./scripts/verify.sh`; inspect `git status`, commit and original checkout status. Evidence: command output, commit ID and limitations; user approval remains pending.

## M1 — Course representation
Objective: minimal deterministic serializable course. Depends on M0. Scope/deliverables: validated block/course representation, documented format and fixtures. Non-goals: procedural generation or simulation. Acceptance: identical inputs round-trip deterministically; invalid inputs fail clearly; fixtures are portable. Verification to implement: serialization, validation and determinism tests under `scripts/verify.sh`. Evidence: test output and format examples.

## M2 — Single-agent environment
Objective: one player and course via Horizon controlled tick. Depends on M1 and pinned dependency integration. Deliverables: explicit reset/step, action and observation interfaces, resource setup. Non-goals: physics rewrite, batching or training. Acceptance: controlled trajectory advances and complete reset repeats it. Verification to implement: headless integration and reset tests. Evidence: resource provenance, commands and state traces.

## M3 — Correctness and physics validation
Objective: validate tick and collision behavior. Depends on M2. Deliverables: deterministic replay and comparison cases against reference Horizon. Non-goals: exhaustive vanilla proof. Acceptance: agreed scenarios and tolerances pass, limitations recorded. Verification to implement: differential trajectory and collision tests. Evidence: inputs, per-tick comparison and reference commit.

## M4 — Independent environments
Objective: independently resettable environments stepped sequentially. Depends on M3. Deliverables: multi-environment lifecycle and isolation checks. Non-goals: parallel optimization. Acceptance: reset or actions in one environment do not change another's trajectory. Verification to implement: interleaving and RNG isolation tests. Evidence: reproducible traces and test output.

## M5 — Procedural parkour generation
Objective: generate reproducible courses. Depends on M1 and M3. Deliverables: seed and difficulty controls, validity checks. Non-goals: optimal course difficulty or training curriculum. Acceptance: same seed/config yields same valid course; failure cases are explicit. Verification to implement: seeded fixtures and validation tests. Evidence: seeds, configurations and results.

## M6 — Reinforcement learning integration
Objective: connect the environment to an initial training experiment. Depends on M4 and M5. Deliverables: Python interface, observations, actions and rewards. Non-goals: choosing an extensive training architecture in advance. Acceptance: a reproducible small experiment runs with documented interfaces. Verification to implement: binding contract and experiment smoke tests. Evidence: commands, configuration and outputs.

## M7 — Horizon visualization and replay
Objective: reconstruct and inspect courses and trajectories. Depends on M2 and M3; use generated courses when M5 is available. Deliverables: replay representation and Horizon visualization path. Non-goals: full featured editor. Acceptance: a recorded trajectory can be reconstructed and compared to its source trace. Verification to implement: replay round-trip and visual integration checks. Evidence: recording, reconstruction steps and comparison.
