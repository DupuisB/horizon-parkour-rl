# Diverse full-block course generator

The generator writes standalone Course v1 JSON and a separate witness manifest. It uses measured takeoff shapes and obstacle groups from the feasibility tables. A seed selects geometry, orientation, course elevation, and palette. No policy or PPO run is required to generate or replay a batch. [Measured mechanics](PARKOUR_MECHANICS.md) · [Course v1 format](COURSE_FORMAT.md)

```powershell
.\.venv\Scripts\python.exe research/run.py diverse_parkour generate --fast --out artifacts/diverse-generator/smoke
.\.venv\Scripts\python.exe research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch
.\.venv\Scripts\python.exe research/run.py diverse_parkour verify --out artifacts/diverse-generator/batch
.\.venv\Scripts\python.exe research/run.py diverse_parkour preview --out artifacts/diverse-generator/batch --preview-root artifacts/diverse-generator/preview
```

Use a new directory for each `generate` or `preview` call. `--fast` runs the 12-slot smoke plan and reports its sampled coverage. A full batch uses named slots across the seven mechanics axes and both scales, with a quota for every witnessed gap/elevation pair. The manifest records each course digest, supporting pads, obstacle blocks, ordered contacts, and the continuous Action v7 sequence. `verify` starts each course from its serialized spawn, replays its witness, and recalculates its receipt and coverage.

## Composition and gates

- Short drills retain a one- or two-jump measured start. Long courses extend it with seeded headings, turn-aware level pads, elevations, and an optional measured obstacle group attached to a later jump. Heading is sampled continuously and mapped to integer cell displacements.
- Each obstacle group uses a measured relative layout and has one or two modifiers. Composition translates, rotates, or reflects the group. Native search then replays the existing prefix and finds the next landing with the actual arrival state. A continuous final replay certifies the resulting course.
- Material is sampled independently per block. Distractors sit below reachable support levels. The oracle checks standing headroom, pad connectivity, every ordered native landing, and close nonconsecutive approaches to later pad cells. Shortcut detection uses bounded Action v7 search, including walk-offs to lower pads.
- Roof receipts record a native bonk at the specified roof. Alternate timings can avoid contact while still passing through the constrained lane. The corridor and doorway receipts require passage through their openings. Neo receipts require a blocked direct line and a wall-height pass around each row. Flanking and backstop walls use paired controls with the wall removed to verify lateral restriction or landing recovery.

## Parkour Studio preview

Open the [curated preview directory](../research/previews/diverse_v1) and choose a mechanic folder. Place the selected `.json` files directly in `artifacts/courses/_imports` and open Imports in Parkour Studio. The folders group courses for browsing before import. The training manifest and evaluation reports can stay outside the import directory.

Level `4×2`, `3×2+1`, `4×3−1`, tucked-under-ledge drops, S-curve and consecutive opposite-side Neos, level triple Neos, and `2bc` Neo stacks still lack qualifying evidence. The triple Neo in the preview uses an offset drop. The preview also includes a tile-aligned blind screen wider than the diagonal single Neo. [Base feasibility table](../research/data/parkour_feasibility_v1.json) · [Tiered rhythm trials](../research/data/parkour_feasibility_rhythm_v1.json) · [Review follow-up trials](../research/data/parkour_feasibility_publication_v1.json)
