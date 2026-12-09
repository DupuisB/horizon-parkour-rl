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

## V2 hard parkour

V2 uses the same Course v1 format with a separate batch command. It requires repeated coverage of hard gaps, three-block ceiling gaps, and aligned Neo lengths. Dense courses have a certified hard gap or obstacle in each third. The generator extends a native witness from its actual landing state, including incoming velocity, yaw and jump cooldown. Three-gap `2bc` publication requires a roof extending across both sides of the takeoff and back over the late runway, plus native alternate-control checks. A continuous level walking surface invalidates a published jump. The 12-course showcase includes a long course with an interior flat double Neo and two sparse courses. [V2 preview directory](../research/previews/diverse_v2) · [Action v7 measurements](PARKOUR_MECHANICS.md#v2-sprint-and-aligned-wrap-trials)

```powershell
.\.venv\Scripts\python.exe research/run.py diverse_parkour_v2 generate --seed 70119 --count 48 --workers 8 --out artifacts/diverse-generator/batch-v2-reviewed
.\.venv\Scripts\python.exe research/run.py diverse_parkour_v2 verify --workers 6 --out artifacts/diverse-generator/batch-v2-reviewed
.\.venv\Scripts\python.exe research/run.py diverse_parkour_v2 preview --out artifacts/diverse-generator/batch-v2-reviewed --preview-root research/previews/diverse_v2
```

Sparse courses omit one or two pads from the serialized `route.targets`. The native witness must land on each hidden pad in order, and the shortcut oracle must certify that removing each pad leaves an elevation between successive landmarks with no exposed block top. The proof includes every exposed top in the course, even outside the intended path. A standing player can gain at most one integer support level per jump with the tested full-block Action v7 setup.

Copy any showcase JSON directly into `artifacts/courses/_imports/`. The previews contain the blocks, spawn, targets and goal needed to play. The aligned triple in the V2 showcase drops two blocks. Its level and one-block-drop forms remain unproven.
