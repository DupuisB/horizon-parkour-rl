# Diverse generator experiments

Every comparison used seed `70119`. The full comparisons requested 140 slots. A published course passed native Course v1 loading, continuous ordered landings, the shortcut screen, and all assigned obstacle checks. Publication metrics count certified obstacles. Candidate rejection counts include every rejected attempt before a slot published or exhausted its budget.

| Experiment | Published | Rejected candidate attempts | Decision |
| --- | ---: | --- | --- |
| Initial smoke | 11/12 | 4 shortcut, 1 replay | Increase nonconsecutive separation. |
| Spacing smoke | 12/12 | 0 | Keep the geometric prefilter and run the full batch. |
| Initial full batch | 137/140 | 25 shortcut, 21 search, 2 replay | Replace repeatable opening skips with a two-rise sequence. |
| Two-rise rhythm replacements | 140/140 | 20 search, 2 replay | Keep the geometry. The independent review found another shortcut missed by the first oracle. |
| Expanded native shortcut screen, rising stop and wide blind screen | 140/140 | 1 shortcut, 21 search, 2 replay | Keep the stronger screen and replacement recipes. |
| Interior preview smoke | 12/12 | 0 | Keep the required interior mechanic in selected long preview slots. |
| Explicit gap/elevation quotas | 138/140 | 1 shortcut, 42 search, 1 replay | Keep the quotas. Move the short `−3` drops with gaps `0` and `1` to drills. |
| Short `−3` drop drills | 140/140 | 1 shortcut, 26 search, 1 replay | Keep. All 44 measured gap/elevation cells appear, and the other 138 course digests match the prior run. |

## Coded sample of 27 rejected attempts

The first full batch provides the attempt number, recipe, quota slot, and rejection detail in `artifacts/diverse-generator/batch-v1/summary.json`. These categories group its first 27 diagnostics by the observed failure. A bounded search miss leaves the layout unproven.

| Count | Recipes or slots | Observed failure |
| ---: | --- | --- |
| 10 | Smart turn, slots 27 and 106 | The opening pad could reach the second landing directly across the inside of the turn. |
| 9 | Level diagonal chain, slots 31 and 46 | A single long diagonal could bypass the middle `1×1` contact. |
| 2 | Corridor continuation and adjacent `+1` opening, slots 19 and 97 | Native replay did not produce exactly one launch and the intended ordered contact per jump. |
| 3 | Offset triple drop, double drop, and `3bc` Neo, slots 62, 68, and 74 | The search exhausted the available continuation layouts after jumps 6, 6, and 9. |
| 3 | Two-block drop, `2bc` beam, and `3bc` tunnel, slots 43, 54, and 102 | The search exhausted its next-jump layouts at jumps 2, 2, and 5. |

The read-only reviewer inspected the oracle, diffs, native traces, and raw batch JSON. The reviewer reproduced sole first landing on the final support in the obsolete fast-to-stop slots 33 and 136. The narrower screen missed the edge contact, while expanded control search detected it at tick 26. The oracle now checks all later runway cells and adds native walk-off trials for lower landings. The original assertions still run, plus the edge-contact regression. The fast-to-stop replacement goes up one block on the second jump, which preserves braking on the middle pad and eliminates the reproduced direct contact. [Shortcut oracle](../research/scripts/parkour_course_oracle.py) · [Oracle regressions](../tests/ppo/test_parkour_course_oracle.py)

The reviewer also identified congruent geometry for the original blind landing and diagonal Neo. The blind replacement uses a three-column screen. Tested roof witness frames changed with the roof removed. The reviewer found alternate timings that pass below the roof without contact. The flanking-wall and backstop effects apply to lateral movement and post-landing recovery, respectively. Some direct completion traces are unchanged by removal. The reviewer sent these findings before its tool session ended.

The earlier full batch had 19 long courses with an interior obstacle, and none of its six long preview courses contained one. The same-seed smoke added a second corridor on jump five and a takeoff overhang on jump three of the stacked course. Selected long preview slots now require an interior obstacle before publication.

## Certified batch

The published batch has 59 one- or two-jump drills and 81 six- to twelve-jump courses. It contains 793 ordered jumps. All 81 evaluated modifiers passed their published course's obstacle checks. Sixty-six courses have at least one obstacle and 17 long courses have an interior obstacle. There were 91 targeted shortcut trials on published geometry. Of the 140 slots, 125 published on the first attempt and the remaining 15 published after retry.

| Axis | Required buckets present | Observed buckets | Courses representing the axis |
| --- | ---: | ---: | ---: |
| Gap and elevation | 7/7 | 21 | 140/140 |
| Pad and momentum | 9/9 | 10 | 140/140 |
| Ceilings | 8/8 | 8 | 29/140 |
| Neos | 8/8 | 9 | 20/140 |
| Walls and openings | 6/6 | 7 | 24/140 |
| Turns and rhythm | 8/8 | 8 | 90/140 |
| Clutter and palette | 2/2 | 2 | 140/140 |

The 44-file preview has 38 drills and six long courses, three with an interior obstacle. Every preview file matched the certified batch manifest digest. [Preview directory](../research/previews/diverse_v1)

Alternate native witnesses for the straight, diagonal, and zigzag `1×1` previews hold forward and sprint continuously from the middle contact through the second takeoff. The zigzag witness begins its next turn before landing. The diagonal and zigzag witnesses hold sprint from first takeoff through second takeoff. The straight witness releases sprint during the first flight and reapplies it for the next takeoff. All three alternate traces passed the same ordered-contact and shortcut checks on the exported preview bytes. [Sprint-chain witnesses](../research/data/parkour_sprint_preview_witnesses_v1.json)

The final measurement rerun counted unique Action v7 sequences before assigning ease. It reclassified the single reverse Neo from easy to tight. All 118 Phase 0 witness action sequences and all 12 follow-up rows matched the earlier measurements.

## Commands and exit codes

Run from the repository root. Each `research/run.py` and `-m unittest` invocation below uses `.\.venv\Scripts\python.exe`.

| Command | Exit code |
| --- | ---: |
| `powershell.exe -NoProfile -File .\scripts\setup-windows.ps1` | 0 |
| `powershell.exe -NoProfile -File .\scripts\verify-windows.ps1` | 0 |
| `research/run.py parkour_feasibility --workers 3` | 0 |
| `research/run.py parkour_feasibility --replay` | 0 |
| `research/run.py parkour_feasibility --rhythm-followup --workers 3 --out research/data/parkour_feasibility_rhythm_v1.json` | 0 |
| `research/run.py parkour_feasibility --rhythm-followup --replay --out research/data/parkour_feasibility_rhythm_v1.json` | 0 |
| `research/run.py parkour_feasibility --publication-followup --workers 3 --out research/data/parkour_feasibility_publication_v1.json` | 0 |
| `research/run.py parkour_feasibility --publication-followup --replay --out research/data/parkour_feasibility_publication_v1.json` | 0 |
| `research/run.py parkour_feasibility --workers 3 --out artifacts/diverse-generator/probe-deduplicated.json` | 0 |
| `-m unittest discover -s tests/ppo -p test_parkour_course_oracle.py -v` | 0 |
| `-m unittest discover -s tests/ppo -p test_diverse_parkour_generator.py -v` | 0 |
| `research/run.py diverse_parkour generate --fast --count 12 --workers 3 --out artifacts/diverse-generator/smoke-v1` | 1 |
| `research/run.py diverse_parkour generate --fast --count 12 --workers 3 --out artifacts/diverse-generator/smoke-spacing` | 0 |
| `research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch-v1` | 1 |
| `research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch-tiered` | 0 |
| `research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch-reviewed` | 0 |
| `research/run.py diverse_parkour verify --out artifacts/diverse-generator/batch-reviewed` | 0 |
| `research/run.py diverse_parkour generate --fast --count 12 --workers 3 --out artifacts/diverse-generator/smoke-interior` | 0 |
| `research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch-final` | 1 |
| `research/run.py diverse_parkour generate --seed 70119 --count 140 --workers 4 --out artifacts/diverse-generator/batch-v1-certified` | 0 |
| `research/run.py diverse_parkour verify --workers 4 --out artifacts/diverse-generator/batch-v1-certified` | 0 |
| `research/run.py diverse_parkour preview --out artifacts/diverse-generator/batch-v1-certified --preview-root research/previews/diverse_v1` | 0 |

Two early feasibility reruns exited 1. One specimen put a block over its goal, and a later search sweep promoted key inputs to floats. Both defects were corrected before the committed feasibility replay. The final Windows run passed 168 Python PPO tests and 69 native Studio tests. Its `parkour_` filter excluded four native tests. The optional `-Graphics` run and release throughput benchmark were outside this acceptance run. Manual Studio inspection is the next gate before any adaptive PPO or prioritized level replay experiment.
