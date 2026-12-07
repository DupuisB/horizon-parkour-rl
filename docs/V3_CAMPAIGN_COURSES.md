# V3 training and development courses

The v3 corpus uses distinct seeded source templates and verifies a continuous Action v7 witness against Horizon at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. The generator publishes only routes that finish every ordered jump in the guided full-map, staged, and route-policy environments. Challenge annotations require native evidence of head contact, travel around a wall or post, or traversal of the annotated grounded cells before takeoff.

| Family | Training target | Development target | Geometry |
| --- | ---: | ---: | --- |
| Ordinary | 600 | 36 | 6–14 jumps with turns, elevation changes and varied runway lengths |
| Tight low ceiling | 300 | 16 | Two lintel jumps per route with varied roof edges and flanks |
| Wall wrap | 300 | 16 | Opening side walls, mid-course walls and paired walls that require opposite wraps |
| Left Neo | 300 | 16 | Four lateral and vertical arrival patterns, including a spawn entry |
| Right Neo | 300 | 16 | The same four arrival profiles for right wraps |
| Beam takeoff | 300 | 16 | Straight and offset one-block runways with overhead blocks |
| Connected strange | 300 | 16 | 6–12 jumps with three obstacles, including a turning connected pad |

The seed for each candidate uses the split namespace, family, source slot and candidate index. Each source slot keeps its identity across rotations and offsets. Left and right Neos at the same ordinal share a source group. Each split uses distinct recipes and source namespaces. Publication rejects overlap after normalizing geometry for translation, horizontal rotation, reflection and block palette. This check includes v2, the historical training configuration if present, and the overnight holdout. The v2 final and overnight holdout geometry hashes serve only as exclusions. The sealed generator has its own freeze-gated entry point.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses generate --split train --workers 4
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses generate --split dev --workers 3
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses verify --split train --workers 4
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses verify --split dev --workers 3
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_courses.py
```

Each split publishes its `manifest.jsonl` and geometry-only `suite.json` in `artifacts/v3-campaign/`. The manifest includes the exact native actions, route waypoints, proof of the challenge, and content hashes. To verify an immutable snapshot during generation, copy its manifest and pass `verify --manifest PATH`. A verification result identifies the checked rows and native extension by SHA-256. A full verification also checks the geometry suite against its manifest.

Each split has one coordinator and a pool of native search workers. Rerunning generation resumes from the published manifest. An exhausted slot records its next candidate in `missing.json` so a subsequent invocation can continue the search. To stop a running generator, create `stop.request` in its split directory. The coordinator stops submitting work and publishes completed witnesses before exit. Remove that marker before restarting.

The optional training supplement adds 128 ordinary templates and 80 per uncommon family. It turns routes by 90 degrees at selected landings, puts walls next to opening spawn lanes, and puts awnings above beam takeoff lips. Selected connected routes combine the turning pad with a Neo or beam. Generate and examine the supplement independently before adding its manifest to an imitation or PPO run.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses generate --split train --supplement --workers 2 --out artifacts/v3-campaign/augment
.\.venv\Scripts\python.exe research/run.py v3_campaign_courses verify --split train --workers 2 --out artifacts/v3-campaign/augment
```

The beam recovery collector starts from a published training witness and inserts a short lateral input near its beam lip. It keeps a branch when the player remains grounded, its feet lie 0.20–0.65 blocks from the beam centerline, and a native teacher completes the beam jump and the remaining route. The replay begins at the authored spawn. Imitation labels begin after the injected input ends. The verification command independently reconstructs the disturbance and replays the full recovered trajectory. A recovery keeps the geometry and source-template identity of its training course.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_beam_recovery collect --train artifacts/v3-campaign/train/manifest.jsonl --train artifacts/v3-campaign/augment/train/manifest.jsonl
.\.venv\Scripts\python.exe research/run.py v3_campaign_beam_recovery verify
```

The standalone curriculum crops one annotated obstacle from a primary or supplemental training course. An opening course has the obstacle followed by one ordinary jump. An interior course adds one ordinary lead-in. Interior Neo examples require a lateral lead-in to the flank. Adjacent annotated movements are excluded. Each crop keeps its parent's source template and receives a fresh native witness from its own spawn. The bank has four examples per placement for connected routes, wall wraps, and each Neo direction.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_obstacle_drills generate
.\.venv\Scripts\python.exe research/run.py v3_campaign_obstacle_drills verify
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_obstacle_drills.py
```

The curriculum manifest is `artifacts/v3-campaign/standalone-obstacles/manifest.jsonl`. Pass it as another training manifest for imitation or rehearsal. Set `--minimum-course-jumps 2` for PPO to sample these courses as rollout environments. Include the manifest in the split audit for any experiment that consumes it.

The post-arrival wall bank uses four- to seven-jump routes with a single wall after an ordered landing and at least one ordinary jump after it. The 96 slots include 48 right-angle, 24 diagonal, and 24 oblique entries. Each approach profile balances descending, level, and ascending entries to the wall runway. The native witness must clear the wall along its annotated side, and the direct-control search must fail with the wall in place and succeed after removal. The manifest records native velocity and yaw at the preceding landing as well as the geometric approach.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_wall_arrivals generate
.\.venv\Scripts\python.exe research/run.py v3_campaign_wall_arrivals verify
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_wall_arrivals.py
```

The bank publishes incrementally to `artifacts/v3-campaign/post-arrival-walls/manifest.jsonl`. Include that manifest in the split audit when the bank is used for training.

The long-runway Neo pilot targets a gap in the verified training entries. All 704 post-landing Neo witnesses in the primary and augmented banks have one block between the landing cell and the lip. Four arrive with yaw at least 45 degrees away from the designated flank and lateral velocity of at least 0.14 blocks per tick in that direction. The training-only audit measures that joint condition from the saved arrival frames.

The pilot adds two- and three-block runways with a wider landing pocket. Its source plan favors opposed-fast entries, with smaller groups of flank-fast and oblique entries. A source publishes only after both its left and right variants meet the measured yaw and velocity criteria. A fresh native witness must traverse the runway on the ground, leave with at least 0.19 blocks per tick of forward velocity on the launch tick, and clear the Neo under the existing direct-control verification. The paired variants mirror the approach and use distinct final ordinary jumps.

```powershell
.\.venv\Scripts\python.exe research/run.py audit_neo_entry_coverage
.\.venv\Scripts\python.exe research/run.py v3_campaign_neo_entries generate
.\.venv\Scripts\python.exe research/run.py v3_campaign_neo_entries verify
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_neo_entries.py
```

The pilot publishes completed pairs to `artifacts/v3-campaign/long-runway-neo/manifest.jsonl`. Include that manifest in the split audit when training uses the pilot.

The separately seeded Neo expansion targets 30 left/right pairs on four- to seven-jump routes. At every combination of two- or three-block runway and descending, level, or ascending arrival, it plans three opposed-fast and two diagonal source pairs. The diagonal gate checks native yaw and the horizontal arrival velocity angle. Every accepted pair must pass the pilot's launch-speed and runway-traversal checks and complete mirrored replay. The expansion publishes to `artifacts/v3-campaign/long-runway-neo-scale/manifest.jsonl`.

```powershell
.\.venv\Scripts\python.exe research/run.py v3_campaign_neo_entries generate --expanded
.\.venv\Scripts\python.exe research/run.py v3_campaign_neo_entries verify --expanded
```

The opening-obstacle audit found 282 wall starts and 121 low-ceiling starts in the early v3 training catalogs. All wall starts had a 14-degree first landing displacement, and all low-ceiling starts landed straight ahead. None had two lateral faces within 0.30 blocks of the standing box at spawn, and none had a lateral face that close at takeoff. The catalogs included nine roof-to-wall openings and no wall-to-roof or back-to-back wall openings.

The opening pilot exercises those gaps with paired side guards at spawn, diagonal low-ceiling landings, and adjacent wall and roof movements. Roof-first courses require a lateral face within 0.30 blocks at takeoff. Wall-first courses keep the proven wall front and use a low outer guard so the witness can turn. A native replay must demonstrate the annotated obstacle at each jump, including head contact for roofs and the bounded direct-controller comparison for walls. The generator reports slots it cannot certify. The campaign pilot published 12 courses across all four opening profiles, with four wall-first slots left unfilled.

```powershell
.\.venv\Scripts\python.exe research/run.py audit_v3_opening_coverage
.\.venv\Scripts\python.exe research/run.py v3_campaign_opening_obstacles generate
.\.venv\Scripts\python.exe research/run.py v3_campaign_opening_obstacles verify
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_opening_obstacles.py
```

The opening pilot manifest is `artifacts/v3-campaign/opening-obstacles/manifest.jsonl`. Include it in the split audit when training samples these courses.

The connected-course audit counted 380 primary and augmented training sources. None combined a wall, Neo, and low ceiling on the same route. Only 40 embedded a Neo, with four ascending entries. Consecutive annotated movements were separated by one or two jumps in every case.

The mixed connected bank targets four distinct orders of a wall, Neo, low ceiling, and turning connected pad. Routes have 6–12 jumps and one to four jumps between consecutive annotations. Dedicated diagonal and right-angle approaches vary entry elevation. Native acceptance checks the selected landing's actual lateral velocity and travel angle, the Neo's traversal of its runway and launch speed, and the collision or traversal evidence for every annotated obstacle. All published witnesses pass mirrored replay.

```powershell
.\.venv\Scripts\python.exe research/run.py audit_v3_connected_coverage
.\.venv\Scripts\python.exe research/run.py v3_campaign_connected_sequences generate
.\.venv\Scripts\python.exe research/run.py v3_campaign_connected_sequences verify
.\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_v3_campaign_connected_sequences.py
```

The mixed bank publishes to `artifacts/v3-campaign/connected-sequences/manifest.jsonl`. Include it in the split audit when a training run uses it.
