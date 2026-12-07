# Campaign course library

The library uses Course v1 geometry and continuous Action v7 input sequences from each course’s authored spawn. Generation searches the pinned Horizon controlled tick. Each accepted witness replays through the guided full-map and staged environments, reaches every ordered landing, finishes, and replays through the route-policy observation path. The exact geometry, replay, and canonical geometry hashes travel with the witness.

## Splits and generation

Generate ordinary courses and the obstacle families under `artifacts/v2-campaign`. Generation resumes from the last published entry in each family. Run one worker per split or assign nonoverlapping families to multiple workers.

```powershell
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses generate --split train --family all
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses generate --split dev --family all
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses verify --split train
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses verify --split dev
```

The training target is 168 ordinary courses and 24 of each obstacle family. Development targets 38 ordinary courses and four of each obstacle family. Each split has explicit seed and source-template namespaces. Training ordinary routes use slalom, spirals and mixed turns. Development includes straight-weave and switchback routes plus ordered terrace and interior-slalom recipes. Several ordinary archetypes are also present in the earlier campaign, whose actor is the shared initialization. Course generation excludes canonical duplicates across the campaign splits, including translations, rotations, reflections and palette changes. If the historical rehearsal training configuration is present, generation and verification also check its canonical geometry hashes. Pass `--historical-training` to use that configuration from another location.

`manifest.jsonl` contains repository-relative course and witness files, actions, geometry hashes, obstacle evidence, and verified landings. `suite.json` contains only the geometry and evaluation metadata, with paths relative to the suite file. Difficulty labels describe nominal length and obstacle presence for stratification. Native reachability gives no estimate of policy success rates.

| Family | Required native evidence |
| --- | --- |
| `low_ceiling` | A native jump clips the player’s head against a roof with two blocks of standing clearance. The recorded feet position and vertical velocity identify the collision tick. |
| `wall_wrap` | The player clears the annotated wall edge in the air. The replayed approach states match with and without the wall. A bounded target-seeking search then fails with the wall present and succeeds with it removed. |
| `neo_left` and `neo_right` | The player starts and lands on the same lane after passing around the annotated side of the post. The same native target-seeking control checks apply. |
| `beam_takeoff` | The route traverses at least three grounded cells on the beam before a verified jump over at least three empty rows. |
| `connected_strange` | The route traverses at least three grounded cells on a turning connected pad before the next jump. Multi-obstacle routes record the evidence for each adjacent challenge in order. |

## Alternate training witnesses

The alternate manifest uses the original course geometry, spawn and training source template. It targets two new native witnesses for at least six courses each in wall wrap, left neo, right neo and beam takeoff. Each alternate differs from the primary and other accepted alternates by at least 0.16 blocks in feet position, 0.045 blocks per tick in velocity, or 13 degrees in yaw at the obstacle takeoff or landing. Each passes the same continuous completion and obstacle checks. The trainer can pass `train-alternatives/manifest.jsonl` as another `--train` input alongside `train/manifest.jsonl`.

```powershell
.\.venv\Scripts\python.exe research/run.py v2_campaign_alternatives generate
.\.venv\Scripts\python.exe research/run.py v2_campaign_alternatives verify
```

## Corrective training witnesses

Corrective collection samples the learned actor from each training course’s authored spawn. If an attempt fails after an ordered landing, the collector searches a native teacher suffix from that recorded arrival. The Action v7 trace retains the actor’s controls from spawn and labels only the teacher suffix for imitation. The manifest records the failed actor attempt, the landing pose and velocity, the checkpoint hash, and the first teacher tick. Verification resamples the exact actor checkpoint, reproduces the continuous teacher finish, and checks that the training reader emits exactly the teacher controls.

```powershell
.\.venv\Scripts\python.exe research/run.py v2_campaign_corrections collect --actor artifacts/v2-campaign/pilot-ppo-clearance_3d/best.json
.\.venv\Scripts\python.exe research/run.py v2_campaign_corrections verify
```

Use repeated `--focus-family` options to interleave selected obstacle families. `--annotated-only` limits collection to failures on a declared obstacle after a previous ordered landing. `--exclude-worklist` accepts another collection's `config.json` to keep its entire course worklist out of the next collection. The correction verifier checks these restrictions against the recorded worklists.

## Reserved final generation

The final generator reserves six ordinary courses of 5, 7, 9, 11, 12 and 13 jumps and two courses per obstacle family. The ordinary split uses ordered broken-ridge and sweeping-ramp templates that are absent from the earlier procedural sampler. The final obstacle source recipes and seed namespace are committed alongside the train and development recipes. Candidates are tried in seeded order. The first candidate that passes the same native and separation checks fills each quota slot.

The command first validates the distinct candidate, matched baseline and historical checkpoint files against the freeze manifest. It binds the final output to that manifest and publishes the geometry-only suite after all 18 entries are verified. Both final generation and independent witness replay require the same freeze.

```powershell
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses generate --split final --freeze artifacts/v2-campaign/frozen/selection.json
.\.venv\Scripts\python.exe research/run.py v2_campaign_courses verify --split final --freeze artifacts/v2-campaign/frozen/selection.json
```
