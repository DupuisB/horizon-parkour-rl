# Full-block parkour measurements

The feasibility table records headless Horizon trials at `41f822b659789780f58d32c63ddfb6887ea1b8bf` with Minecraft 26.3 resources, world seed 42, and Action v7. Each tick chooses held movement, jump, sprint, and crouch keys plus one relative yaw step from `[-15, -6, -2, 0, 2, 6, 15]` degrees. Each trial starts from the Course v1 spawn. Two-jump trials replay the full approach and carry position, velocity, yaw, and cooldown into the second jump. [Feasibility data](../research/data/parkour_feasibility_v1.json)

```powershell
.\.venv\Scripts\python.exe research/run.py parkour_feasibility --workers 3
.\.venv\Scripts\python.exe research/run.py parkour_feasibility --replay
.\.venv\Scripts\python.exe research/run.py parkour_feasibility --fast --case neo --out artifacts/neo-probe.json
```

`proven_easy` means that four distinct, independently replayed control sequences passed the specimen's contact checks. `proven_tight` means one to three passed. These counts measure the tested controller grid, so they do not predict a human success rate. `unproven` means the bounded search found no qualifying witness. It includes candidates that reached the goal yet failed an ordered landing or did not demonstrate their obstacle. Use `stage_candidates` to distinguish those failures from a search that never reached the next target.

| Axis | Proven easy | Proven tight | Unproven |
| --- | ---: | ---: | ---: |
| Gap and elevation | 42 | 6 | 11 |
| Pad and momentum | 20 | 3 | 0 |
| Ceiling | 18 | 0 | 15 |
| Neo | 9 | 1 | 16 |
| Walls and openings | 7 | 0 | 0 |
| Turns and rhythm | 10 | 1 | 1 |
| Clutter and palette | 1 | 0 | 0 |

## Jump distance, runway, and drops

Gap labels count empty rows along each axis. Elevation is measured between the support blocks. The probe sweeps every included `-1`, `0`, and `+1` row in the [Course v1 design table](COURSE_FORMAT.md#jump-sizes-for-course-design), plus selected `-2` and `-3` cells. A design-table cell specifies geometry. Its measured result also depends on launch timing and how much runway aligns with the displacement.

The `pad-*` trials vary takeoff shape for the same axial target across standstill `1×1`, one- and two-block runways, `2×2`, and an L-turn. Each start is at rest. In the `momentum-*` trials, `bm` starts near the back edge of the pad, `mm` starts centered, and `hh` runs under a two-block-high takeoff ceiling. The specimens record each exact spawn offset and geometry.

The measured bank includes the axial level `4`, `4×2−1`, and level `3×2`. The tested level `4×2`, `3×2+1`, and `4×3−1` remained unproven, including with the wider aligned runway. `4×3−3` passed in an ordinary runway trial. Treat these five cells individually when selecting drops or maximum-reach layouts.

A drop earns credit only on native contact with its ordered landing. A tucked-under landing also needs an unobstructed standing body volume at the lower pad. The headroom under the departure lip can change which fall direction is viable. The probe treats a walk-off as a distinct action sequence with no artificial starting velocity.

## Ceilings

On the measured open sprint jump, the initial feet displacement was about `0.42` blocks and the apex was about `1.252` blocks above takeoff. A standing body is `1.8` blocks high. For a support block at Y, `2bc` places the ceiling bottom at `Y + 3` and can cap the rise at `0.2` blocks. `3bc` places it at `Y + 4` and can cap the rise at `1.2` blocks. A cap only applies while the horizontal hitbox overlaps a roof tile. The probe detects the native vertical velocity and contact height on the tick of the bonk.

Takeoff overhangs, mid-air beams, landing ceilings, and tunnels are distinct cells. Landing ceilings use the landing support Y as their reference. A rising jump may clear an interrupted roof before it gains height, or may enter a landing ceiling after gaining height. Require the exact placement, offset, elevation, and head-contact witness. Long roofs and a ceiling that spans the required upward displacement are poor candidates for rising jumps.

## Wraps, openings, and rhythm

Neo length counts consecutive wall blocks along the path. A Neo's standing-height direct line must meet the post and the native witness must pass its side at wall height. A diagonal offset, a flush landing, a lower landing, a second wrap, and a ceiling stack get separate measurements. The probe checks a doorway passage through the `1×2` aperture and a corridor passage between opposing walls. A solid back wall or flanking wall earns a separate witness when removing it changes the same native control sequence.

The bank includes a diagonal double Neo, a dropping double Neo, and an offset triple drop Neo. Level triple wraps, S-curves, opposite-side chained Neos, and `2bc` Neo stacks remained unproven. The `3bc` single Neo and `2bc` beam with a one-wide corridor both have two-effect witnesses.

Turn buckets describe the change between launch-to-landing vectors. For a one-block chain, replay must take off from each named pad and land in order. A successful two-jump trace only establishes that sequence's feasibility. A switchback can have a good ordered trace and an earlier route to its finish, so publication needs the separate shortcut oracle.

## Rejected geometry patterns

- Skippable Neos, including posts below the traversed height and posts clear of the direct standing-body line. Reject a wall when the player can jump on top and use it as a stepping stone.
- Sealed or fake openings. Reject an obstructed `1×2` doorway, a corridor with any missing required body space, and walls alongside a route that never passes the annotated constrained lane.
- Switchback shortcuts, including dropping from the opening runway onto a later pad, landing on an exposed support from the wrong stage, and reaching the goal without an intermediate jump.
- Unwitnessed ceiling and rise combinations. A roof below the needed body clearance after ascent or a bonk before the required gain in height can invalidate an otherwise feasible open jump.
- Clutter inside the standing, swept-jump, or falling clearance envelope, or clutter that provides a reachable alternate support. Treat palette as independent of block role so a material does not reveal the obstacle.

## V2 sprint and aligned-wrap trials

The [V2 table](../research/data/parkour_feasibility_v2.json) adds back-edge starts, two- to four-block runways, late-edge timing, and diagonal approaches to the near landing corner. Aligned Neo trials sweep sprint launch timing and yaw out around a longitudinal wall, then steer inward with yaw and strafe. The search refines near landings through independent native trials. Each Neo receipt requires a blocked standing-height line, a body-height pass on the same side of every wall row, yaw in both directions, and a center-on-pad finish.

```powershell
.\.venv\Scripts\python.exe research/run.py parkour_feasibility --hard-followup --workers 6
.\.venv\Scripts\python.exe research/run.py parkour_feasibility --hard-followup --replay
```

| Geometry | Representative fixture | Launch to contact ticks | Distinct witnesses, capped at four |
| --- | --- | --- | ---: |
| Level axial 4 (`4+0`) | `hard-4x0-dyp0-r4` | 19–30 | 4 |
| Level `4×1` | `hard-4x1-dyp0-corner1` | 19–30 | 2 |
| Axial `3+1` | `hard-3x0-dyp1-r2` | 11–19 | 4 |
| Level `3×2` | `hard-3x2-dyp0-r2` | 13–24 | 4 |
| `4×2−1` | `hard-4x2-dy-1-r4` | 22–35 | 4 |
| Three-block gap, `2bc` tunnel | `hard-2bc-tunnel-z4-dy-2` | 19–27 | 4 |
| Three-block gap, level `3bc` tunnel | `hard-3bc-tunnel-z4-dyp0` | 18–28 | 4 |
| Flat aligned single Neo | `neo-1-aligned-dyp0-r2` | 11–22 | 4 |
| Flat aligned double Neo | `neo-2-aligned-dyp0-r2` | 11–22 | 4 |
| Aligned triple Neo, two blocks down | `neo-3-aligned-dy-2-r3-corner1` | 12–26 | 4 |

The representative single, double and triple Neo traces pass the wall rows at ticks `[11]`, `[11, 15]` and `[12, 16, 19]`. Their outward and inward yaw totals are `36° / 47°`, `27° / 18°` and `23° / 43°`. Seven runway and spawn setups each for the aligned triple at `dy = 0` and `dy = −1` produced no qualifying center-on-pad contact. The level three-block `2bc` trials also remain unproven. The narrow `2bc` feasibility specimens establish the bonk witness. V2 publication adds a wider roof to close the side approaches and checks for native bypasses. These are bounded search results under Action v7.
