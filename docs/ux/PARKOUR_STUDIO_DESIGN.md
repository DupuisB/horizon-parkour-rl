# Parkour Studio design

## Integration

Build against Horizon `41f822b659789780f58d32c63ddfb6887ea1b8bf` in the
existing private staging pipeline. Main was clean at
`ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0`. The reviewed route
dependency `af7098b82ea4a9e9cb6952f4b8fb87b792675ce8` is its direct child.
The feature branch preserves that commit and its regression tests. The
dependency adds an opt-in profile, optional exact-cell route metadata and
source provenance for the new profile. Historical source gates still apply.

Use the pinned `Host::mod_screen_open` screen and screen render, mouse and
keyboard hooks for drawing and navigation. Horizon owns cursor capture and
screen focus. Use the client command hook for the bare `/parkour` entry and
register the Studio key with the native Mods Controls interface. The client
queues typed requests to the integrated server. Requests run against its
local owner and current world epoch at the server tick boundary. The client
renders immutable results. Existing commands and Studio share the same
authoring, training and replay services.

## Screens

The J menu opens a Home dashboard with the current world, the loaded
course, draft progress and live training status. The top tabs lead to My
Courses, Course Editor, AI Training, Replays & Ghosts and Settings. Lists
scroll with the mouse wheel, a draggable right scrollbar and Page Up or
Page Down. Tab and arrows move keyboard focus. Escape goes back or closes
Home.

- My Courses lists bundled, save-owned and imported M1 courses. Selecting a
  course shows geometry, destination and the available actions. Load is an
  explicit transaction. Existing conflicting blocks cause a coordinate error.
- Editor shows the current step, selection details, marker list, preview,
  save and route controls. Editing in the world uses a plain stick as the
  wand by default in the local Creative Overworld. The editor can disable it
  for the session.
- AI Training selects a course and a supported profile and duration. It
  reuses world verification, the detached worker, and the per-save pointer.
- Replays & Ghosts exposes the associated live heads and the indexed
  archives. Existing readers still verify source, replay and live geometry.
- Settings exposes display choices and explains the native world presets
  under Create New World → World → Superflat → Customize → Presets.

## Editor transitions

| Phase | Left | Right | Shift + left |
| --- | --- | --- | --- |
| Ready | Mark the start | Prompt for a start | Prompt for a start |
| Editing | Start over after confirming unsaved work | Append an objective | Mark the finish and calculate bounds |
| Complete | Mark a fresh start, with confirmation for unsaved work | Show the current instruction | Move the finish |

The raw mouse hook consumes the click while the local Creative player
holds the wand. A missed or invalid target preserves the draft. The
server validates material and two-block clearance. At finish, the outermost
marked supports define an inclusive box with two extra blocks on every
side. The box must fit the course volume and world limits. Objective and
endpoint edits keep the calculated bounds current. Explicit pos commands
remain available for manual overrides. Drafts remain isolated by player,
dimension and epoch.

Discover a bounded same-height contiguous landing surface for visual
feedback. Mark the clicked cell distinctly. Route v1 serializes that cell
and earns native landing credit only at that cell. The versioned extension would use `route.version = 2` and an ordered
`targets` array of objects with an `anchor` cell and a sorted, bounded
`cells` list. Each target would require one same-height connected component,
valid native support and standing clearance, membership of its anchor, and
no overlap with start, goal or another target. The clicked anchor would
supply observation and shaping coordinates. A separate
`m1_ordered_regions_v1` profile would advance on native landing membership in
the next target. Route v2 requires an explicit migration and compatibility
test for both schemas. Studio writes route v1 today.

## Worlds and placement

Use the native flat-world creation flow, with two named presets. Both
generate air except for a 5×5 staging pad centered at (0, 0, 0) in newly
created saves. The workshop uses sandstone. Earlier saves retain their
original pad position. A pad under the flight area can catch falls that
the simulator would treat as failures. Studio checks for a nearby pad
outside the selected geometry before placing or exporting a course.

Place courses at their original coordinates to preserve source identity.
Preview the bounding box, verify loaded chunks and clearance, and preflight
the complete footprint. Placement adds only missing supported blocks. Any
unexpected occupied cell is a hard conflict. Verify the committed geometry
and roll back the exact changed cells if validation fails. Keep source
files immutable and track Studio writes separately from existing matching
blocks. Course switching does not implicitly remove blocks.
