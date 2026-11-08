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

Home leads to My Courses, Course Editor, AI Training, Replays & Ghosts and
Settings. Each screen has Back. Escape steps back or closes Home. Buttons
fit the measured GUI size, with paging for overflow and a keyboard focus
order matching the visible actions. Studio shows operation feedback and
keeps live ghost playback independent of menu navigation.

- My Courses lists bundled, save-owned and imported M1 courses. Selecting a
  course shows geometry, destination and the available actions. Load is an
  explicit transaction. Existing conflicting blocks cause a coordinate error.
- Editor shows the current step, selection details, marker list, preview,
  save and route controls. Editing in the world uses a plain stick as the
  wand while the explicit capture toggle is on.
- AI Training selects a course and a supported profile and duration. It
  reuses world verification, the detached worker, and the per-save pointer.
- Replays & Ghosts exposes the associated live heads and the indexed
  archives. Existing readers still verify source, replay and live geometry.
- Settings exposes display choices and explains the native world presets
  under Create New World → World → Superflat → Customize → Presets.

## Editor transitions

| Phase | Left | Right |
| --- | --- | --- |
| Select region | Set corners through the editor or pos commands | Ordinary interaction |
| Waiting for start | Validate support and record centered feet with current yaw | Consume and show current instruction |
| Adding objectives | Validate and record finish | Append a validated landing target |
| Complete | Open replacement confirmation if dirty, otherwise restart selection | Consume and show current instruction |

Capture only the active local session, while playing, with the wand held.
Use the cancellable interaction key before attack/use dispatch and the
pinned raycast for a target. The server checks region, loaded state,
material and two-block clearance. A missed or invalid target leaves the
draft intact. Start and finish can be reselected independently. Undo,
remove and reorder operate on the explicitly ordered list. Selections are
isolated by player, dimension and epoch. Closing a screen keeps the draft.
Closing the world discards volatile state, and saved courses can be reopened.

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
generate air except for an isolated staging island. The workshop changes
the island material to sandstone and uses the same floor-free layout.
Build away from the island. Creation must allocate a new save.

Place courses at their original coordinates to preserve source identity.
Preview the bounding box, verify loaded chunks and clearance, and preflight
the complete footprint. Placement adds only missing supported blocks. Any
unexpected occupied cell is a hard conflict. Verify the committed geometry
and roll back the exact changed cells if validation fails. Keep source
files immutable and track Studio writes separately from existing matching
blocks. Course switching does not implicitly remove blocks.
