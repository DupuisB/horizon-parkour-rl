# Parkour Studio graphical acceptance

**NOT RUN.** This checklist is for the user to run in Minecraft.

Use disposable Creative saves. The staged Windows client and exporter are
built in the feature worktree. Run the Windows setup and build scripts if
rebuilding. Open the title screen with the existing archive index to test
historical ghosts. Studio reads that archive in place.

```powershell
.\scripts\setup-windows.ps1
.\scripts\build-windows.ps1
.\scripts\launch-minecraft.ps1 -Title -ArchiveRoot '..\horizon-parkour-rl\artifacts'
```

- [ ] In Singleplayer, select Create New World, choose Creative with commands
  enabled, then open World → Superflat → Customize → Presets. Select
  **Void Parkour World (recommended)**, finish creation under a new name,
  and check that the player spawns safely on a small stone pad with air around
  and below the course area. Fly away from the staging pad.
- [ ] Repeat with **Sandstone Workshop** and a different save name. Confirm
  that sandstone is confined to the staging pad and that the workspace has
  open void below it. Confirm both saves remain independently selectable.
- [ ] Press **J** and open **/parkour** from chat. Check the cursor releases,
  mouse hover and click work, and Tab, Shift+Tab, arrows, Enter and Escape
  move focus and return to gameplay. Check mouse look after closing. Change
  the binding in Options → Mods and test the new key.
- [ ] In the Void save, build a short sequence of stone/cobblestone platforms
  away from the staging pad. Set both corners in Course Editor or with
  `/parkour pos1` and `/parkour pos2`. Try reversed corners and explicit
  coordinates. Confirm the box, inclusive dimensions and volume.
- [ ] Hold a stick and enable wand capture. Aim at air and a blocked target
  before choosing the start. Left-click a valid start, right-click intermediate
  supports on different platforms, then left-click the finish. Check the
  green start, numbered objectives, route lines and red finish. Check that
  wand clicks leave blocks intact. With another tool or capture disabled,
  check normal break and place in a disposable part of the world.
- [ ] Open an objective and reorder, remove or undo it. Change the start and
  finish independently. Validate and save under a new name. Confirm that a
  restart of a dirty draft prompts, and Escape cancels that prompt.
- [ ] In a clear area near original course coordinates, select the bundled
  six-jump in My Courses. Fly near X/Z 0 and Y 64. Check Preview Destination
  in World, return to Studio, cancel placement once, then
  confirm and inspect the automatically placed blocks and restored markers.
  Try a second course with a clear footprint or use a fresh save. For
  overlapping geometry, place a conflicting block and verify the coordinate
  error before trying the clean destination. An external M1 file can also
  be placed in `artifacts/courses/_imports` and loaded through the same flow.
- [ ] Select six-jump in AI Training and start a short 30-second M9a run.
  Refresh status and compare applied ticks, optimized ticks, native
  completions, evaluation success and shaped return separately. While the
  run is active, leave the world and check that a second save's Stop action
  leaves the first worker running. Reopen the first save and request stop
  there. Use the 60-second setting for this part if needed.
- [ ] In Replays & Ghosts, select Best, Latest and Latest swarm, and try
  pause, resume, step, reset and clear. Use Watch in World and an archived successful six-jump
  episode. Check that replay identity and cursor are visible and training
  status remains independent. Edit a block in the replay footprint and
  confirm the verified ghost is cleared or playback is rejected.
- [ ] Reopen the first world. Check its saved courses and associated run,
  then load its saved course back into the editor. Open the other world and
  verify it has its own selection and run association.
- [ ] At **800×540**, **960×640** and **1280×720**, repeat opening and closing
  Studio, browse a paged list, type a course name, use a confirmation
  dialog, and inspect editor and replay HUD text with a tutorial toast
  visible. Check pointer hit boxes and focus at each size.
