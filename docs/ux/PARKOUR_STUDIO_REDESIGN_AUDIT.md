# Parkour Studio redesign audit

Baseline `93b18d1923c8b9c3f61ade357f0da4b0d84b1c72` on `feature/parkour-studio`, built against Horizon `41f822b659789780f58d32c63ddfb6887ea1b8bf`. The walkthrough follows opening Studio in a local save, choosing a course, placing or building it, starting a run, and finding a ghost. The original implementation report records prior headless checks and leaves the graphical checklist open. [Implementation report](PARKOUR_STUDIO_IMPLEMENTATION.md) · [Manual checklist](PARKOUR_STUDIO_MANUAL_ACCEPTANCE.md)

## Five problems to solve

| Priority | What the baseline does | Effect on the player |
| --- | --- | --- |
| 1. The entry screen reports status without offering a next step | Home shows world, loaded course, draft and training in a readout. Six tabs get the same space and styling. Courses, Training and Replays can each enter through a separate selection or filter. | A first-time player must learn Studio's internal sections before choosing or making a course. Returning players have to reconcile the last loaded course, the currently inspected course and the run associated with this save. |
| 2. The layout spends scarce height before getting to the task | Titles, tabs, body, status and Back occupy separate fixed bands. Body content advances in 20 GUI-pixel rows. The detail view puts several metadata lines above placement, and long content falls back to single-line ellipses. | At automatic GUI scale the three target framebuffers expose only seven, ten and six full body rows respectively. Long names, placement coordinates and recovery messages can lose the characters that distinguish them. A wider framebuffer can actually show fewer rows when it triggers a higher scale. |
| 3. Control states and navigation are ambiguous | Tabs, commands and list entries share the same full-width button treatment. Hover, keyboard focus and selection share a highlighted sprite. Unavailable controls resemble ordinary prose. Tab wraps through only the visible widgets, and the tabs still accept input on the confirmation page. | A pointer resting over a button can resemble keyboard focus on another. Keyboard users need a separate scroll gesture to reach later controls. Confirmations lack a distinct cancellation affordance and feel like another page in the tab bar. |
| 4. The editor asks players to read before it tells them what to do | Three lines describe all wand gestures before the current-step guidance. The stick is armed when a world epoch opens. Validation, save, undo and per-objective edits sit in the same long stack as coordinates and restart. | A player choosing the next block must scan through instructions for later steps. The plain stick can intercept a normal block click before the player has chosen to author. Finishing a draft sends the player back to a list where the save and recovery actions can be off-screen. |
| 5. Training and playback expose operations ahead of outcomes | Training puts refresh and stop first, then displays the heartbeat and a mix of course, profile, duration and version details. Replay puts eleven controls ahead of the archive, including pause, resume, step and reset before any trace is selected. | It is harder to tell whether a run is active, whether the agent reached the finish, or which saved attempt is available. Best, Latest, archived recordings and playback transport compete for attention even when their prerequisites differ. |

The old screen already has credible native ingredients. It uses Minecraft glyphs and widget sprites, preserves the world behind the panel, shows world-space geometry, and keeps replay ownership and geometry checks in the same services as the commands. Its uniform rows and dense, left-aligned strings flatten those strengths into a tool list. The existing service boundaries support a stronger composition without replacing the underlying workflows. [Studio screen](../../native/parkour-ai/parkour_studio.rs) · [Native bridge and HUD](../../native/parkour-ai/parkour_ai.rs) · [Editor](../../native/parkour-ai/studio_editor.rs)

## Evidence and native constraints

The baseline source uses Horizon's non-pausing mod screen. Horizon owns cursor release, recapture, scaled pointer positions and the screen lifecycle. The Studio composes fills, font-atlas text and sprite slices in GUI coordinates and supplies its own hit regions, scroll and keyboard focus. The pinned screen accepts mouse and keyboard events. The host allows a controller to close the mod screen while controller activation of mod widgets is unavailable through this hook. A predictable focus order and semantic control states therefore require explicit Studio implementation. [Native mod integration](../M8A0_NATIVE_MOD.md) · [Pinned screen API](https://github.com/ludovic111/horizon/blob/41f822b659789780f58d32c63ddfb6887ea1b8bf/crates/horizon-client/src/game/native_hooks.rs#L9355)

| Framebuffer | Automatic GUI scale | GUI size | Baseline body rows |
| --- | ---: | --- | ---: |
| 800 × 540 | 2 | 400 × 270 | 7 |
| 960 × 640 | 2 | 480 × 320 | 10 |
| 1280 × 720 | 3 | 427 × 240 | 6 |

The table calculates capacity from the pinned scale rule and the baseline `Layout::new`. The redesign uses the scaled viewport and must also be reviewed with manual scale choices. Sight evidence and runtime interaction coverage are recorded separately. [Baseline layout](../../native/parkour-ai/parkour_studio.rs)

### Rendered baseline

These frames come from the baseline Horizon renderer in a disposable Creative save. The screenshot driver used the native offscreen endpoint and game-local input. The driver exercised screen entry and navigation without physical input or the user's desktop. Training and replay views show the idle state. [Baseline frames by size](evidence/before/)

![Baseline Studio Home at 800 × 540](evidence/before/800x540-home.png)

At 800 × 540 the status-only Home uses four readout lines, leaves most of the panel empty and gives all six tabs the same visual weight. Training shows a stop button above the message that there is no associated run. The duration and start controls require scrolling. [Training setup](evidence/before/800x540-training.png)

![Baseline course detail at 1280 × 720](evidence/before/1280x720-course.png)

At 1280 × 720 the larger font is readable, while the scale change limits vertical capacity. Five metadata lines push Load out of the first viewport. The editor at 960 × 640 shows instructions for later steps above the first available marking action, and still displays a placement message from the previous screen. [Course list](evidence/before/960x640-courses.png) · [Editor](evidence/before/960x640-editor.png)

The first replay viewport at 1280 × 720 offers Watch and transport before any ghost is available. Requesting Best in a save with no associated run leaves the same control stack and says the loop was enabled. The replay tab and hovered Best button both have a white outline. An archive fixture confirms that runs appear under the transport controls after scrolling. A native tutorial toast overlays part of the tab bar in that frame. [Replay browser](evidence/before/1280x720-replays.png) · [Best requested without a run](evidence/before/960x640-replay-feedback.png) · [Archive with tutorial toast](evidence/before/960x640-replay-archive.png)

A deterministic save-scoped heartbeat shows 24,576 optimized ticks, zero native finishes in 62 episodes and a sampled evaluation success rate of 25%. The baseline Home lists those values beside shaped return and proximity, giving five kinds of feedback equal weight. The Training screen's pending frame has only Choose, Refresh and Stop plus a footer message, while the data already visible on Home stays outside the training view until the separate request finishes. These fixtures record presentation without running a worker. [Home with live status](evidence/before/960x640-home-live.png) · [Pending training status](evidence/before/960x640-training-live.png)

The server boundary is also part of the interaction. Studio issues typed requests to the integrated server, then uses its validated result to update the screen. The owner, world epoch, game mode, geometry and source digest govern edits and placements. Course placement uses original coordinates, adds missing supported blocks, rejects conflicting blocks and verifies the result. The existing single save association scopes live training and ghosts. Selecting another course can change the browser context while the save's managed run continues on its own course. [Course library and placement](../../native/parkour-ai/parkour_library.rs) · [Save and worker association](../remediation/WAVE_2G_WORLD_HUD_UX.md)

## Design alternatives

| Workflow | A. Course library and workspace | B. In-world workbench |
| --- | --- | --- |
| Starting point | Open a library with recognizable course rows and clear New and Import paths. Open a selected course to see its destination and next action. | Open a small tool palette over the game with Build, Place and Watch tools. Reveal a course or replay picker only after the player selects a tool. |
| Building | New or Edit opens a guided draft. Mark blocks directly in the world and return to review, undo or save. | Give the current marking gesture immediate attention. Authoring can begin with fewer screen changes, but discovering how to open an existing export or inspect a draft depends on learning the palette. |
| Import and placement | Confirm a named course and its source coordinates together. Preview in the world and return to the same course. | Preview fits naturally in the world, but choosing the source and reviewing conflicts takes a separate context before placement. |
| Training and ghost discovery | Group setup, outcome and archived attempts under a course. A separate shortcut reaches the save's active run, and the archive remains browsable without a selection. | Put a small live status panel and playback controls near the scene. Selecting a historical course or comparing runs requires a separate full menu and more context switching. |
| Small windows and navigation | A single bounded screen, scrolling list and fixed action area can share the same layout at each scale. Back follows the path used to enter the screen. | Preserves the world view, but continuously visible tools must share space with chat, the hotbar, toast and status. Keyboard focus between a palette and gameplay needs a separate convention. |

Choose A. The course gives placement, draft, training and replays a common name and keeps prerequisites near the action they affect. The view can answer what is selected, where it goes, and what can be done before changing the world. Direct marking and ghost playback still return to the world because the scene is the right place to use them. This decision favors finding and resuming work while preserving the low-friction mouse gestures of the workbench during authoring.

The composition uses Minecraft's font and square pixel edges with a stone surface and a moss accent. Section and status lines have lower emphasis than the selected course and the current action. The confirmation carries its own clearly named affirmative action and Cancel, while optional profiles, schema details and file management live behind a visible secondary route. Distinct focus geometry and textual labels keep selection, outcome and warnings legible without relying on hue alone.

## Reference notes

- Give the next action clear priority, use familiar in-game controls, and preserve the player's context when they return from a world preview. [Apple design principles](https://developer.apple.com/design/human-interface-guidelines/design-principles/)
- A quiet surface and an honest training readout follow the principles of usefulness, restraint and accuracy. [Dieter Rams, Ten Principles for Good Design](https://www.vitsoe.com/us/about/good-design)
- Make pending requests, safe cancellation and recoverable errors visible. Give common actions the first screen and keep the route to advanced controls recognizable. [NN/g usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/) · [NN/g progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/)
- Use the Xbox guidelines on text, contrast, UI focus, navigation and destructive actions as review criteria for the pinned client. [Xbox Accessibility Guidelines](https://learn.microsoft.com/en-us/xbox/accessibility/guidelines)
- Review hierarchy, density, overflow and empty states against real native frames. Use the product's existing stone, terrain and glyph vocabulary. The third-party design references informed the critique and composition. [Impeccable](https://github.com/pbakaus/impeccable) · [UI UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) · [Anthropic Frontend Design](https://github.com/anthropics/claude-plugins-official/blob/main/plugins/frontend-design/skills/frontend-design/SKILL.md)
