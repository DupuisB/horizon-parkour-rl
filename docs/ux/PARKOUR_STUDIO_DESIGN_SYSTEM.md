# Parkour Studio design system

## Composition

Studio uses the Horizon mod screen and Minecraft's bitmap font. A stepped
three-block mark identifies the sheet. The inset header pairs the screen title
with the current world or course. Flat charcoal and moss surfaces reference
stone and the world palette. A fixed footer separates navigation, feedback,
and the current action from scrollable content.

| Element | GUI pixels | Role |
| --- | --- | --- |
| Outer margins | 12 horizontal, 8 vertical | Leave some world visible at each supported scale |
| Sheet | Up to 390 wide and 282 high | Center on the native GUI pixel grid. Library, confirm, and save sheets cap at 226, 198, and 205 high. |
| Header | 47 high, including separation | Establish page and world or course context |
| Body | 21 per row, 6 gap between paired controls | Line up labels, list entries, and actions |
| Controls | 19 in the body, 20 in the footer | Keep a consistent hit area at the game's GUI scale |
| Footer | 51 high | Reserve two message lines, Back or Cancel, and one primary action |
| Borders | 1 pixel, with a 2-pixel selection mark | Differentiate edges, focus, and selection |
| HUD | Compact corner strip with a heading and up to three instructions before wrapping | Leave the crosshair, hotbar, chat, and course clear |

Horizon provides scaled GUI dimensions for drawing and input. At automatic
scale, 800×540 and 960×640 use 2× and 1280×720 uses 3×. The narrowest
of those views fits at least six body rows. Body rows scroll. The header,
confirmation or action button, and feedback stay in place. The Minecraft
GUI scale setting applies to the entire Studio surface.

## Type and color

Use the native glyph size throughout. Separate the title from the quieter
world context by position. Moss marks section headings. Body text uses
normal case, short sentences, and familiar action verbs. Course names and
worker counts come from the relevant course and save. Start, objectives,
and finish use distinct names and ordered numbers alongside marker colors.

| Role | Color |
| --- | --- |
| Sheet | Charcoal stone #21251F |
| Inset and scrollbar track | #191D18 |
| Sheet edge and divider | #495044 |
| Main text and keyboard focus | #F3F1E8 |
| Secondary text | #B8BDB1 |
| Primary control, section label, success, start marker | #B8D792 |
| Pending work and finish marker | #F4CA83 |
| Error | #FFAA9D |
| Objective marker | #B8DBE4 |

The primary control uses dark ink on moss. Secondary buttons use light
ink on stone. A raised top pixel and darker bottom pixel give both a
native bevel. Hover lightens the surface. A pale outline marks keyboard
focus. The selected profile retains a solid left edge and its own fill
as focus moves. Disabled buttons have muted text and take neither
pointer activation nor keyboard focus.

## Interaction and feedback

- Library rows show the name, source or loaded state, and a chevron.
  Course management is separate from place, edit, train, and replay.
  Paired secondary buttons put related choices on the same line.
- Tab and Shift+Tab move through actions across the entire list. Arrows
  also move focus. Enter and Space activate a focused action. The scroll
  wheel, scrollbar, and Page Up and Page Down move through the body.
  Back and Escape restore the parent page and its scroll and focus.
- Confirmations show the effect and use an operation-specific action.
  Cancel and Escape return to the prior page. Course placement previews
  the original destination in the world and requires confirmation before
  the existing geometry check and placement transaction.
- Loading and saving use persistent feedback in the footer. The body
  explains empty lists and offers the next action. Errors use the word
  “Error” with a contrasting color. The message area and body wrap in
  measured GUI pixels. Long identifiers may use an ellipsis in compact
  titles or list cells. Hover or keyboard focus reveals the full text of a
  shortened list entry in a bounded tooltip.
- Use text and in-place instructions for essential controls. The stepped
  mark is a brand mark and the chevron appears on navigable list rows.
  The menu has no required hover-only instructions.
- Transition directly between the sheet and the world. Horizon owns input
  and cursor capture. While playing, the compact HUD prioritizes a placement
  preview, then wand guidance, ghost playback, or live training. Full
  diagnostics are available in the Studio or existing commands.
