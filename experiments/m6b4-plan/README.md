# M6b4 frozen training plan

[Configuration](config.json) and [selection](selection.json) freeze the course
IDs, geometry hashes, gap lengths, signed X shifts, runway and goal dimensions,
spawn-to-edge distances, witness provenance and eight slot pools. Keep the
M6b3 course order for T01–T08 and assign T09–T32 in the listed order.

The original retention course stays outside the continuation. The remaining
frozen training split supplies 16 straight and 13 diagonal stored witnesses
that directly encode as v1. Keep all 29. Add one three-block and two four-block
diagonals by replaying their archived movement buttons with look held at
the original spawn. Each projection lands through the native v1 interface,
with a recorded action sequence and replay digest in the selection. These
three cover X shifts −2, −1 and −3 and different runway/goal dimension pairs.
The frozen benchmark retains its original yaw-enabled witnesses. Witness
actions are used only for selection and tests.

The resulting 16 straight and 16 diagonal courses include gaps of one to
four blocks, lateral shifts from −3 to 0 and 16 distinct combinations of
runway and goal dimensions. Each course has a distinct geometry hash.
All 32 native witness replays must terminate in success within the 40-tick
limit, with world seed 20261107.

Use eight fixed logical slots and a seeded partition of 32 resident native
worlds. Start each slot on its M6b3 course. At a terminal reset, use the
least-stepped world from that slot's four-course pool, breaking ties by pool
order. Every pool has two straight and two diagonal worlds. World RNG
resets retain the segment seed plus logical slot index. Window boundaries
retain the active course and its episode.

Run one continuation from the archived M6a6 checkpoint at cumulative tick
262,144, including its Adam state. Use training seed 20261106 and segment seed
20523250. Keep M6b3's 256 steps per slot, 2,048 ticks per rollout, 64 rollouts,
131,072 applied ticks, network, optimizer settings, v1 observations and
actions, and native sparse reward. Save only the fixed endpoint at cumulative
tick 393,216. Evaluate it with the M6b3 protocol and seeds on the 32 selected
courses, the original M6a6 course, and the 20 frozen validation courses.
