# M6b2 predeclared experiment

The frozen M5b2-v1 training split is the only source of slots. Selection
uses stored witness inputs and course geometry. It does not load a PPO
checkpoint. The ordered strata in [selection.json](selection.json)
cover straight gaps of one, two and three blocks, with a second gap-one
course to vary runway length. Diagonal gaps span one through four
blocks, with lateral shifts of −1, −2 and −3 blocks. These strata cover
every gap length and diagonal shift magnitude represented by the
eligible stored witnesses. All eligible shifted witnesses in this
training split have negative shifts. Runway extremes and ascending
course ID break ties. The original M6a6 course is reserved for retention
evaluation. Each selected geometry is distinct and its stored witness
reaches native landing through v1 in 15–23 ticks.

Each of the eight synchronous slots uses the course at its fixed
zero-based index in the selection. The checkpoint starts at 262,144
cumulative ticks. There are 128 rollouts of 128 ticks per slot, or
16,384 ticks per course and 131,072 ticks total. A metrics window is
16,384 applied ticks across the batch. The final checkpoint is at
393,216 cumulative ticks. The seed is derived by the existing
continuation rule, `(20261106 + 262144) % 2**32`. Policy tensors and
Adam state are restored from M6a6. Each native world starts at its
course spawn with the segment seed plus its slot index and keeps the
same course on episode resets.

Both endpoints run one greedy and eight independently sampled episodes
per course on the selected eight, the original course, and the 20
validation courses. The single-slot world seed is 20261107 and the
sampled action seeds are 20261107–20261114, matching M6b1. The original
course also repeats the M6a6 batched 64 greedy and 64 sampled assessment
with its archived seed, 20261107. No intermediate checkpoint is
evaluated. The final 20-course evaluation split is reserved.
