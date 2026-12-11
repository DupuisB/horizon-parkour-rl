# In-Game Horizon Policy Recordings

All recordings below were rendered directly in the staged Horizon client (20 fps) from verified native 20 Hz policy rollouts on held-out procedural courses. Animated GIFs play inline below; full 1280×720 H.264 MP4 downloads are linked under each clip.

## Side-by-side: Flat Double Neo (5M Ray vs. 27M Voxel)

The 5M ray policy falls below the two-block wall, while the 27M local 3D voxel policy curves around the wall and lands on the finish block (2.05 s · [MP4](videos/ingame-double-neo-compare.mp4)).

![Side-by-side flat double Neo](gifs/ingame-double-neo-compare.gif)

## Close-up: Flat Double Neo (27M Voxel)

The 27M local 3D voxel policy curving around a two-block wall mid-air (2.05 s · [MP4](videos/ingame-double-neo-voxel.mp4)).

![Flat double Neo close-up](gifs/ingame-double-neo-voxel.gif)

## Sparse Route with Unmarked Stepping Pads (5M Ray)

The 5M ray-based policy clearing an eight-jump sparse route where intermediate stepping stones are omitted from route targets (9.60 s · [MP4](videos/ingame-sparse-route-runway.mp4)).

![Sparse route replay](gifs/ingame-sparse-route-runway.gif)

## Dense Multi-Obstacle Chain (27M Voxel)

The 27M local 3D voxel policy clearing a nine-jump dense obstacle chain mixing walls, ceilings, and narrow blocks (9.25 s · [MP4](videos/ingame-dense-chain-voxel.mp4)).

![Dense obstacle chain](gifs/ingame-dense-chain-voxel.gif)

## Hard Six-Jump Chain (5M Ray, Zero-Shot)

The 5M ray policy clearing the fixed Hard six-jump course (ending in a tight 4-block sprint jump where both the scripted heuristic and all from-scratch RL models scored 0% completions) greedily in 103 ticks (5.20 s · [MP4](videos/ingame-six-jump-runway.mp4)).

![Hard six-jump chain](gifs/ingame-six-jump-runway.gif)

## Two-Block Low Ceiling Jump (27M Voxel)

The 27M local 3D voxel policy clearing a tight two-block headhitter ceiling jump (1.40 s · [MP4](videos/ingame-2bc-ceiling.mp4)).

![Two-block low ceiling](gifs/ingame-2bc-ceiling.gif)
