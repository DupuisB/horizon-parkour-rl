# The Minecraft parkour bot that could bend around a wall and miss the next platform

On a flat double Neo, the player has to leave the straight line, get around a wall, and come back in time to land. On held-out courses tagged for that mechanic, our final 27M Diverse Voxel checkpoint finished 48 of 128 sampled attempts. Our 5M Runway bot managed five. Then we gave the same two bots courses where some stepping stones were left out of the route instructions. Runway finished 26 of 128 attempts. Voxel finished zero. Both comparisons came from the same held-out evaluation. [Double-Neo and sparse-route receipts](QA.md#zero-finishes-retention-and-tradeoffs)

![Two native rollouts around the same double Neo. Runway falls and Diverse Voxel lands.](videos/flat-double-neo.gif)

The 20 Hz clip shows one selected attempt from each actor, rendered side by side from the same course and spawn. Watch how each takes a different path around the wall. [MP4](videos/flat-double-neo.mp4) · [Positions, speed, and yaw](trajectories/flat-double-neo.png)

I like that pair of results because it makes the overall score harder to hide behind. After a month of building environments, testing controls, and making increasingly awkward courses, the most interesting question was still simple. What did the bot learn to notice before it jumped?

## First, get the jump right

The project began with a constraint I was happy to inherit. Horizon already had a controlled player tick that knew how to run, jump, crouch, and collide with a wall. We could call that tick in Rust, keep the terrain loaded, and reset the player and world random state between episodes. Each batch slot owned its own world and player. Python could advance all the active slots in one call, with the game code deciding what each action actually did. That gave us a specific reference for reproducibility, down to the pinned source revision and resource bundle. Early validation also recorded a remaining sprint discrepancy around minor wall contact in the local-player parity comparison. [Headless tick](https://github.com/DupuisB/horizon-parkour-rl/commit/0090255) · [Physics validation](https://github.com/DupuisB/horizon-parkour-rl/blob/9653ffa/docs/PHYSICS_VALIDATION.md)

![Architecture from Course v1 through the Horizon tick, Python policy, and Studio playback.](figures/system-architecture.png)

Once a scripted route worked, we let PPO try the same jump. The script landed 64 of 64 attempts. The trained policy landed zero. The sampled policy often hopped early and rarely approached the runway edge. Adding a discounted approach reward still produced zero landings. So we split up the problem. Could the agent reach the takeoff region? Could it start a jump there? If a fixed controller took over in flight, did the jump have enough reach? Giving the policy control of the full flight again eventually produced 64 of 64 sampled and 64 of 64 greedy landings on the training course. It still had the early hop. One success could carry a strange habit along with it. [First PPO](https://github.com/DupuisB/horizon-parkour-rl/blob/c45e5a/docs/M6A2_PPO.md) · [Shaping](https://github.com/DupuisB/horizon-parkour-rl/blob/d71b97a/docs/M6A3_REWARD_SHAPING.md) · [Landing experiment](https://github.com/DupuisB/horizon-parkour-rl/blob/05d08b5/docs/M6A6_LANDING.md)

Controls turned out to be a research problem too. The first agent kept its spawn heading. Absolute heading choices let the next versions steer, then relative yaw let the agent make small corrections as it moved. A later interface accepted a jump only on a new grounded press. In a recorded counterfactual, that rule dropped a takeoff that the old held jump had produced. A four-tick press buffer recovered that trace under the audited sprint translation. Action v7 eventually went back to held jump, kept relative steering, and made sprint and crouch explicit. That removed an adapter-side timing decision from every landing and re-jump. [Action lineage and archived controls tests](REPORT_BRIEF.md#action-versions-and-their-training-contracts)

![Action v7 movement, buttons, and relative yaw values.](figures/action-v7-packet.png)

## What you learn by watching the ghost

Parkour Studio made it possible to build a route in Creative, export its geometry, run training, and watch a 20 Hz ghost move through that same course. The first interface put those operations behind separate screens. After using the workflows in a disposable save, we moved them under the course. Placement got a visible preview, the replay showed its run, and the training screen could distinguish native finishes from evaluation results. The last release in this account starts at the title screen and puts named frozen models within reach of the evaluation command. A warm Python process keeps a second evaluation from paying the full startup cost again. [Studio redesign](https://github.com/DupuisB/horizon-parkour-rl/blob/7ca2c41/docs/ux/PARKOUR_STUDIO_REDESIGN_REPORT.md) · [Warm worker](https://github.com/DupuisB/horizon-parkour-rl/commit/75bfb8d) · [Checkpoint picker and launcher](https://github.com/DupuisB/horizon-parkour-rl/commit/89b4bdd)

![Archived Studio screens before and after the course-centered redesign, alongside successful and failed live ghost playback.](figures/studio-history.png)

The ghosts gave the benchmark an uncomfortable reality check. The Overnight actor finished at least once on 24 of 26 development layouts. In the four-course holdout, Helix Spire supplied 241 sampled finishes out of 256 attempts, while Basalt Slalom lost every attempt at its first jump. Lintel Gauntlet stopped all its attempts by jump two. A playback could show which wall the player touched, whether its feet ever left the runway, and how much speed it carried into the next stage. The campaign reports used that same evidence to distinguish low-ceiling contact, wall contact, and late-stage misses. [Overnight and V2 report](../v2-campaign/REPORT.md) · [Razor Cutback recording receipt](../night/studio-final/razor-cutback-miss-04/result.json)

That changed how I read “it solves most courses.” A finish on one course tells you what happened there. If a wall approach always goes wrong two ticks before launch, a score averaged over easier courses will barely show it.

## Give it something better to look at

The shared research policies followed ordered route targets. Clearance observations summarized nearby geometry with probes. V2 added more local clearance around the route. V3 Runway exposed the lip and approach geometry so the actor could distinguish some states that had looked the same under the smaller representation. V4 took the next step. It supplied a target-aligned 3D grid of occupied blocks, plus a compact description of the player's motion. It could learn a spatial pattern instead of relying entirely on the measurements we picked. [Observation source and widths](FIGURES.md#clearance-probes-runway-probes-and-voxel-occupancy) · [Campaign decisions](REPORT_BRIEF.md#chronology-and-rationale)

![Clearance probes, runway features, and the target-aligned voxel grid.](figures/observations-clearance-runway-voxel.png)

The original Sealed V3 protocol had 28 courses in seven families and 100 sampled attempts per course from the original spawn. The matched Clearance actor finished 1,508 of 2,800 sampled trials, V3 Runway finished 1,896, and V4 Voxel later finished 1,986 when it was tested on the same bank and schedule. V4 also finished 16 courses greedily where V3 finished 20. A bigger sampled win came with a smaller deterministic one. The later 404-spawn experiment has its own seeds and attempt counts, which is why the pack keeps both comparisons visible. [Campaign suites and paired trials](QA.md#evaluation-cohorts)

Course construction had its own learning curve. An attractive gap is a design hypothesis. A successful native action trace makes it a playable instance under the tested controls. Diverse Generator V1 broadened the geometry. V2 added frontier gaps, aligned Neos, dense chains, and sparse routes where some necessary physical pads are missing from the ordered targets. For sparse routes the generator needed a witness through those hidden pads and checks on alternative geometry. The preview pack made those designs available to play in Studio. The dataset receipts separately tracked full course identity and block occupancy, since two files can differ while containing the same jump. [Generator design](../../docs/DIVERSE_COURSE_GENERATOR.md) · [Split audit](QA.md#seal-integrity-and-training-exposure)

## The zero-finish trap

Prioritized Level Replay (PLR) decides which courses PPO sees more often. The first version did put more weight on frontier levels. It also left the sampled double-Neo and sparse buckets at zero full finishes. A hard level can generate value error and partial progress without delivering a full successful sequence. The same run also lost a lot of the original Runway actor's Sealed V3 ability. On the matched diverse protocol, sampled Sealed V3 went from 296/448 at the vocabulary-extended warm start to 218/448 under initial PLR, and 161/448 under uniform sampling. A change that looked plausible in the sampler still had to earn its place in the outcome ledger. [Original PLR logs](../diverse-plr/evaluation/episodes.jsonl) · [Recount and limitations](QA.md#zero-finishes-retention-and-tradeoffs)

The next recipes gave the learner a way to practice the actual hard transitions. Behavior cloning learned actions from certified **training** witnesses. Staged starts re-applied part of a witness through the native tick, then handed over the real arrival state, including its motion into the next jump. A KL rehearsal term asked the actor to stay close to its earlier policy on archived V3 **training** states. PPO still learned from its own rollout. Full-route evaluation still began at the serialized spawn. We used the original sealed bank later as a retention check. The 10k recipe passed through a V3 gate, so that bank had already influenced whether the run would proceed. [Training loop and gate evidence](REPORT_BRIEF.md#chronology-and-rationale) · [Exposure audit](QA.md#seal-integrity-and-training-exposure)

![Training loop with PLR, witness behavior cloning, native prefix restoration, and KL rehearsal.](figures/ppo-plr-bc-staged-kl.png)

## Five million runway ticks, then twenty-seven million voxel ticks

The scaled Runway experiment used 1,090 training courses and 5,000,000 policy ticks. The Voxel run started from the original V4 actor and trained on 10,000 courses whose fingerprints and occupancies were disjoint from the evaluation banks. A short gate tested transfer and retention before we committed the longer run. An initial plan for roughly 20M ticks was revised after measuring throughput. The restart used 27,033,600 policy ticks and finished in 3.27 hours, including preparation and dev evaluation. It visited every course in the training pool. A dev scan selected the snapshot at 20,004,864 ticks. We kept both that snapshot and the final endpoint. [Scale and gate report](../../docs/DIVERSE_PLR_RESULTS.md) · [Training receipts](QA.md#seal-integrity-and-training-exposure)

![Development learning curves for 5M Runway and 27M Voxel.](figures/diverse-learning-curves.png)

| Held-out evaluation | 5M Runway | Voxel best-dev | Voxel final |
| --- | ---: | ---: | ---: |
| Sampled solves | 2,375/3,008 | 2,370/3,008 | 2,380/3,008 |
| Greedy solves | 147/188 | 157/188 | 162/188 |
| Sampled solves on unseen occupancy | 2,053/2,464 | 2,005/2,464 | 2,014/2,464 |
| Sampled dense obstacle routes | 60/128 | 90/128 | 92/128 |
| Sampled flat double Neo | 5/128 | 49/128 | 48/128 |
| Sampled sparse route | 26/128 | 0/128 | 0/128 |

The table uses matched attempts and the original 154-course unseen-occupancy definition. The final Voxel checkpoint added five sampled finishes overall, and picked up fifteen greedy courses. Runway kept the sampled lead on unseen occupancy. The comparisons use one training seed and different budgets, pools, and warm starts. They tell us how these checkpoints behave under the same test schedule. [5M raw episodes](../diverse-plr-scale/stage-b-evaluation/episodes.jsonl) · [Best-dev raw episodes](../diverse-voxel-10k/overnight-best-dev-eval/episodes.jsonl) · [Final raw episodes](../diverse-voxel-10k/overnight-final-eval/episodes.jsonl)

![Runway follows stepping stones through a sparse route while Voxel falls after the first ordered landing.](videos/sparse-route.gif)

One greedy attempt from each model. The unmarked pads are gray. Runway made all eight ordered landings on this course. Voxel made one. [MP4](videos/sparse-route.mp4) · [Trajectory and native position traces](trajectories/sparse-route.png)

I keep coming back to the gray pads. The Voxel actor can turn around a wall that used to stop Runway, and it still struggles when the next safe block is only a means to reach a later target. The clip makes that a concrete failure to investigate. I'd start by varying how much of the route is marked, holding the physical course fixed, and looking at which support the actor approaches. Then I'd repeat the comparison across training seeds with the same budget and build a fresh sealed set for the sparse and dense cases that survive. The next good result would be evidence about *where* the extra hint helps and *when* spatial context is enough.

This account covers the repository from the first commit through `89b4bddc256cbe0c85ed57d136b182c077c98035`. The [evidence gallery](GALLERY.md) includes the full benchmark, downloadable animations, annotated trajectories, and Studio recordings. The [research brief](REPORT_BRIEF.md) traces the historical decisions and the [audit](QA.md) records the protocol checks behind the comparisons.
