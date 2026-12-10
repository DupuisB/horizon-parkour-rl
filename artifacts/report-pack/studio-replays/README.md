# Studio replay bundle

These 48 Action v7 files are learned-policy rollouts from the pinned Horizon tick. Each comparison has a `left` and `right` trace and a matching Course v1 sidecar for each trace. The course bytes, recorded position and outcome were checked against the frozen benchmark and replayed in a fresh native slot. The manifest records checkpoints, attempt keys, hashes, replay dimensions, and the resource snapshot. [Comparison list](../GALLERY.md#native-rollout-comparisons) · [Replay manifest](manifest.json)

Open or create an empty Creative Parkour World in the staged Horizon client. Copy one selected `*.course.json` into the Studio import directory `artifacts/courses/_imports`, then import it with **Use original position**. Leave the route and the surrounding air intact. Both sides use identical course bytes, so one placement serves the pair.

```powershell
.\scripts\launch-minecraft.ps1 -ReplayRoot artifacts/report-pack/studio-replays
```

After placing the course in the loaded world, run these commands in game chat. Choose the replay name without its `.json` suffix.

```text
/parkour replay load flat-double-neo-right
/parkour replay play
/parkour replay pause
```

The two sides can be loaded consecutively or watched side by side in the [video gallery](../GALLERY.md#native-rollout-comparisons). The files record one frame per 20 Hz physics tick. Playback has one initial spawn frame and ends at the actor's native finish, fall, or time limit. Use an empty disposable save for the next comparison if course placement overlaps. [Offscreen Void Parkour World playback receipt](../receipts/studio-playback.json)
