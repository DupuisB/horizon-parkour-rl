"""Index the evidence pack from figure and replay manifests."""

from pathlib import Path
import json


PACK = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((PACK / path).read_bytes())


def main():
    figures = read("figures/figure-receipts.json")
    pairs = read("studio-replays/manifest.json")["pairs"]
    lines = [
        "# Horizon Parkour RL evidence gallery", "",
        "Historical cutoff `89b4bddc256cbe0c85ed57d136b182c077c98035`. "
        f"The pack contains {len(figures) + 1} figure sets, {len(pairs)} trajectory sets, "
        f"{len(pairs)} MP4 and GIF pairs, and {2 * len(pairs)} Studio recordings with course sidecars. "
        "Figures and trajectories are available as 300 DPI PNG and SVG.", "",
        "[Engineering blog](BLOG_DRAFT.md) · [Research brief](REPORT_BRIEF.md) · [Factual and visual QA](QA.md) "
        "· [Studio pickup instructions](studio-replays/README.md)", "",
        "## Figures", "",
        "The figure index lists the exact raw source paths and hashes. Keep the original 100-sample "
        "campaign comparisons separate from the matched 16-sample diverse evaluation. PLR V1 and V2 "
        "label the original and upgraded training recipes. Generator V1 and V2 describe course families. "
        "[Figure source index](FIGURES.md) · [Machine-readable figure receipts](figures/figure-receipts.json)", "",
        "| Figure | What to look for | Formats |", "| --- | --- | --- |",
    ]
    for figure in figures:
        title, slug, caption = (figure[key] for key in ("title", "id", "caption"))
        lines.append(f"| {title} | {caption} | [PNG](figures/{slug}.png) · [SVG](figures/{slug}.svg) |")
    lines.extend([
        "| Studio design and in-game ghosts | Before/after course authoring screens and two real "
        "holdout replays show the interface as it evolved and how it exposed failure. "
        "[Capture receipts](receipts/studio-history.json) | [PNG](figures/studio-history.png) "
        "· [SVG](figures/studio-history.svg) |", "",
        "## Native rollout comparisons", "",
        "Each pair uses the same course, serialized spawn, mode, attempt index, and world seed. "
        "These examples were picked by outcome for illustration. The MP4 and GIF show the same "
        "native 20 Hz samples, with short holds at the spawn and end for readability. The plates show the "
        "same geometry and overhead paths, plus height from spawn, horizontal speed, yaw change and takeoffs. "
        "Color identifies the actor. The ordered route and finish are green and gold. "
        "The replay manifest identifies both frozen checkpoints, full episode logs, "
        "trace-file hashes and the original course source for every row. "
        "[Replay manifest](studio-replays/manifest.json) · [Selection and native replay script](scripts/native_trajectories.py)", "",
        "| Comparison and outcome | Media | Course and episode receipts |",
        "| --- | --- | --- |",
    ])
    for pair in pairs:
        slug, title, tip = (pair[key] for key in ("id", "title", "takeaway"))
        left, right = pair["actors"]
        n = pair["stages"]
        outcome = " / ".join(f"{actor['name']} {actor['status']} {actor['landings']}/{n}"
                             for actor in pair["actors"])
        prefix = "../.."  # Episode log and course paths in the manifest are repository-relative.
        files = (f"[MP4](videos/{slug}.mp4) · [GIF](videos/{slug}.gif) · "
                 f"[PNG](trajectories/{slug}.png) · [SVG](trajectories/{slug}.svg)")
        receipts = (f"[Course]({prefix}/{pair['course_source']}) · "
                    f"[Left episodes]({prefix}/{left['episode_log']}) · "
                    f"[Right episodes]({prefix}/{right['episode_log']})")
        lines.append(f"| **{title}**. {tip} {outcome}. | {files} | {receipts} |")
    lines.extend([
        "", "## Studio recordings", "",
        "The two course sidecars in a row contain the same bytes. Use either sidecar to recreate geometry "
        "at the recorded coordinates. [Loading and playback](studio-replays/README.md)", "",
        "| Pair | Left trace and sidecar | Right trace and sidecar |", "| --- | --- | --- |",
    ])
    for pair in pairs:
        assets = [f"[{actor['name']}]({actor['trace']}) · [Course]({actor['course_file']})"
                  for actor in pair["actors"]]
        lines.append(f"| {pair['title']} | {assets[0]} | {assets[1]} |")
    lines.extend([
        "", "## Archaeology and reproducibility", "",
        "- [All reachable commits](receipts/git-commits.tsv) · [Path changes](receipts/git-path-changes.tsv) "
        "· [Deleted and historical docs](receipts/historical-documents.tsv)",
        "- [Local evidence inventory](receipts/local-artifact-inventory.tsv) · "
        "[Evidence checksums](receipts/key-evidence-sha256.tsv) · "
        "[Recounted episode totals](receipts/recounted-episodes.tsv) · "
        "[Matched evaluation keys](receipts/diverse-paired-trials.tsv)",
        "- [Manifest identity audit](receipts/course-manifest-audit.tsv) · "
        "[Cross-split occupancy and fingerprint audit](receipts/course-overlap-audit.tsv)",
        "- [Retrospective Clearance](receipts/matched/clearance/summary.json) · "
        "[Retrospective V2](receipts/matched/v2/summary.json) · "
        "[Retrospective V3 Runway](receipts/matched/v3-runway/summary.json)",
        "- [Offscreen Studio playback receipt](receipts/studio-playback.json)",
        "",
        "Regenerate from the repository root using the pinned Windows environment and original artifact "
        "archive. The three retrospective evaluations are already in this pack. The runner's default mode "
        "creates new output directories, and `--verify-only` checks the delivered rows in place.",
        "", "```powershell",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/matched_benchmark.py --verify-only",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/figure_pack.py",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/studio_history.py",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/native_trajectories.py",
        "$packFFmpeg = (Get-Command ffmpeg).Source",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/render_trajectories.py --ffmpeg $packFFmpeg",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/write_gallery.py",
        r".\.venv\Scripts\python.exe artifacts/report-pack/scripts/qa_assets.py --ffmpeg $packFFmpeg",
        "```",
        "",
        "The generated images and videos travel with the pack. Links into the historical checkpoints and raw "
        "experiment archive resolve in the original workspace. For rendering, the local environment used "
        "Matplotlib, Pillow and FFmpeg 7.1. FFmpeg can also be supplied via `--ffmpeg`, including the bundled "
        "executable from `imageio-ffmpeg==0.6.0`.",
        "",
    ])
    (PACK / "GALLERY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
