"""Render auditable native pairs as vector plates and frame-accurate animations."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PolyCollection
import numpy as np


PACK = Path(__file__).resolve().parents[1]
PAPER = "#f7f6f0"
PANEL = "#eeedf0"
INK = "#172b39"
MUTED = "#4a5d69"
EDGE = "#a6afb5"
PATHS = ("#a53719", "#00646c")
ROUTE = "#618f6c"
GOAL = "#e3ae43"
BLOCK = {"top": "#c5cbd1", "west": "#9ba8b2", "south": "#aebbc5"}
FPS = 20
INTRO = 8
OUTRO = 24
WIDTH, HEIGHT = 1200, 760
STATUS = {"success": "FINISHED", "fell": "FELL", "truncated": "TIMED OUT", "running": "RUNNING"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": EDGE, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.facecolor": PANEL,
    "svg.fonttype": "none",
})


def vector(point):
    return tuple(point[axis] for axis in "xyz")


def load_checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Replay or course bytes changed: {path}")
    return json.loads(raw)


def load_pair(pack, pair):
    course = load_checked(pack / pair["actors"][0]["course_file"], pair["course_sha256"])
    frames = [load_checked(pack / actor["trace"], actor["trace_sha256"])["frames"] for actor in pair["actors"]]
    for actor, trace in zip(pair["actors"], frames, strict=True):
        if ([frame["tick"] for frame in trace] != list(range(actor["ticks"] + 1))
                or trace[0]["position"] != course["spawn"]["position"]
                or trace[-1]["status"] != actor["status"]):
            raise ValueError(f"Non-native frame sequence or mismatched terminal state: {actor['trace']}")
    return course, frames


def project(points):
    x, y, z = np.asarray(points).T
    return np.column_stack((x - 0.75 * z, 0.43 * x + y + 0.50 * z))


def course_geometry(course):
    blocks = {vector(block["position"]) for block in course["blocks"]}
    origin = np.floor(course["spawn"]["position"])
    start_x, start_y, start_z = course["spawn"]["position"]
    targets = {vector(point) for point in course.get("route", {}).get("targets", [])}
    low, high = (np.array(vector(course["goal"][side])) for side in ("min", "max"))
    ordered = sorted(blocks, key=lambda p: np.dot(p, (-0.75, .6975, -1)))
    bounds = np.ptp(np.array(ordered), axis=0)
    return blocks, ordered, origin, targets, low, high, bounds[2] > bounds[0], (start_x, start_y, start_z)


def draw_course(ax, geometry, positions, isometric):
    blocks, ordered, origin, targets, goal_min, goal_max, transpose, spawn = geometry
    patches, colors = [], []
    top_faces = {}
    if isometric:
        visible_faces = (
            ("south", (0, 0, -1), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))),
            ("west", (-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
            ("top", (0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),
        )
        for point in ordered:
            for face, offset, vertices in visible_faces:
                neighbor = tuple(a+b for a, b in zip(point, offset, strict=True))
                if neighbor in blocks:
                    continue
                is_goal = face == "top" and np.all(goal_min <= point) and np.all(point <= goal_max)
                polygons = project(np.asarray(vertices) + point - origin)
                patches.append(polygons)
                colors.append(GOAL if is_goal else ROUTE if face == "top" and point in targets else BLOCK[face])
        ax.add_collection(PolyCollection(patches, facecolors=colors, edgecolors="#78868d", linewidth=.36))
        view = project
    else:
        for x, y, z in ordered:
            top_faces[x, z] = max(y, top_faces.get((x, z), y))
        for (x, z), y in top_faces.items():
            coord = (z - origin[2], x - origin[0]) if transpose else (x - origin[0], z - origin[2])
            point = x, y, z
            is_goal = np.all(goal_min <= point) and np.all(point <= goal_max)
            color = GOAL if is_goal else ROUTE if point in targets else BLOCK["top"]
            ax.add_patch(Rectangle(coord, 1, 1, facecolor=color, linewidth=.38, edgecolor="#78868d"))

        def view(points):
            return np.asarray(points)[:, [2, 0] if transpose else [0, 2]]

    course_corners = np.concatenate((np.array(ordered) - origin, np.array(ordered) + 1 - origin))
    points = np.concatenate((view(course_corners), *(view(p - origin) for p in positions)))
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((high - low) * .045, .8)
    ax.set(xlim=(low[0] - padding[0], high[0] + padding[0]), ylim=(low[1] - padding[1], high[1] + padding[1]))
    ax.set_aspect("equal", adjustable="box")
    if isometric:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xlabel("Z (blocks)" if transpose else "X (blocks)", labelpad=2, fontsize=8)
        ax.set_ylabel("X (blocks)" if transpose else "Z (blocks)", labelpad=2, fontsize=8)
        ax.tick_params(axis="both", labelsize=7, length=2, pad=2)
    ax.scatter(*view([np.array(spawn)-origin])[0], marker="s", s=26, c=PAPER, edgecolors=INK, zorder=4)
    return [view(p - origin) for p in positions]


def subtitle(pair):
    attempt = "Greedy" if pair["attempt_mode"] == "greedy" else f"Sampled attempt {pair['attempt_index_zero_based'] + 1}"
    suite = "Sealed V3" if pair["split"] == "v3" else "Diverse held-out"
    return f"{suite}  /  {attempt}  /  identical course, spawn, and episode index"


def position_arrays(frames):
    return [np.array([frame["position"] for frame in trace]) for trace in frames]


def top_legend():
    return [
        Line2D([], [], marker="s", linestyle="", color=INK, markerfacecolor=PAPER, label="Spawn"),
        Patch(facecolor=ROUTE, label="Route target"),
        Patch(facecolor=GOAL, label="Finish"),
    ]


def save_plate(path, pair, course, frames):
    fig = plt.figure(figsize=(12.4, 8.5))
    grid = GridSpec(4, 2, figure=fig, left=.090, right=.965, top=.83, bottom=.105,
                    hspace=.42, wspace=.2, height_ratios=(3.9, 1, 1, 1))
    anchors = course_geometry(course)
    positions = position_arrays(frames)
    fig.text(.058, .955, pair["title"], fontsize=22, fontweight="bold", va="top")
    fig.text(.06, .901, subtitle(pair), fontsize=10, color=MUTED)
    for column, isometric in enumerate((True, False)):
        ax = fig.add_subplot(grid[0, column])
        ax.set_title("Voxel geometry · shared camera" if isometric else "Overhead · blocks from spawn cell",
                     loc="left", fontsize=10, fontweight="bold")
        for style, color, track in zip(("--", "-"), PATHS, draw_course(ax, anchors, positions, isometric), strict=True):
            ax.plot(*track.T, linestyle=style, color=color, linewidth=1.8, zorder=5)
            ax.scatter(*track[-1], s=27, marker="o", c=color, edgecolors=PAPER, linewidth=.7, zorder=6)

    height = [p[:, 1] - p[0, 1] for p in positions]
    speed = [np.linalg.norm(np.array([f["velocity"] for f in trace])[:, [0, 2]], axis=1) for trace in frames]
    heading = [np.rad2deg(np.unwrap(np.deg2rad([f["yaw"] for f in trace]))) for trace in frames]
    heading = [value - value[0] for value in heading]
    max_time = max(actor["ticks"] for actor in pair["actors"]) / FPS
    for row, (label, values) in enumerate(zip(("Height Δ (blocks)", "XZ speed (blk/tick)", "Yaw change (°)"),
                                               (height, speed, heading), strict=True), start=1):
        ax = fig.add_subplot(grid[row, :])
        ax.set_xlim(-.01, max_time * 1.02)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=.37, color=EDGE)
        ax.tick_params(labelsize=8)
        if row != 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("From the serialized spawn (seconds, 20 ticks/s)", fontsize=9)
            if max(np.max(np.abs(value)) for value in values) < 2:
                ax.set_ylim(-2, 2)
        for style, color, value, trace in zip(("--", "-"), PATHS, values, frames, strict=True):
            seconds = np.arange(len(value)) / FPS
            ax.plot(seconds, value, color=color, ls=style, linewidth=1.5)
            if row == 1:
                jumps = [tick for tick, record in enumerate(trace) if record["jumped"]]
                ax.scatter(seconds[jumps], value[jumps], marker="^", color=color, s=18, zorder=4)
    actors = [Line2D([], [], color=color, linestyle=style,
                     label=f"{actor['name']}  ·  {STATUS[actor['status']].lower()} "
                           f"{actor['landings']}/{pair['stages']}")
              for color, style, actor in zip(PATHS, ("--", "-"), pair["actors"], strict=True)]
    takeoff = Line2D([], [], marker="^", linestyle="", color=MUTED, label="Takeoff")
    fig.legend(handles=[*actors, *top_legend(), takeoff], loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(.515, .010), fontsize=8.5)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def find_ffmpeg(option):
    candidate = option or os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if candidate:
        return str(Path(candidate).resolve())
    raise RuntimeError("FFmpeg not found. Set FFMPEG_BINARY or pass --ffmpeg.")


def save_animation(ffmpeg, path, pair, course, frames):
    fig = plt.figure(figsize=(WIDTH/100, HEIGHT/100), dpi=100)
    fig.text(.042, .961, pair["title"], va="top", fontsize=23, fontweight="bold")
    fig.text(.044, .901, subtitle(pair), fontsize=10, color=MUTED)
    geometry = course_geometry(course)
    positions = position_arrays(frames)
    tracks, stats = [], []
    for col, (name, color) in enumerate(zip(pair["actors"], PATHS, strict=True)):
        left = .056 + .5 * col
        fig.text(left, .837, name["name"], fontsize=15, fontweight="bold", color=color)
        stats.append(fig.text(left, .805, "", fontsize=9.5, color=MUTED, animated=True))
        for iso, bottom, height in ((True, .472, .300), (False, .126, .290)):
            ax = fig.add_axes((left, bottom, .385, height))
            views = draw_course(ax, geometry, positions, iso)
            ax.set_title("Voxel geometry" if iso else "Overhead", loc="left", fontsize=9, pad=4)
            line, = ax.plot([], [], c=color, lw=1.75, zorder=5, animated=True)
            dot, = ax.plot([], [], marker="o", ls="", ms=6.5, c=color, markeredgecolor=PAPER,
                           markeredgewidth=.9, zorder=6, animated=True)
            tracks.append((ax, views[col], line, dot))
    clock = fig.text(.048, .044, "", fontsize=11, color=INK, fontweight="bold", animated=True)
    fig.text(.947, .045, "20 Hz native rollouts  ·  Terminal pose holds", ha="right", fontsize=9, color=MUTED)
    fig.legend(handles=top_legend(), loc="lower center", bbox_to_anchor=(.51, .035), ncol=3,
               frameon=False, fontsize=8)
    canvas = fig.canvas
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    mp4 = path.with_suffix(".mp4")
    end_tick = max(len(trace) for trace in frames) - 1
    with subprocess.Popen([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgba",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "20", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4),
    ], stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        for frame in range(-INTRO, end_tick + OUTRO + 1):
            tick = max(0, min(frame, end_tick))
            canvas.restore_region(background)
            for ax, view, line, dot in tracks:
                index = min(tick, len(view) - 1)
                line.set_data(*view[:index + 1].T)
                dot.set_data(*view[index:index + 1].T)
                ax.draw_artist(line)
                ax.draw_artist(dot)
            for text, actor, trace in zip(stats, pair["actors"], frames, strict=True):
                index = min(tick, actor["ticks"])
                steps = sum(bool((row["reward_components"] or {}).get("landing")) for row in trace[:index + 1])
                state = STATUS[trace[index]["status"]]
                text.set_text(f"{state}  ·  {steps}/{pair['stages']} landings  ·  tick {index}")
                fig.draw_artist(text)
            clock.set_text(f"{tick/FPS:05.2f} s  /  TICK {tick:03d}")
            fig.draw_artist(clock)
            process.stdin.write(canvas.buffer_rgba())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"FFmpeg video encode failed: {path}")
    plt.close(fig)
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(mp4), "-filter_complex_threads", "1",
        "-filter_complex",
        "[0:v]scale=960:-2:flags=lanczos,split[src][pal];"
        "[pal]palettegen=stats_mode=diff[p];[src][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0", str(path.with_suffix(".gif")),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--plates-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.pack / "studio-replays/manifest.json").read_bytes())
    pairs = [pair for pair in manifest["pairs"] if args.only is None or pair["id"] in args.only]
    if args.only and {p["id"] for p in pairs} != set(args.only):
        parser.error("--only includes an unknown replay pair")
    media = args.pack / "videos"
    plates = args.pack / "trajectories"
    plates.mkdir(exist_ok=True)
    if not args.plates_only:
        media.mkdir(exist_ok=True)
        ffmpeg = find_ffmpeg(args.ffmpeg)
    for pair in pairs:
        print(f"Rendering {pair['id']}", flush=True)
        course, frames = load_pair(args.pack, pair)
        save_plate(plates / pair["id"], pair, course, frames)
        if not args.plates_only:
            save_animation(ffmpeg, media / pair["id"], pair, course, frames)


if __name__ == "__main__":
    main()
