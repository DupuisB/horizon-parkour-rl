"""Check report media, format partners, and gallery paths after the pack is built."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from PIL import Image


PACK = Path(__file__).resolve().parents[1]
PNG = ".png"
SVG = ".svg"
MP4 = ".mp4"
GIF = ".gif"
MEDIA_DIRS = {"figures": {PNG, SVG}, "trajectories": {PNG, SVG}, "videos": {MP4, GIF}}
MARKDOWN_LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))")
HTML_LINK = re.compile(r'\b(?:src|href)=["\']([^"\']+)["\']', re.IGNORECASE)


def png_details(path):
    with Image.open(path) as image:
        dpi = image.info.get("dpi")
        if image.format != "PNG" or dpi is None or any(abs(axis - 300) > 0.05 for axis in dpi):
            raise ValueError(f"expected a PNG with 300 dpi on both axes, found {image.format} {dpi}")
        image.load()
        return f"{image.width}×{image.height}, {dpi[0]:.2f} dpi", None


def svg_details(path):
    svg = ElementTree.parse(path).getroot()
    view_box = svg.get("viewBox", "")
    coords = [float(value) for value in re.split(r"[ ,]+", view_box.strip()) if value]
    if svg.tag != "{http://www.w3.org/2000/svg}svg" or len(coords) != 4 or min(coords[2:]) <= 0:
        raise ValueError("expected SVG root with a positive viewBox")
    return f"viewBox {view_box}", None


def gif_details(path):
    with Image.open(path) as image:
        if image.format != "GIF" or image.n_frames < 2:
            raise ValueError("expected an animated GIF")
        intervals = {}
        for index in range(image.n_frames):
            image.seek(index)
            image.load()
            duration = image.info.get("duration")
            intervals[duration] = intervals.get(duration, 0) + 1
        if set(intervals) != {50}:
            raise ValueError(f"expected 50 ms per encoded GIF frame, found {intervals}")
        return f"{image.width}×{image.height}, {image.n_frames} frames at 50 ms", image.n_frames


def mp4_details(path, ffmpeg):
    if ffmpeg is None:
        raise ValueError("ffmpeg unavailable, provide the executable with --ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-vf", "showinfo", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode:
        raise ValueError(f"ffmpeg failed to decode video (exit {result.returncode})")
    rate = re.search(r"config in time_base: (\d+)/(\d+), frame_rate: (\d+)/(\d+)", result.stderr)
    if rate is None:
        raise ValueError("ffmpeg did not report a video time base and frame rate")
    tick_numerator, tick_denominator, rate_numerator, rate_denominator = map(int, rate.groups())
    stamps = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\S+", result.stderr)
    if rate_numerator != 20 * rate_denominator or len(stamps) < 2:
        raise ValueError(f"expected an animated 20 Hz stream, found {rate_numerator}/{rate_denominator} Hz with {len(stamps)} frames")
    start = int(stamps[0][1])
    for index, (decoded_index, timestamp) in enumerate(stamps):
        if int(decoded_index) != index or (int(timestamp) - start) * tick_numerator * 20 != index * tick_denominator:
            raise ValueError(f"frame {index} has a timestamp outside the 20 Hz sequence")
    return f"{len(stamps)} decoded frames on a 20 Hz timestamp grid", len(stamps)


def gallery_paths(gallery):
    markdown = gallery.read_text(encoding="utf-8")
    links = {a or b for a, b in MARKDOWN_LINK.findall(markdown)} | set(HTML_LINK.findall(markdown))
    paths = set()
    broken = []
    for target in sorted(links):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        path = (gallery.parent / unquote(parsed.path)).resolve()
        paths.add(path)
        if not path.exists():
            broken.append(target)
    return paths, broken


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    ffmpeg = str(Path(args.ffmpeg).resolve()) if args.ffmpeg and Path(args.ffmpeg).is_file() else args.ffmpeg
    errors = []
    media = set()
    frames = {}
    for folder, formats in MEDIA_DIRS.items():
        paths = sorted(path for path in (PACK / folder).rglob("*") if path.suffix.lower() in formats and path.is_file())
        if not paths:
            errors.append(f"{folder} has no media")
        media.update(paths)
        for path in paths:
            relative = path.relative_to(PACK)
            for extension in formats - {path.suffix.lower()}:
                if not path.with_suffix(extension).is_file():
                    errors.append(f"{relative} is missing its {extension} partner")
            try:
                if path.suffix.lower() == MP4:
                    details, count = mp4_details(path, ffmpeg)
                else:
                    check = {PNG: png_details, SVG: svg_details, GIF: gif_details}[path.suffix.lower()]
                    details, count = check(path)
                print(f"{relative}: {details}")
                if count is not None:
                    frames[path] = count
            except (ValueError, OSError, ElementTree.ParseError) as error:
                errors.append(f"{relative}: {error}")
    for path, count in frames.items():
        partner = path.with_suffix(GIF)
        if path.suffix.lower() == MP4 and partner in frames and frames[partner] != count:
            errors.append(f"{path.relative_to(PACK)} and its GIF encode different frame totals")
    gallery = PACK / "GALLERY.md"
    if gallery.is_file():
        linked, broken = gallery_paths(gallery)
        errors.extend(f"gallery link is broken: {target}" for target in broken)
        errors.extend(f"gallery omits {path.relative_to(PACK)}" for path in sorted(media - linked))
        print(f"Checked {len(linked)} local gallery targets")
    else:
        errors.append("GALLERY.md has not been generated")
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        raise SystemExit(1)
    print(f"Checked {len(media)} media files")


if __name__ == "__main__":
    main()
