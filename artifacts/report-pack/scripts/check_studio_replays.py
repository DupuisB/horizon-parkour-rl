"""Check the delivered ghosts in the staged Studio client and retain a small receipt."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
sys.path.insert(0, str(ROOT / "research/scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_campaign_ghosts import replay_bounds  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="new disposable work directory")
    parser.add_argument("--only", nargs="+", help="select named pairs, defaulting to all")
    parser.add_argument("--client", type=Path, default=ROOT / ".local/windows/target/fast/horizon-client.exe")
    args = parser.parse_args()
    work = args.work.resolve()
    bundle = work / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((PACK / "studio-replays/manifest.json").read_bytes())
    pairs = [pair for pair in manifest["pairs"] if args.only is None or pair["id"] in args.only]
    if not pairs or args.only and {pair["id"] for pair in pairs} != set(args.only):
        parser.error("no pairs found or --only contains an unknown ID")
    rows = []
    for pair in pairs:
        for actor in pair["actors"]:
            trace, course = (PACK / actor[key] for key in ("trace", "course_file"))
            bounds = replay_bounds(json.loads(course.read_bytes()), json.loads(trace.read_bytes())["frames"])
            shutil.copyfile(trace, bundle / trace.name)
            shutil.copyfile(course, bundle / course.name)
            rows.append({
                "name": trace.stem, "trace": trace.name, "course": course.name,
                "trace_sha256": actor["trace_sha256"], "course_sha256": pair["course_sha256"],
                "verified_ticks": actor["ticks"], "bounds": bounds,
            })
    (bundle / "manifest.json").write_text(json.dumps({"ghosts": rows}), encoding="utf-8")
    subprocess.run([
        sys.executable, "tests/graphics/campaign_ghosts_windows.py", "--ghosts", str(bundle),
        "--out", str(work / "result"), "--client", str(args.client.resolve()),
    ], check=True, cwd=ROOT)
    raw = json.loads((work / "result/summary.json").read_bytes())
    receipt = {
        "client_sha256": raw["client_sha256"],
        "ghosts": [{key: item[key] for key in ("name", "course_id", "first_advance_ticks",
                                             "final_tick", "recorded_ticks")} for item in raw["ghosts"]],
    }
    (PACK / "receipts/studio-playback.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
