"""Check the delivered ghosts in the staged Studio client and retain a small receipt."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
sys.path.insert(0, str(ROOT / "tests/graphics"))
import campaign_ghosts_windows as verifier  # noqa: E402


PRESET = PACK / "receipts/studio-void-worldgen.dat"
PRESET_HASH = "4364c6388ef349f6b0a49c9e37da5f45454775ea018e34c2b83a21c254c31fb6"


def verify(bundle, output, client):
    worldgen = PRESET.read_bytes()
    if sha256(worldgen).hexdigest() != PRESET_HASH:
        raise ValueError("The archived Void Parkour World settings changed")

    def open_void_world(command, **kwargs):
        # Seed only the generator settings of the verifier's new disposable save.
        game = Path(command[command.index("--game-dir") + 1])
        world = command[command.index("--world") + 1]
        data = game / "saves" / world / "data/minecraft"
        data.mkdir(parents=True)
        (data / "world_gen_settings.dat").write_bytes(worldgen)
        return subprocess.Popen([word for word in command if word != "--test-terrain"], **kwargs)

    launch = SimpleNamespace(Popen=open_void_world, DEVNULL=subprocess.DEVNULL,
                             CREATE_NO_WINDOW=subprocess.CREATE_NO_WINDOW)
    with patch.object(verifier, "subprocess", launch):
        verifier.verify(SimpleNamespace(
            ghosts=bundle, out=output, client=client, resources=ROOT / "minecraft/resources/26.3",
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="new disposable work directory")
    parser.add_argument("--only", nargs="+", help="select named pairs, defaulting to all")
    parser.add_argument("--client", type=Path, default=ROOT / ".local/windows/target/fast/horizon-client.exe")
    parser.add_argument("--receipt", type=Path, default=PACK / "receipts/studio-playback.json")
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
            shutil.copyfile(trace, bundle / trace.name)
            shutil.copyfile(course, bundle / course.name)
            rows.append({
                "name": trace.stem, "trace": trace.name, "course": course.name,
                "trace_sha256": actor["trace_sha256"], "course_sha256": pair["course_sha256"],
                "verified_ticks": actor["ticks"], "bounds": actor["studio_bounds"],
            })
    (bundle / "manifest.json").write_text(json.dumps({"ghosts": rows}), encoding="utf-8")
    verify(bundle, work / "result", args.client.resolve())
    raw = json.loads((work / "result/summary.json").read_bytes())
    receipt = {
        "client_sha256": raw["client_sha256"], "void_worldgen_sha256": PRESET_HASH,
        "ghosts": [{key: item[key] for key in ("name", "course_id", "first_advance_ticks",
                                             "final_tick", "recorded_ticks")} for item in raw["ghosts"]],
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
