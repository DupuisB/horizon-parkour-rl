"""Add three retrospective rows to the frozen 404-spawn benchmark."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
ROWS = {
    "clearance": ("night/frozen/policy.pt", "clearance",
                  "7d124ea8d0568b82eeb01916f7b633319cf96bfe77d66910b66bb9db94852aca"),
    "v2": ("v2-campaign/frozen/candidate.pt", "clearance_3d_route",
           "02230382023b06c4381205f215f112b68a94a69ad397732b95ed34803da66add"),
    "v3-runway": ("v3-campaign/frozen/candidate.pt", "clearance_3d_runway",
                  "752489aa242a033d22614c1ac1844a5af4ce98540c2249e0b09c9a5da7e87cab"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HORIZON_RESOURCES", str(ROOT / "minecraft/resources/26.3"))
    for key in args.rows:
        actor, layout, checksum = ROWS[key]
        actor_path = ROOT / "artifacts" / actor
        with actor_path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Frozen actor changed: {actor_path}")
        command = [
            sys.executable, "research/run.py", "evaluate_diverse_ppo",
            "--dataset", "artifacts/diverse-plr/dataset",
            "--v3-suite", "artifacts/v3-campaign/sealed/suite.json",
            "--checkpoint", actor_path.relative_to(ROOT).as_posix(), "--layout", layout,
            "--seed", "70123", "--samples", "16", "--slots", "16",
            "--out", f"artifacts/report-pack/receipts/matched/{key}",
        ]
        if args.verify_only:
            command.append("--verify-only")
        print(f"Running {key} ({'receipt verification' if args.verify_only else 'native evaluation'})", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
