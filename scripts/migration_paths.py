"""Resolve known historical Linux locations without editing archive metadata."""
import os
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

def historical_path(value):
    text = str(value)
    if os.name != "nt" or not text.startswith("/home/ben/experiments/"):
        return Path(value)
    path = PurePosixPath(text)
    if ".." in path.parts:
        raise ValueError("historical path contains traversal")
    rel = path.relative_to("/home/ben/experiments")
    if rel.parts[:3] == ("horizon-parkour-rl", ".local", "m8a0") and len(rel.parts) > 3 and rel.parts[3] == "resources-26.3":
        in_repo = ROOT / "minecraft/resources/26.3"
        base = in_repo if in_repo.exists() else ROOT.parent / "resources/26.3"
        return base / Path(*rel.parts[4:])
    if rel.parts[:3] == ("horizon-parkour-rl", ".local", "m7a-graphics"):
        return ROOT.parent / "resources/m7a-graphics" / Path(*rel.parts[3:])
    if rel.parts[0] not in ("horizon-parkour-rl", "horizon", "horizon-rl-baseline"):
        raise ValueError("historical path is outside migrated repositories")
    if rel.parts[0] == "horizon" and (ROOT / "minecraft/horizon").exists():
        return ROOT / "minecraft/horizon" / Path(*rel.parts[1:])
    return ROOT.parent / Path(*rel.parts)
