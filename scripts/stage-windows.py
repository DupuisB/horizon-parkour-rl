"""Stage the pinned client and native mod; never edit the reference checkout."""
from pathlib import Path
import os
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PIN = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
WORK = ROOT / ".local/windows"
SOURCE = WORK / f"horizon-{PIN}"

def copy(source, destination):
    data = source.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_bytes() != data:
        destination.write_bytes(data)

def resolve_horizon():
    override = os.environ.get("HORIZON_DIR")
    if override:
        return Path(override)
    in_repo = ROOT / "minecraft/horizon"
    if in_repo.exists():
        return in_repo
    return ROOT.parent / "horizon"

WORK.mkdir(parents=True, exist_ok=True)
if not SOURCE.exists():
    archive = WORK / "source.tar"
    subprocess.run(["git", "-C", str(resolve_horizon()), "archive", PIN, "--output", str(archive)], check=True)
    SOURCE.mkdir()
    with tarfile.open(archive) as file:
        file.extractall(SOURCE, filter="data")
    archive.unlink()
env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(WORK)}
def patch_bytes(patch):
    return patch.read_bytes().replace(b"\r\n", b"\n")

def applied(patch):
    return subprocess.run(["git", "apply", "--reverse", "--check", "-"],
                          cwd=SOURCE, env=env, input=patch_bytes(patch),
                          capture_output=True).returncode == 0

patch_root = ROOT / "native/parkour-ai"
patches = [patch_root / name for name in ("local-owner.patch", "world-save.patch", "ghost-avatar.patch")]
origin = patch_root / "studio-origin.patch"
# The origin patch extends hunks from the first preset patch, so the older
# hunks no longer reverse cleanly once both are present.
if not applied(origin):
    patches.extend((patch_root / "studio-worlds.patch", origin))
changed = False
for patch in patches:
    if not applied(patch):
        subprocess.run(["git", "apply", "-"], cwd=SOURCE, env=env,
                       input=patch_bytes(patch), check=True)
        changed = True
if changed:
    build_rs = SOURCE / "crates/horizon-client/build.rs"
    build_rs.write_bytes(build_rs.read_bytes())
files = [*patch_root.glob("*.rs"), *patch_root.glob("*.json")]
files += [ROOT / f"src/{name}.rs" for name in ("authoring", "course", "replay")]
files += [ROOT / f"fixtures/courses/{name}.json" for name in ("six-jump", "ceiling-two-jump")]
for file in files:
    copy(file, SOURCE / "crates/horizon-client/src" / file.name)
copy(ROOT / "rl-config/src/lib.rs", SOURCE / "crates/horizon-client/src/resolved_config.rs")
# Preserve the relative include used by the shared config validator.
reward_parameters = Path("python/horizon_parkour/reward_parameters.json")
copy(ROOT / reward_parameters, SOURCE / "crates" / reward_parameters)
for file in (ROOT / "native/parkour-windows-files").rglob("*"):
    if file.is_file() and "target" not in file.parts:
        copy(file, SOURCE / "parkour-windows-files" / file.relative_to(ROOT / "native/parkour-windows-files"))
p = SOURCE / "crates/horizon-client/Cargo.toml"
s = p.read_text(encoding="utf-8")
if 'parkour-windows-files =' not in s:
    s = s.replace("[target.'cfg(windows)'.dependencies]", "[target.'cfg(windows)'.dependencies]\nparkour-windows-files = { path = \"../../parkour-windows-files\" }")
    p.write_bytes(s.encode())
p = SOURCE / "Cargo.lock"
s = p.read_text(encoding="utf-8")
if 'name = "parkour-windows-files"' not in s:
    start = s.index('name = "horizon-client"\n')
    pos = s.index('dependencies = [\n', start) + len('dependencies = [\n')
    s = s[:pos] + ' "parkour-windows-files",\n' + s[pos:]
    s += '\n[[package]]\nname = "parkour-windows-files"\nversion = "0.1.0"\ndependencies = [\n "windows-sys 0.61.2",\n]\n'
    p.write_bytes(s.encode())
print(SOURCE)
