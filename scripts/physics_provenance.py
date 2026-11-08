"""Materialize the pinned headless loader's effective prepared inputs."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
import os
from pathlib import Path, PureWindowsPath
import stat
from struct import Struct
from tempfile import TemporaryDirectory

from safe_files import open_local_file

LEGACY_FILES = ("horizon-resources.json", "attributes.json", "movement-properties.nbt",
                "gameplay-facts.json", "cached-collision.nbt", "block-tags.json")
REQUIRED_FILES = (*LEGACY_FILES, "facts.json", "block-behaviours.json", "landing-definitions.json",
                  "damage-catalog.json", "player-float-ids.json")
DAMAGE_FOLDERS = ("damage_type", "tags/damage_type")
PACK_HEADER = Struct("<8sIIQQQ")
PACK_ENTRY = Struct("<IIQQ")


def canonical_bytes(root):
    path = str(root)
    if os.name == "nt":
        path = os.path.realpath("\\\\?\\" + path)
    return os.fsencode(path)


def packed_index(file, root, manifest):
    """Horizon HZDATA v2. Stale/invalid packs fall back to loose resources."""
    header = file.read(PACK_HEADER.size)
    if len(header) != PACK_HEADER.size:
        return {}
    magic, version, count, root_size, manifest_size, names_size = PACK_HEADER.unpack(header)
    canonical = canonical_bytes(root)
    if ((magic, version) != (b"HZDATA\0\0", 2) or root_size != len(canonical)
            or manifest_size != len(manifest)):
        return {}

    def padded(size):
        return (size + 7) & ~7

    index_size = PACK_ENTRY.size * count
    start = PACK_HEADER.size + padded(root_size) + padded(manifest_size)
    end = start + index_size + padded(names_size)
    size = file.seek(0, 2)
    if end > size:
        return {}
    if index_size + names_size > 32 * 1024 * 1024:
        raise ValueError("prepared resource index exceeds the managed snapshot limit")
    file.seek(PACK_HEADER.size)
    if (file.read(padded(root_size))[:root_size] != canonical
            or file.read(padded(manifest_size))[:manifest_size] != manifest):
        return {}
    index = file.read(index_size)
    names = file.read(names_size)
    if len(index) != index_size or len(names) != names_size:
        raise ValueError("prepared resource changed during snapshot")
    try:
        names.decode("utf-8")
        entries = {}
        previous = ""
        for offset, length, data, size_bytes in PACK_ENTRY.iter_unpack(index):
            if offset + length > len(names) or data + size_bytes > size:
                return {}
            name = names[offset:offset + length].decode("utf-8")
            if name <= previous:
                return {}
            entries[name] = (data, size_bytes)
            previous = name
        return entries
    except UnicodeDecodeError:
        return {}


def read_bytes(path):
    with open_local_file(path) as file:
        return file.read()


def directory(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"link in physics resource tree: {path}")
    return stat.S_ISDIR(info.st_mode)


def loose_damage_files(folder):
    if directory(folder):
        for entry in folder.iterdir():
            if directory(entry):
                yield from loose_damage_files(entry)
            elif entry.suffix == ".json":
                yield entry


@contextmanager
def physics_snapshot(root, *, scratch=None):
    root = Path(root).resolve(strict=True)
    with TemporaryDirectory(prefix="physics-", dir=scratch) as temporary, ExitStack() as stack:
        snapshot = Path(temporary)
        files = {}

        def put(name, data):
            # Packed names are data, never paths supplied directly to a writer.
            parts = name.split("/")
            if any(not part or part in (".", "..") or part.endswith((" ", "."))
                   or PureWindowsPath(part).is_reserved()
                   or any(char in part for char in "\\:\0") for part in parts):
                raise ValueError(f"invalid effective physics resource name: {name}")
            target = snapshot.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(data)
            files[name] = sha256(data).hexdigest()

        manifest = read_bytes(root / "horizon-resources.json")
        put("horizon-resources.json", manifest)
        for name in REQUIRED_FILES[1:]:
            put(name, read_bytes(root / name))
        try:
            tags = read_bytes(root / "damage-tags.json")
        except FileNotFoundError:
            pass
        else:
            put("damage-tags.json", tags)

        index = {}
        if "HORIZON_NO_DATA_FILE" not in os.environ:
            try:
                pack = stack.enter_context(open_local_file(root / "horizon-data.bin"))
            except FileNotFoundError:
                pass
            else:
                index = packed_index(pack, root, manifest)

        data_dir = root / "data"
        if directory(data_dir):
            for namespace in sorted(data_dir.iterdir()):
                if not directory(namespace):
                    continue
                for kind in DAMAGE_FOLDERS:
                    folder = namespace / kind
                    if kind.startswith("tags/") and not directory(namespace / "tags"):
                        # Packed folders need only the namespace on disk.
                        loose_folder = False
                    else:
                        loose_folder = True
                    prefix = folder.relative_to(root).as_posix() + "/"
                    packed = [name for name in index if name.startswith(prefix)]
                    if packed:
                        for name in packed:
                            if name.endswith(".json"):
                                offset, length = index[name]
                                pack.seek(offset)
                                data = pack.read(length)
                                if len(data) != length:
                                    raise ValueError("prepared resource changed during snapshot")
                                put(name, data)
                    elif loose_folder:
                        for path in loose_damage_files(folder):
                            put(path.relative_to(root).as_posix(), read_bytes(path))
        yield snapshot, {"schema": 1, "loader": "horizon-headless-projected-v1", "sha256": dict(sorted(files.items()))}

def load_snapshot(loader, snapshot):
    # Only the worker's synchronous native construction consults the path.
    # Prevent lookup of a prepared pack in an ancestor of the private snapshot.
    previous = os.environ.get("HORIZON_NO_DATA_FILE")
    os.environ["HORIZON_NO_DATA_FILE"] = "1"
    try:
        return loader(snapshot)
    finally:
        if previous is None:
            del os.environ["HORIZON_NO_DATA_FILE"]
        else:
            os.environ["HORIZON_NO_DATA_FILE"] = previous
