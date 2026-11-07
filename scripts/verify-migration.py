"""Recheck copied historical data without rewriting it."""
from hashlib import file_digest
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[2]
manifest = json.loads((root / "migration/data-manifest.json").read_text(encoding="utf-8"))
def verify(row):
    path = root / row["destination"]
    with path.open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != row["sha256"]:
        raise ValueError(f"Migration checksum mismatch: {path}")
    return 1

with ThreadPoolExecutor(max_workers=16) as pool:
    for count, _ in enumerate(pool.map(verify, manifest["files"]), 1):
        if count % 5000 == 0:
            print(f"Checked {count} historical files", flush=True)
print(f"Verified {len(manifest['files'])} historical files; {len(manifest['excluded'])} build/cache entries excluded.")
