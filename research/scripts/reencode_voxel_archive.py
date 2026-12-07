"""Re-encode the verified v3 imitation archive with target-aligned voxel occupancy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from campaign_exposure import exposure_path
from campaign_training import bytes_at, dataset_digest, dump_torch, runtime_provenance
from horizon_parkour import Resources
from horizon_parkour.research.voxel_observation import PROPRIO_WIDTH, VOXEL_LAYOUT, VOXEL_WIDTH
from multicourse_policy import digest, mirror_course, trace_data
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, positive


def leaf_demonstrations(path, config):
    shards = config.get("merged_archives")
    if shards:
        for shard in shards:
            child = exposure_path(shard["path"])
            data = json.loads(bytes_at(child / "config.json", shard["config_sha256"]))
            if data["label_ticks"] != shard["label_ticks"]:
                raise ValueError(f"archive shard label count changed: {child}")
            yield from leaf_demonstrations(child, data)
    else:
        with (path / "demonstrations.jsonl").open(encoding="utf-8") as stream:
            yield from map(json.loads, stream)


def replay_jobs(path, config):
    offset = 0
    witnesses = config["source_training"]
    pairs = batched(leaf_demonstrations(path, config), 2)
    jobs = []
    for row, (original, mirrored) in zip(witnesses, pairs, strict=True):
        for index, demo in enumerate((original, mirrored)):
            if (demo["replay_sha256"] != row["replay_sha256"] or demo["id"] != row["id"]
                    or demo["family"] != row["family"] or demo["mirrored"] != bool(index)):
                raise ValueError(f"demonstration ledger does not match witness order: {row['id']}")
        if row.get("split") not in ("training", "train") and not row.get("historical_training"):
            raise ValueError(f"non-training witness in archive: {row['id']}")
        counts = (original["label_ticks"], mirrored["label_ticks"])
        jobs.append((row["id"], row["course_file"], row["course_sha256"],
                     row["replay_file"], row["replay_sha256"], offset, counts))
        offset += sum(counts)
    if offset != config["label_ticks"]:
        raise ValueError("demonstration ledger does not span the archived labels")
    return jobs


def map_features(directory, count, mode):
    return (
        np.memmap(directory / "proprio.bin", mode=mode, dtype=np.float32, shape=(count, PROPRIO_WIDTH)),
        np.memmap(directory / "voxels.bin", mode=mode, dtype=np.uint8, shape=(count, VOXEL_WIDTH - PROPRIO_WIDTH)),
    )


def create_storage(directory, count):
    for name, bytes_per_row in (("proprio.bin", PROPRIO_WIDTH * 4),
                                ("voxels.bin", VOXEL_WIDTH - PROPRIO_WIDTH)):
        with (directory / name).open("xb") as output:
            output.truncate(count * bytes_per_row)


def init_worker(snapshot, path, directory, count):
    global resources, labels, proprio, voxels
    torch.set_num_threads(1)
    resources = load_snapshot(Resources, snapshot)
    labels = torch.load(path / "dataset.pt", weights_only=True, mmap=True)["packets"].numpy()
    proprio, voxels = map_features(directory, count, "r+")


def replay(job):
    name, course_path, course_sha, replay_path, replay_sha, offset, counts = job
    raw = bytes_at(exposure_path(course_path), course_sha)
    trace = json.loads(bytes_at(exposure_path(replay_path), replay_sha))
    for flip, count in enumerate(counts):
        course = mirror_course(raw) if flip else raw
        data, _ = trace_data(course, trace, resources, VOXEL_LAYOUT, mirror=bool(flip))
        end = offset + count
        if count:
            if data is None or not np.array_equal(data[1], labels[offset:end]):
                raise ValueError(f"voxel replay labels differ from archive: {name}, mirror={bool(flip)}")
            proprio[offset:end] = data[0][:, :PROPRIO_WIDTH]
            voxels[offset:end] = data[0][:, PROPRIO_WIDTH:]
        elif data is not None:
            raise ValueError(f"unexpected new mirrored replay labels: {name}")
        offset = end


def save_archive(source, output):
    # Serialize in a worker so all Windows memory-map handles close before scratch cleanup.
    archive = torch.load(source / "dataset.pt", weights_only=True, mmap=True)
    dump_torch(output, {
        "layout": VOXEL_LAYOUT, "proprio": torch.from_numpy(proprio), "voxels": torch.from_numpy(voxels),
        "packets": archive["packets"], "families": archive["families"], "challenges": archive["challenges"],
    })


def run(path, dev, out, workers):
    config_bytes = (path / "config.json").read_bytes()
    config = json.loads(config_bytes)
    if digest(dev.read_bytes()) != config["dev_manifest_sha256"]:
        raise ValueError("development suite differs from the archive's audited development split")
    jobs = replay_jobs(path, config)
    count = config["label_ticks"]
    archive = torch.load(path / "dataset.pt", weights_only=True, mmap=True)
    if archive["layout"] != config["layout"] or len(archive["packets"]) != count:
        raise ValueError("archive differs from its preparation metadata")
    out.mkdir(parents=True, exist_ok=False)
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    with physics_snapshot(source) as (snapshot, physics), TemporaryDirectory(dir=out) as scratch:
        if physics != config["physics"]:
            raise ValueError("pinned physics differs from the witness archive")
        directory = Path(scratch)
        create_storage(directory, count)
        with ProcessPoolExecutor(workers, initializer=init_worker,
                                 initargs=(snapshot, path, directory, count)) as pool:
            for i, _ in enumerate(pool.map(replay, jobs, chunksize=4), 1):
                if i % 100 == 0 or i == len(jobs):
                    print(f"re-encoded {i}/{len(jobs)} verified witnesses", flush=True)
            pool.submit(save_archive, path, out / "dataset.pt").result()
    evidence = {"path": str(path.resolve()), "config_sha256": digest(config_bytes),
                "dataset_sha256": dataset_digest(path)}
    write_json(out / "config.json", {**config, "layout": VOXEL_LAYOUT, "runtime": runtime_provenance(),
                                    "reencoded_archive": evidence})
    print(f"preserved {count} labels from {len(jobs)} witnesses", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=positive, default=8)
    args = parser.parse_args()
    run(args.archive, args.dev, args.out, args.workers)
