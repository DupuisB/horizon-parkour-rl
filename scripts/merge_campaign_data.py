"""Join independently verified imitation archives with the same observation contract."""

import argparse
from hashlib import file_digest
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from campaign_training import FAMILIES, LAYOUT_WIDTHS, dataset_digest, dump_torch
from overnight_report import write_json


TENSOR_FIELDS = ("observations", "packets", "families", "challenges")


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def contract(config):
    sources = config["runtime"]["source_sha256"]
    native = [digest for path, digest in sources.items() if path.startswith("_native.")]
    if len(native) != 1:
        raise ValueError("a prepared archive must identify its native extension")
    return (config["layout"], config["dev_manifest_sha256"], config["physics"], native[0],
            sources["route_policy.py"], sources["staged.py"])


def read_archive(path):
    config = json.loads((path / "config.json").read_bytes())
    data = torch.load(path / "dataset.pt", map_location="cpu", weights_only=True, mmap=True)
    n = config["label_ticks"]
    width = LAYOUT_WIDTHS[config["layout"]]
    if (data["layout"] != config["layout"] or data["observations"].shape != (n, width)
            or data["observations"].dtype != torch.float32 or data["packets"].shape != (n, 7)
            or data["packets"].dtype != torch.int64 or data["families"].shape != (n,)
            or data["challenges"].shape != (n,) or data["challenges"].dtype != torch.bool
            or data["families"].dtype != torch.int64
            or len(config["source_training"]) != config["witnesses"]):
        raise ValueError(f"tensor archive differs from preparation metadata: {path}")
    return config, data


def join_fields(datasets, directory):
    tensors = {}
    for field in TENSOR_FIELDS:
        parts = [data[field] for data in datasets]
        shape = (sum(len(part) for part in parts), *parts[0].shape[1:])
        destination = torch.from_file(str(directory / f"{field}.bin"), shared=True,
                                      size=prod(shape), dtype=parts[0].dtype).reshape(shape)
        start = 0
        for part in parts:
            destination[start:start + len(part)].copy_(part)
            start += len(part)
        tensors[field] = destination
    return tensors


def merge(inputs, out):
    if len(inputs) < 2:
        raise ValueError("merge requires at least two prepared archives")
    configs, datasets = zip(*(read_archive(path) for path in inputs), strict=True)
    first = configs[0]
    if any(contract(config) != contract(first) for config in configs[1:]):
        raise ValueError("prepared archives differ in development bank, layout or runtime physics")
    rows = [row for config in configs for row in config["source_training"]]
    if len({row["replay_sha256"] for row in rows}) != len(rows):
        raise ValueError("prepared archives contain duplicate replay digests")
    evidence = [{"path": str(path.resolve()), "config_sha256": sha256(path / "config.json"),
                 "dataset_sha256": dataset_digest(path), "label_ticks": config["label_ticks"]}
                for path, config in zip(inputs, configs, strict=True)]
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="merge-tensors-", dir=out) as temporary:
        merged = join_fields(datasets, Path(temporary))
        try:
            merged["layout"] = first["layout"]
            run_counts = torch.bincount(merged["families"], minlength=len(FAMILIES)).tolist()
            config = {**first, "source_training": rows, "witnesses": len(rows),
                      "label_ticks": len(merged["families"]), "challenge_label_ticks": int(merged["challenges"].sum()),
                      "family_label_ticks": dict(zip(FAMILIES, run_counts, strict=True)), "merged_archives": evidence}
            dump_torch(out / "dataset.pt", merged)
        finally:
            del merged
    write_json(out / "config.json", config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = merge(args.input, args.out)
    print(json.dumps({key: config[key] for key in ("witnesses", "label_ticks", "challenge_label_ticks", "merged_archives")}),
          flush=True)


if __name__ == "__main__":
    main()
