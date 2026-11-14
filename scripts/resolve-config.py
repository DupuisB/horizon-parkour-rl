#!/usr/bin/env python3
"""Compose a managed experiment YAML declaration and write canonical JSON."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
from best_recording import immutable_bytes
from rl_config import ROOT, resolve


def compose_config(name, overrides=()):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        raise ValueError("invalid configuration name")
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        result = compose(config_name=name, overrides=list(overrides))
    return OmegaConf.to_container(result, resolve=True, throw_on_missing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="name of a YAML declaration in configs/")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("override", nargs="*", help="Hydra overrides such as training.seed=7")
    args = parser.parse_intermixed_args()
    try:
        from hydra.errors import HydraException
        from omegaconf.errors import OmegaConfBaseException
    except ImportError:
        parser.error("use the locked config environment with uv run --project configs --locked")
    try:
        declaration = compose_config(args.name, args.override)
        if declaration.get("status") == "draft":
            raise ValueError(f"{declaration['experiment']} is a draft awaiting an approved component assignment")
        data = resolve(declaration)
        immutable_bytes(args.output, data)
    except (HydraException, OmegaConfBaseException, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
