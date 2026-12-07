#!/usr/bin/env python3
"""Compose a managed experiment YAML declaration and write canonical JSON."""

import argparse
from hashlib import sha256
from pathlib import Path

from best_recording import immutable_bytes
from rl_config import compose_config, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="name of a YAML declaration in configs/ (e.g. A1, G1)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("override", nargs="*", help="Hydra overrides such as training.seed=7")
    args = parser.parse_intermixed_args()
    try:
        from hydra.errors import HydraException
        from omegaconf.errors import OmegaConfBaseException
    except ImportError:
        parser.error("install Python dependencies with scripts/setup-windows.ps1")
    try:
        declaration = compose_config(args.name, args.override)
        data = resolve(declaration)
        immutable_bytes(args.output, data)
    except (HydraException, OmegaConfBaseException, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
