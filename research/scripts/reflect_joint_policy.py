"""Fold the original and reflected logits of a trained route actor into a new checkpoint."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.reflection import fold_reflection

from train_report import write_bytes


def reflect_checkpoint(source, output):
    source_bytes = source.read_bytes()
    actor = fold_reflection(JointPolicy.load(BytesIO(source_bytes)))
    buffer = BytesIO()
    actor.save(buffer)
    output_bytes = buffer.getvalue()
    write_bytes(output, output_bytes, replace=False)
    return {"source": str(source.resolve()), "source_sha256": sha256(source_bytes).hexdigest(),
            "checkpoint": str(output.resolve()), "checkpoint_sha256": sha256(output_bytes).hexdigest(),
            "observation_width": actor.observation_width, "hidden_width": actor.hidden_width,
            "action_packets": len(actor.actions), "temperature": actor.temperature}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trained JointPolicy checkpoint")
    parser.add_argument("output", type=Path, help="new JointPolicy checkpoint")
    args = parser.parse_args()
    try:
        report = reflect_checkpoint(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
