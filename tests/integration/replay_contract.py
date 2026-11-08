"""Publish synthetic feed with the real Python producer, then run the Rust reader."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from best_recording import BestRecording, geometry_hash
from overnight_report import write_json


def main(reader):
    with TemporaryDirectory(prefix="wave1-contract-", dir=ROOT / ".local") as temporary:
        root = Path(temporary)
        run = root / "run-synthetic"
        (run / "replays").mkdir(parents=True)
        definition = (ROOT / "fixtures/courses/diagonal-jump.json").read_bytes()
        course = json.loads(definition)
        (run / "course.json").write_bytes(definition)
        (run / "worker.lock").touch()
        write_json(run / "state.json", {"status": "completed", "ticks": 256, "seconds": 1})
        write_json(run / "config.json", {"course_id": course["id"], "record_attempts": True,
                                         "course_sha256": sha256(definition).hexdigest(),
                                         "geometry_sha256": geometry_hash(course)})
        publisher = BestRecording(run, course, sha256(definition).hexdigest(), record_attempts=True)
        spawn = course["spawn"]
        trace = {"course": course["id"], "action_version": 5, "frames": [
            {"tick": 0, "status": "running", "position": spawn["position"], "yaw": spawn["yaw"],
             "action": None, "heading": None, "crouch": None},
            {"tick": 1, "status": "fell", "position": spawn["position"], "yaw": spawn["yaw"],
             "action": [0, 0, 0, 0], "heading": 3, "crouch": False},
        ]}
        for n in range(1, 33):
            row = {"id": f"train-{n:08}", "stream": "training", "ticks": 1, "status": "fell",
                   "route_progress": 0.25, "reward": -0.175, "env_ticks": n * 8}
            publisher.publish(n, row, trace, best=n == 1)
            publisher.publish(n, row, trace, best=n == 1)  # exact completed retry
        (run / "attempts/train-00000026.json").unlink()
        (run / "replays/train-00000028.json").write_bytes(b"corrupt intermediate")
        subprocess.run([str(reader)], env={**os.environ, "PARKOUR_TRAIN_DIR": str(root)},
                       check=True, timeout=30)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
