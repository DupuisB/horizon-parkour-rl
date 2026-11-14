"""Publish synthetic feed with the real Python producer, then run the Rust reader."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from best_recording import BestRecording, geometry_hash
from overnight_report import write_json
from replay_retention import ManagedRecordings, POLICY


def publish(root, name, world, fixture, count, *, managed=False, ordered=False, held=False):
    run = root / name
    (run / "replays").mkdir(parents=True)
    definition = (ROOT / "fixtures/courses" / fixture).read_bytes()
    course = json.loads(definition)
    if ordered:
        course["route"] = {"version": 1, "targets": [block["position"] for block in course["blocks"][2:-1]]}
        definition = json.dumps(course).encode("utf-8")
    digest = sha256(definition).hexdigest()
    (run / "course.json").write_bytes(definition)
    (run / "worker.lock").touch()
    write_json(run / "state.json", {"status": "completed", "ticks": count * 8, "seconds": 1})
    config = {"course_id": course["id"], "record_attempts": True, "course_sha256": digest,
              "geometry_sha256": geometry_hash(course)}
    if ordered:
        config.update(reward_version="m1_ordered_route_v1", action_version=3, observation_version=2)
    if held:
        config.update(reward_version="native_sparse_v1", action_version=7, observation_version=6)
    if managed:
        config["replay_retention"] = POLICY
        publisher = ManagedRecordings(run, course, digest, POLICY, record_attempts=True)
        publisher.start()
    else:
        publisher = BestRecording(run, course, digest, record_attempts=True)
    write_json(run / "config.json", config)
    if world:
        write_json(run / "save-association.json", {"run": name, "world_id": world, "course_sha256": digest})
        write_json(root / "control" / f"world-{world}.json", name)
    spawn = course["spawn"]
    trace = {"course": course["id"], "action_version": 5, "frames": [
        {"tick": 0, "status": "running", "position": spawn["position"], "yaw": spawn["yaw"],
         "action": None, "heading": None, "crouch": None},
        {"tick": 1, "status": "fell", "position": spawn["position"], "yaw": spawn["yaw"],
         "action": [0, 0, 0, 0], "heading": 3, "crouch": False},
    ]}
    if ordered:
        trace["action_version"] = 3
        for frame in trace["frames"]:
            del frame["crouch"]
        trace["frames"][1]["heading"] = 0
    if held:
        trace["action_version"] = 7
    for n in range(1, count + 1):
        row = {"id": f"train-{n:08}", "stream": "training", "ticks": 1, "status": "fell",
               "route_progress": 0.25, "reward": -0.175, "env_ticks": n * 8}
        if managed and n == count - 4:
            with patch("replay_retention.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                assert publisher.publish(n, row, trace, best=False) == (False, False)
        else:
            publisher.publish(n, row, trace, best=n == 1)
            if not managed:
                publisher.publish(n, row, trace, best=n == 1)  # exact completed retry
    return run


def main(reader):
    with TemporaryDirectory(prefix="wave2-contract-", dir=ROOT / ".local") as temporary:
        root = Path(temporary)
        control = root / "control"
        control.mkdir()
        env = {**os.environ, "PARKOUR_TRAIN_DIR": str(root), "PARKOUR_TRAIN_CONTROL": str(control)}
        legacy = publish(root, "run-synthetic", "a" * 64, "diagonal-jump.json", 32)
        (legacy / "attempts/train-00000026.json").unlink()
        (legacy / "replays/train-00000028.json").write_bytes(b"corrupt intermediate")
        write_json(control / "latest.json", legacy.name)
        subprocess.run([str(reader), "legacy"], env=env, check=True, timeout=30)

        run = publish(root, "run-managed", "a" * 64, "diagonal-jump.json", 2000, managed=True)
        other = publish(root, "run-other-save", "b" * 64, "flat-platform.json", 2)
        orphan = publish(root, "run-unassociated", None, "flat-platform.json", 1)
        write_json(control / "latest.json", orphan.name)
        assert not (run / "attempts/train-00001968.json").exists()
        assert not (run / "replays/train-00001968.json").exists()
        assert (run / "replays/train-00000001.json").is_file()
        assert len(list((run / "attempts").glob("*.json"))) == 32  # 31 recent and pinned Best
        subprocess.run([str(reader), "managed"], env=env, check=True, timeout=30)
        (run / "attempts/train-00001997.json").unlink()
        (run / "replays/train-00001998.json").write_bytes(b"corrupt managed intermediate")
        write_json(control / "latest.json", other.name)
        subprocess.run([str(reader), "damaged"], env=env, check=True, timeout=30)

        publish(root, "run-ordered", "a" * 64, "six-jump.json", 2, managed=True, ordered=True)
        subprocess.run([str(reader), "ordered"], env=env, check=True, timeout=30)
        publish(root, "run-held", "a" * 64, "flat-platform.json", 2, managed=True, held=True)
        subprocess.run([str(reader), "held"], env=env, check=True, timeout=30)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
