"""Bounded native Windows integration. Never launches a client or controls UI."""
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from horizon_training import Controller
from index_runs import INDEX, build_run
import overnight
import process_lock
from overnight_report import read_json, read_rows, run_status, write_json
from reconcile_recordings import inspect_run
from replay_retention import POLICY
from wave1_worker_fixture import WORLD


def wait_for(check, seconds=90):
    deadline = monotonic() + seconds
    while True:
        try:
            result = check()
            if result:
                return result
        except (FileNotFoundError, PermissionError):
            pass
        if monotonic() >= deadline:
            raise TimeoutError("integration condition not reached")
        sleep(0.02)


def verify_resume(base, parent, row):
    from horizon_parkour.ppo import TimedPPO
    from torch.testing import assert_close

    root = base / "runs"
    command = [sys.executable, str(ROOT / "scripts/overnight.py"), "resume", str(parent),
               "--root", str(root), "--checkpoint-ticks", str(row["trained_ticks"]),
               "--steps", "2048", "--seconds", "30"]
    denied = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert denied.returncode == 1 and "--trust-local-archive" in denied.stderr, denied
    assert set(root.iterdir()) == {parent}
    resumed = subprocess.run([*command, "--trust-local-archive"], capture_output=True, text=True, timeout=20)
    assert resumed.returncode == 0, resumed
    child, = set(root.iterdir()) - {parent}

    def child_finished():
        state = run_status(child)
        return None if state["active"] else state

    try:
        final = wait_for(child_finished, 45)
        assert final["status"] == "completed" and final["trained_ticks"] == 2048, final
        assert read_json(child / "config.json")["replay_retention"] == POLICY
        provenance = read_json(child / "provenance.json")
        assert provenance["physics_manifest"] == read_json(parent / "provenance.json")["physics_manifest"]
        assert provenance["initialization"] == "checkpoint_policy_and_adam"
        checkpoints = list(read_rows(child / "checkpoints.jsonl"))
        assert [(r["trained_ticks"], r["model_ticks"]) for r in checkpoints] == [(0, 4096), (2048, 6144)]
        assert final["latest_checkpoint"] == checkpoints[-1]
        for run, checkpoint in [(parent, row), *((child, r) for r in checkpoints)]:
            assert sha256((run / checkpoint["checkpoint"]).read_bytes()).hexdigest() == checkpoint["sha256"]
        original = TimedPPO.load(parent / row["checkpoint"], device="cpu")
        initial = TimedPPO.load(child / checkpoints[0]["checkpoint"], device="cpu")
        assert_close(initial.policy.state_dict(), original.policy.state_dict(), rtol=0, atol=0)
        assert_close(initial.policy.optimizer.state_dict(), original.policy.optimizer.state_dict(), rtol=0, atol=0)
        update, = read_rows(child / "training-updates.jsonl")
        last_parent_update = list(read_rows(parent / "training-updates.jsonl"))[-1]
        assert update["optimized"] and update["optimizer_steps"] > last_parent_update["optimizer_steps"]
        index = {}
        for label, run in (("fresh", parent), ("resumed", child)):
            findings = []
            inspect_run(run, lambda path, status, detail: findings.append((path, status, detail)))
            assert not [finding for finding in findings if finding[1] == "corrupt"], findings
            entry, warnings = build_run(root, run, label)
            assert not warnings, warnings
            assert entry["report"] and entry["latest_checkpoint"]
            assert entry["status"] == ("stopped" if run == parent else "completed")
            assert (root / entry["latest_checkpoint"]).is_file()
            assert len(entry["snapshots"]) == (1 if run == parent else 2), entry
            index[label] = {"entry": entry, "reconciliation": findings}
        subprocess.run([sys.executable, str(ROOT / "scripts/index_runs.py"), "--root", str(root),
                        "--run", f"fresh={parent.name}", "--run", f"resumed={child.name}"],
                       check=True, timeout=20)
        assert read_json(root / INDEX)["runs"] == [value["entry"] for value in index.values()]
        return {"run": str(child), "checkpoints": checkpoints, "optimizer_steps": update["optimizer_steps"],
                "index": index}
    finally:
        if run_status(child)["active"]:
            overnight.request_stop(child)
            wait_for(lambda: not run_status(child)["active"], 45)


def main(base):
    assert os.name == "nt"
    base.mkdir(parents=True)  # Refuse to reuse an experiment.
    (base / "course.json").write_bytes((ROOT / "fixtures/courses/diagonal-jump.json").read_bytes())
    executable, env = overnight.windows_python()
    env["PYTHONPATH"] = str(ROOT / "python")
    fixture = Path(__file__).with_name("wave1_worker_fixture.py")
    controller = Controller(base / "runs", base / "control", WORLD)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                                 ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    handle = None
    run = None
    try:
        launcher = subprocess.run([executable, str(fixture), "controller", str(base)],
                                  env=env, creationflags=subprocess.CREATE_NO_WINDOW,
                                  capture_output=True, text=True, timeout=30)
        assert launcher.returncode == 0, launcher.stdout + launcher.stderr
        run = controller.associated()
        launch = read_json(base / "launch.json")
        ready = read_json(run / "worker.ready")
        handle = kernel.OpenProcess(0x101001, False, ready["pid"])
        assert handle
        info = wait_for(lambda: read_json(run / "process.json"))
        assert info["pid"] == ready["pid"] == launch["pid"]
        assert len(ready["launch_id"]) == 32 and ready["launch_id"] == launch["command"][5]
        image = ctypes.create_unicode_buffer(32768)
        size = ctypes.c_ulong(len(image))
        assert kernel.QueryFullProcessImageNameW(handle, 0, image, ctypes.byref(size))
        assert Path(image.value).resolve() == Path(sys._base_executable).resolve()
        info["os_image"] = image.value
        assert launch["flags"] == 0x01000208
        assert Path(launch["command"][0]).resolve() == Path(sys._base_executable).resolve()
        assert Path(info["prefix"]).resolve() == Path(sys.prefix).resolve()
        assert info["console"] == info["window"] == 0
        args = overnight.parser_for_commands().parse_args([
            "start", "--root", str(base / "runs"), "--course-file", str(base / "course.json")])
        try:
            controller.launch(args, sha256((base / "course.json").read_bytes()).hexdigest())
        except ValueError as error:
            assert "already active" in str(error)
        else:
            raise AssertionError("duplicate worker accepted")
        assert len(list((base / "runs").iterdir())) == 1
        wait_for(lambda: (run / "first-rollout").exists())
        before = read_json(run / "state.json")
        assert before["trained_ticks"] == 2048
        config = read_json(run / "config.json")
        provenance = read_json(run / "provenance.json")
        assert config["replay_retention"] == POLICY
        assert (provenance["action_version"], provenance["observation_version"], provenance["reward_version"]) == (
            5, 4, "m1_goal_distance_v4")
        resources = provenance["physics_manifest"]["sha256"]
        assert {"landing-definitions.json", "block-behaviours.json", "data/minecraft/damage_type/fall.json"} <= resources.keys()
        assert not list(run.glob("physics-*"))
        old_heads = {name: read_json(run / name) for name in ("latest-best.json", "latest-attempt.json")}
        latest = old_heads["latest-attempt.json"]
        assert latest["retired_through"] > 0
        assert not (run / f"attempts/train-{latest['retired_through']:08}.json").exists()
        assert not (run / f"replays/train-{latest['retired_through']:08}.json").exists()
        assert (run / old_heads["latest-best.json"]["trace"]).is_file()
        foreign = Controller(base / "runs", base / "control", "b" * 64)
        assert "No stop sent" in foreign.stop() and not (run / "stop.requested").exists()
        assert Controller(base / "runs", base / "control", WORLD).associated() == run
        (run / "inject.requested").touch()
        wait_for(lambda: (run / "second-rollout").exists())
        after = read_json(run / "state.json")
        assert after["trained_ticks"] == 4096
        assert after["replay_publication"]["status"] == "disabled"
        assert after["replay_publication"]["winerror"] == 1175
        assert "Stop requested" in controller.stop()
        assert kernel.WaitForSingleObject(handle, 30000) == 0
        code = ctypes.c_ulong()
        assert kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 0
        final = run_status(run)
        assert final["status"] == "stopped" and not final["active"]
        assert final["reason"] == "stop requested"
        faults = list(read_rows(run / "faults.jsonl"))
        assert len(faults) == 3 and final["trained_ticks"] > faults[-1]["env_ticks"]
        heads = {}
        for name in ("latest-best.json", "latest-attempt.json"):
            head = read_json(run / name)
            assert head == old_heads[name]
            assert head["trace_sha256"] == sha256((run / head["trace"]).read_bytes()).hexdigest()
            assert head == read_json(run / f"attempts/{head['id']}.json")
            heads[name] = head["episode"]
        for path in (run / "worker.lock", base / "control/active.lock"):
            with path.open("r+b") as lock:
                process_lock.flock(lock, process_lock.LOCK_EX | process_lock.LOCK_NB)
        updates = list(read_rows(run / "training-updates.jsonl"))
        assert updates[-1]["optimizer_steps"] > updates[0]["optimizer_steps"]
        checkpoints = list(read_rows(run / "checkpoints.jsonl"))
        assert checkpoints[-1] == final["latest_checkpoint"]
        checkpoint = run / checkpoints[-1]["checkpoint"]
        assert sha256(checkpoint.read_bytes()).hexdigest() == checkpoints[-1]["sha256"]
        with ZipFile(checkpoint) as archive:
            assert archive.testzip() is None
        from horizon_parkour.ppo import TimedPPO
        model = TimedPPO.load(checkpoint, device="cpu")
        assert model.num_timesteps == 4096 and model.policy.optimizer.state
        journals = {}
        for path in run.glob("*.jsonl"):
            data = path.read_bytes()
            assert not data or data.endswith(b"\n")
            journals[path.name] = len(list(read_rows(path)))
        assert not list(run.rglob("*.tmp*"))
        assert (run / "report.html").exists()
        result = {"run": str(run), "process": info, "launch": launch, "ready": ready,
                  "optimized_ticks": [before["trained_ticks"], final["trained_ticks"]],
                  "optimizer_steps": [r["optimizer_steps"] for r in updates],
                  "faults": faults, "heads": heads, "checkpoint": checkpoints[-1],
                  "status": final["status"], "exit_code": code.value, "journals": journals,
                  "retired_through": latest["retired_through"], "physics_files": len(resources),
                  "resume": verify_resume(base, run, checkpoints[-1])}
        write_json(base / "result.json", result)
        print(json.dumps(result, indent=2))
    finally:
        if run is not None:
            (run / "inject.requested").touch(exist_ok=True)
            (run / "stop.requested").touch(exist_ok=True)
        if handle:
            if kernel.WaitForSingleObject(handle, 30000) != 0:
                kernel.TerminateProcess(handle, 99)
                kernel.WaitForSingleObject(handle, 5000)
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
