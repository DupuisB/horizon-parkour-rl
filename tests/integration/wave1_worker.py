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
import overnight
import process_lock
from overnight_report import read_json, read_rows, run_status, write_json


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


def main(base):
    assert os.name == "nt"
    base.mkdir(parents=True)  # Refuse to reuse an experiment.
    (base / "course.json").write_bytes((ROOT / "fixtures/courses/diagonal-jump.json").read_bytes())
    executable, env = overnight.windows_python()
    env["PYTHONPATH"] = str(ROOT / "python")
    fixture = Path(__file__).with_name("wave1_worker_fixture.py")
    controller = Controller(base / "runs", base / "control")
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
        run = controller.latest()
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
        old_heads = {name: read_json(run / name) for name in ("latest-best.json", "latest-attempt.json")}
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
            assert path.read_bytes().endswith(b"\n")
            journals[path.name] = len(list(read_rows(path)))
        assert not list(run.rglob("*.tmp*"))
        assert (run / "report.html").exists()
        result = {"run": str(run), "process": info, "launch": launch, "ready": ready,
                  "optimized_ticks": [before["trained_ticks"], final["trained_ticks"]],
                  "optimizer_steps": [r["optimizer_steps"] for r in updates],
                  "faults": faults, "heads": heads, "checkpoint": checkpoints[-1],
                  "status": final["status"], "exit_code": code.value, "journals": journals}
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
