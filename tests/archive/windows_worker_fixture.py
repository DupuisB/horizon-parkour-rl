"""Headless lifecycle stand-in: production launch/locks, no PPO or game."""
import ctypes
import os
from pathlib import Path
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import overnight
from overnight_report import read_json, write_json


def enclosing_job(breakaway):
    # Only this disposable controller enters the job. Closing its final handle
    # on exit kills any descendants that incorrectly inherited membership.
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                    ("max_ws", ctypes.c_size_t), ("active", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6),
                    ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    limits = Extended()
    limits.basic.flags = 0x2000 | (0x800 if breakaway else 0)  # KILL_ON_JOB_CLOSE, BREAKAWAY_OK
    if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    return job


def stand_in(run, *fds):
    import site
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    attached = (ctypes.c_ulong * 2)()
    write_json(run / "process.json", {
        "pid": os.getpid(), "console": kernel.GetConsoleProcessList(attached, 2),
        "window": kernel.GetConsoleWindow(), "prefix": sys.prefix,
        "executable": sys.executable, "base": sys._base_executable,
        "site": site.getsitepackages(),
        "dependency": __import__("worker_test_dependency").VALUE,
    })
    deadline = monotonic() + 10
    ticks = 0
    while monotonic() < deadline:
        if (run / "crash.requested").exists():
            os._exit(42)
        stopped = (run / "stop.requested").exists()
        write_json(run / "state.json", {
            "status": "stopped" if stopped else "running", "ticks": ticks, "seconds": ticks / 50,
        })
        if stopped:
            return 0
        ticks += 1
        sleep(0.02)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "_windows_worker":
        run = Path(sys.argv[2])
        (run / "entered").touch()
        import process_lock
        original_flock = process_lock.flock
        contentions = 0

        def observed_flock(lock, operation):
            global contentions
            try:
                return original_flock(lock, operation)
            except BlockingIOError:
                contentions += 1
                if contentions == 2:
                    (run / "contended-twice").touch()
                raise

        process_lock.flock = observed_flock
        mode = os.environ.get("WORKER_TEST_MODE")
        if mode == "one-shot":
            process_lock.acquire_until = lambda lock, *_: process_lock.flock(
                lock, process_lock.LOCK_EX | process_lock.LOCK_NB)
        if mode == "fail":
            os._exit(42)
        if mode == "spoof":
            write_json(run / "worker.ready", {"pid": os.getpid(), "launch_id": "old-attempt"})
            sleep(5)
        overnight.worker = stand_in
        sys.exit(overnight.main())
    elif sys.argv[1] in {"controller", "controller-job", "controller-restrictive-job"}:
        import horizon_training
        base = Path(sys.argv[2])
        if sys.argv[1] != "controller":
            job = enclosing_job(sys.argv[1] == "controller-job")
        overnight.__file__ = __file__
        controller = horizon_training.Controller(base / "runs", base / "control")
        launch_info = read_json(base / "launch.json")
        args = overnight.parser_for_commands().parse_args([
            "start-config", launch_info["resolved"], launch_info["config_sha"],
            "--root", str(base / "runs"), "--course-file", launch_info["course"],
        ])
        try:
            controller.launch(args, launch_info["course_sha"], "flat-platform")
        except OSError as error:
            write_json(base / "launch-error.json", {"winerror": error.winerror})
            sys.exit(1)
        write_json(base / "launched.json", str(controller.latest()))
    elif sys.argv[1] == "dependencies":
        import json
        import subprocess
        executable, env = overnight.windows_python()
        code = '''import ctypes, json, sys
import numpy, torch, gymnasium, stable_baselines3
k = ctypes.WinDLL("kernel32", use_last_error=True)
pids = (ctypes.c_ulong * 2)()
print(json.dumps({"prefix": sys.prefix, "console_processes": k.GetConsoleProcessList(pids, 2),
 "console_window": k.GetConsoleWindow(), "numpy": numpy.__version__, "torch": torch.__version__,
 "gymnasium": gymnasium.__version__, "sb3": stable_baselines3.__version__}))
'''
        result = subprocess.run([executable, "-c", code], env=env, creationflags=0x01000208,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)
        assert Path(info["prefix"]) == Path(sys.prefix)
        assert info["console_processes"] == info["console_window"] == 0
        print(json.dumps(info, indent=2))
