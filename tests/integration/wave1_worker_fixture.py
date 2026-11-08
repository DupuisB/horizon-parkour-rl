"""Real PPO through production Windows launch; only fault/phase probes are added."""
import ctypes
import os
from pathlib import Path
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import overnight
from overnight_report import read_json, write_json

WORLD = "a" * 64


def wait_for(path):
    deadline = monotonic() + 20
    while not path.exists():
        if monotonic() >= deadline:
            raise TimeoutError(f"integration observer did not release {path}")
        sleep(0.01)


if __name__ == "__main__":
    if sys.argv[1] == "controller":
        import horizon_training
        base = Path(sys.argv[2])
        original = overnight.subprocess.Popen

        def capture(command, **kwargs):
            child = original(command, **kwargs)
            write_json(base / "launch.json", {"pid": child.pid, "command": command,
                                               "flags": kwargs["creationflags"]})
            return child

        overnight.__file__ = __file__
        overnight.subprocess.Popen = capture
        args = overnight.parser_for_commands().parse_args([
            "start", "--root", str(base / "runs"), "--course-file", str(base / "course.json"),
            "--record-attempts", "--seconds", "60", "--steps", "6144", "--eval-samples", "2",
            "--episode-ticks", "16",
        ])
        controller = horizon_training.Controller(base / "runs", base / "control", WORLD)
        print(controller.launch(args, overnight.sha256((base / "course.json").read_bytes()).hexdigest()))
    elif sys.argv[1] == "_windows_worker":
        run = Path(sys.argv[2])
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetConsoleWindow.restype = ctypes.c_void_p
        pids = (ctypes.c_ulong * 2)()
        write_json(run / "process.json", {"pid": os.getpid(), "prefix": sys.prefix,
                                          "executable": sys.executable, "base": sys._base_executable,
                                          "console": kernel.GetConsoleProcessList(pids, 2),
                                          "window": kernel.GetConsoleWindow() or 0})
        # Match production's thread setup before importing Torch.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        original_worker = overnight.worker

        def instrumented_worker(run, *fds):
            # Production acknowledges readiness before Torch imports. Preserve it.
            import best_recording
            import overnight_train
            replace = best_recording.windows_replace
            state = overnight_train.History.state

            def injected(source, destination, backup=None):
                if destination.name == "latest-attempt.json" and (run / "inject.requested").exists():
                    with (run / "faults.jsonl").open("a", encoding="utf-8") as file:
                        import json
                        file.write(json.dumps({"env_ticks": read_json(source)["env_ticks"], "winerror": 1175}) + "\n")
                    raise ctypes.WinError(1175)
                return replace(source, destination, backup)

            def observed(history, *args, **kwargs):
                state(history, *args, **kwargs)
                if history.trained_ticks == 2048:
                    (run / "first-rollout").touch()
                    wait_for(run / "inject.requested")
                elif history.trained_ticks >= 4096:
                    (run / "second-rollout").touch()
                    wait_for(run / "stop.requested")

            best_recording.windows_replace = injected
            overnight_train.History.state = observed
            return original_worker(run, *fds)

        overnight.worker = instrumented_worker
        sys.exit(overnight.main())
