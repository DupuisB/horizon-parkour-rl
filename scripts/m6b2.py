#!/usr/bin/env python3
"""Run and evaluate the predeclared M6b2 and M6b3 native landing continuations."""

import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import runpy
from time import perf_counter

# These helpers also pin the CPU math libraries before importing NumPy or Torch.
GENERAL = runpy.run_path(str(Path(__file__).with_name("evaluate-generalization.py")))
LANDING, TRAINER = GENERAL["LANDING"], GENERAL["TRAINER"]

import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file
import torch

from horizon_parkour import ACTION_SIZES, OBSERVATION_WIDTH, ParkourBatch, Resources
from horizon_parkour.ppo import ParkourVecEnv, evaluate as evaluate_batch, evaluate_policy, make_batch

ROOT, FROZEN = TRAINER["ROOT"], TRAINER["FROZEN"]
SOURCE = ROOT / "experiments/m6a6-evidence"
PLAN = ROOT / "experiments/m6b2-plan"
COMPARISON = ROOT / "experiments/m6b3.json"
START, BUDGET, WINDOW = 262_144, 131_072, 16_384
WITNESSES_SHA256 = "41351ffcf1412c498f2eadb826b90a5370303e04fa89c2012bd2c4566a7b3f43"
# Strata give coverage of each reachable gap, both short and long runways,
# and three lateral displacement magnitudes among the fixed-yaw witnesses.
STRATA = (
    (1, 0, "shortest"), (1, 0, "longest"), (2, 0, "shortest"), (3, 0, "longest"),
    (1, -1, "shortest"), (2, -3, "shortest"), (3, -1, "shortest"), (4, -2, "shortest"),
)
read_json, write_json, digest = (TRAINER[key] for key in ("read_json", "write_json", "digest"))
load_courses = TRAINER["load_courses"]


def witness_actions(actions, yaw, max_ticks):
    if not 0 < len(actions) <= max_ticks:
        return None
    rows = []
    for a in actions:
        if (a["yaw"] not in (None, yaw) or a["sneak"]
                or (a["forward"] and a["backward"]) or (a["left"] and a["right"])):
            return None
        rows.append([int(a["forward"]) + 2 * int(a["backward"]),
                     int(a["left"]) + 2 * int(a["right"]), int(a["jump"]), int(a["sprint"])])
    return rows


def select_cases(cases, witnesses, original_id, max_ticks):
    # All generated spawns in this benchmark face +Z. Replay checks the
    # selected exports against their actual spawn yaw as well.
    candidates = [case for case in cases if case["id"] != original_id
                  and witness_actions(witnesses[case["id"]], 0, max_ticks) is not None]
    selected = []
    for gap, shift, runway in STRATA:
        sign = 1 if runway == "shortest" else -1
        choices = [c for c in candidates if c["course"]["gap"] == gap and c["course"]["shift_x"] == shift]
        if not choices:
            raise ValueError(f"no compatible training witness in stratum {gap}, {shift}, {runway}")
        case = min(choices, key=lambda c: (sign * c["spawn_to_edge_z"], c["id"]))
        selected.append({**case, "runway_priority": runway})
        candidates = [c for c in candidates if c["geometry_sha256"] != case["geometry_sha256"]]
    return selected


def select(output, resources, exporter):
    manifest, witnesses_path = (FROZEN / name for name in ("manifest.jsonl", "witnesses.jsonl"))
    if digest(manifest) != TRAINER["MANIFEST_SHA256"] or digest(witnesses_path) != WITNESSES_SHA256:
        raise ValueError("frozen manifest or witness digest differs")
    cases = [r["case"] for r in map(json.loads, manifest.read_text().splitlines()) if r["split"] == "training"]
    if len(cases) != 160:
        raise ValueError("expected 160 frozen training courses")
    ids = {c["id"] for c in cases}
    witnesses = {r["id"]: r["actions"] for r in map(json.loads, witnesses_path.read_text().splitlines())
                 if r["id"] in ids}
    prior = read_json(SOURCE / "config.json")
    original, = prior["training_ids"]
    selected = select_cases(cases, witnesses, original, prior["episode"]["max_ticks"])
    config = {**prior, "training_ids": [c["id"] for c in selected], "slots_per_course": 1,
              "total_timesteps": BUDGET}
    # This experiment uses the separate, predeclared inference protocol below.
    del config["eval_episodes_per_course"], config["eval_interval"]
    courses = load_courses(config, exporter)
    for case in selected:
        cid = case["id"]
        yaw = json.loads(courses[cid])["spawn"]["yaw"]
        actions = witness_actions(witnesses[cid], yaw, config["episode"]["max_ticks"])
        if actions is None or len(actions) != case["landing"]["ticks"]:
            raise ValueError(f"stored witness is incompatible with native v1: {cid}")
        with closing(make_batch([cid], courses, config, resources)) as batch:
            rows = iter(actions)
            result = evaluate_batch(
                batch, [cid], lambda _obs: np.array([next(rows)]), GENERAL["WORLD_SEED"],
            )
        if result["outcomes"] != {"success": 1} or result["mean_length"] != len(actions) or result["mean_return"] != 1:
            raise ValueError(f"v1 witness failed native landing replay: {cid}")
        case["v1_replay"] = {"ticks": len(actions), "trace_sha256": result["trace_sha256"]}
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(output / "selection.json", {
        "schema": 1, "split": "training", "manifest_sha256": TRAINER["MANIFEST_SHA256"],
        "witnesses_sha256": WITNESSES_SHA256, "excluded_original_course": original,
        "rule": "Use strata in order; choose the required runway extreme, then ascending course ID. "
                "Exclude the original course and already assigned geometry. Require a stored witness "
                "using v1 inputs at fixed yaw within 40 ticks, and verify its native landing.",
        "witness_world_seed": GENERAL["WORLD_SEED"], "slots": selected,
    })


def configuration(rollout_comparison=False):
    config = read_json(PLAN / "config.json")
    selection = read_json(PLAN / "selection.json")
    prior = read_json(SOURCE / "config.json")
    del prior["eval_episodes_per_course"], prior["eval_interval"]
    ids = [c["id"] for c in selection["slots"]]
    if (len(set(ids)) != 8 or len({c["geometry_sha256"] for c in selection["slots"]}) != 8
            or config != {**prior, "training_ids": ids, "slots_per_course": 1, "total_timesteps": BUDGET}):
        raise ValueError("expected the predeclared eight-course continuation with unchanged PPO settings")
    if not rollout_comparison:
        return config
    source_rollout = len(prior["training_ids"]) * prior["slots_per_course"] * prior["ppo"]["n_steps"]
    n_steps, remainder = divmod(source_rollout, len(ids))
    comparison = read_json(COMPARISON)
    if remainder or comparison != {**config, "ppo": {**config["ppo"], "n_steps": n_steps}}:
        raise ValueError("the comparison must restore the source rollout size by changing only n_steps")
    return comparison


class CourseTrainingEnv(ParkourVecEnv):
    """Count native synchronous steps and completed episodes in construction order."""

    def __init__(self, batch, ids):
        self.course_ids = tuple(ids)
        if len(set(ids)) != len(ids) or len(ids) != batch.num_envs:
            raise ValueError("expected exactly one slot per course")
        super().__init__(batch)

    def start_window(self):
        super().start_window()
        self.steps_per_slot = 0
        self.course_outcomes = [Counter() for _ in self.course_ids]
        self.course_returns = np.zeros(self.num_envs)
        self.course_lengths = np.zeros(self.num_envs, dtype=np.int64)

    def step_wait(self):
        observations, rewards, done, infos = super().step_wait()
        self.steps_per_slot += 1
        for slot in np.flatnonzero(done):
            info = infos[slot]
            self.course_outcomes[slot][info["status"]] += 1
            self.course_returns[slot] += info["episode"]["r"]
            self.course_lengths[slot] += info["episode"]["l"]
        return observations, rewards, done, infos

    def course_report(self):
        report = {}
        for slot, cid in enumerate(self.course_ids):
            outcomes = self.course_outcomes[slot]
            episodes = outcomes.total()
            report[cid] = {
                "slot": slot, "ticks": self.steps_per_slot, "episodes": episodes, "outcomes": dict(outcomes),
                "mean_return": float(self.course_returns[slot]) / episodes if episodes else None,
                "mean_length": int(self.course_lengths[slot]) / episodes if episodes else None,
            }
        return report


def restore(source, env, seed, config, *, start_step=START):
    model = TRAINER["load_landing_checkpoint"](source, env, start_step, seed, n_steps=config["ppo"]["n_steps"])
    data, parameters, _ = load_from_zip_file(source, device="cpu")
    torch.testing.assert_close(model.policy.state_dict(), parameters["policy"], rtol=0, atol=0)
    torch.testing.assert_close(model.policy.optimizer.state_dict(), parameters["policy.optimizer"], rtol=0, atol=0)
    layers = config["hidden_layers"]
    if (model._n_updates != data["_n_updates"] or model._last_obs is not None or model.target_kl is not None
            or model.rollout_buffer.buffer_size != model.n_steps
            or model.rollout_buffer.n_envs != env.num_envs
            or model.policy.net_arch != {"pi": layers, "vf": layers}
            or model.policy.activation_fn is not torch.nn.Tanh
            or model.observation_space.shape != (OBSERVATION_WIDTH,)
            or tuple(model.action_space.nvec) != ACTION_SIZES):
        raise ValueError("unexpected restored PPO architecture, spaces or rollout state")
    for name, value in config["ppo"].items():
        actual = getattr(model, name)
        if (actual(1.0) if callable(actual) else actual) != value:
            raise ValueError(f"unexpected restored PPO setting: {name}")
    return model


def check_provenance(run, config, resource_dir):
    prior = read_json(run / "provenance.json")
    for key, expected in {
        "observation_version": TRAINER["OBSERVATION_VERSION"], "action_version": config["action_version"],
        "horizon_revision": TRAINER["HORIZON"], "manifest_sha256": TRAINER["MANIFEST_SHA256"],
        "reward": "native_sparse_v1", "resource_sha256": TRAINER["resource_hashes"](resource_dir),
    }.items():
        if prior[key] != expected:
            raise ValueError(f"native landing provenance mismatch: {key}")


def plan_digests(plan=PLAN, continuation=None):
    hashes = {name: digest(plan / name) for name in ("config.json", "selection.json")}
    if continuation is not None:
        hashes[continuation.name] = digest(continuation)
    return hashes


def train(output, before, config, resources, resource_dir, exporter, *, plan=PLAN, slots=None, make_env=None,
          start_step=START, source=None, continuation=None, diagnostic_steps=()):
    source = TRAINER["checkpoint"](SOURCE, START) if source is None else source
    check_provenance(source.parent.parent, config, resource_dir)
    plan_hashes = plan_digests(plan, continuation)
    budget = config["total_timesteps"]
    stop = start_step + budget
    baseline_metadata = {}
    if before is not None:
        baseline = read_json(before / "protocol.json")
        if (baseline["step"], baseline["checkpoint_sha256"], baseline["plan_sha256"]) != (
            start_step, digest(source), plan_hashes,
        ) or any(digest(before / name) != checksum for name, checksum in baseline["evidence_sha256"].items()):
            raise ValueError("the pretraining evaluation must match the frozen plan and source checkpoint")
        baseline_metadata["before_protocol_sha256"] = digest(before / "protocol.json")

    ids = config["training_ids"]
    courses = load_courses(config, exporter)
    slots = len(ids) if slots is None else slots
    rollout = slots * config["ppo"]["n_steps"]
    if budget % WINDOW or WINDOW % rollout or rollout % config["ppo"]["batch_size"]:
        raise ValueError("training must align to complete PPO rollouts and minibatches")
    if set(diagnostic_steps) - set(range(start_step + WINDOW, stop, WINDOW)):
        raise ValueError("diagnostic checkpoints must be at intermediate reporting boundaries")
    seed = (config["seed"] + start_step) % (2**32)
    metadata = {
        **TRAINER["source_metadata"](resource_dir), "action_version": config["action_version"],
        "start_step": start_step, "stop_at": stop, "rollout_ticks": rollout, "metrics_window_ticks": WINDOW,
        "segment_seed": seed, "source_checkpoint_sha256": digest(source), "plan_sha256": plan_hashes,
        **baseline_metadata,
    }
    if metadata["working_tree_dirty"]:
        raise ValueError("commit the experiment implementation and plan before training")
    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    write_json(output / "config.json", config)
    write_json(output / "provenance.json", metadata)
    start = perf_counter()
    windows = []
    diagnostics = []
    batch = make_batch(ids, courses, config, resources)
    with closing(make_env(batch) if make_env else CourseTrainingEnv(batch, ids)) as env:
        if env.num_envs != slots:
            raise ValueError("training environment slot count differs from the rollout configuration")
        model = restore(source, env, seed, config, start_step=start_step)
        initial_updates = model._n_updates
        course_ticks = Counter()
        for expected in range(start_step + WINDOW, stop + 1, WINDOW):
            training = model.learn_window(WINDOW, env)
            per_course = env.course_report()
            course_outcomes = Counter()
            slot_ticks = Counter()
            for cid, row in per_course.items():
                course_outcomes.update(row["outcomes"])
                slot_ticks[row["slot"]] += row["ticks"]
                course_ticks[cid] += row["ticks"]
            expected_epochs = initial_updates + (expected - start_step) // rollout * model.n_epochs
            if (model.num_timesteps != expected or model._n_updates != expected_epochs
                    or set(per_course) != set(ids)
                    or slot_ticks != {slot: WINDOW // slots for slot in range(slots)}
                    or any(sum(counts) != WINDOW for counts in training["action_counts"])
                    or course_outcomes != training["outcomes"]
                    or training["outcomes"].get("invalid_player_state")
                    or any(not torch.isfinite(p).all() for p in model.policy.parameters())):
                raise RuntimeError("training failed native state or tick accounting checks")
            windows.append({"step": expected, **training, "per_course": per_course})
            write_json(output / "windows.json", windows)
            if expected in diagnostic_steps:
                path = output / "checkpoints" / f"{expected:09d}.zip"
                model.save(path)
                diagnostics.append({
                    "step": expected, "additional_ticks": expected - start_step, "ppo_epoch_updates": model._n_updates,
                    "checkpoint_sha256": digest(path), "policy_state_sha256": GENERAL["policy_state_digest"](model),
                })
                write_json(output / "diagnostic-checkpoints.json", diagnostics)
            print(f"{expected - start_step}/{budget} ticks: {training['outcomes']}", flush=True)
        if any(course_ticks[cid] == 0 for cid in ids):
            raise RuntimeError("training did not visit every declared course")
        path = output / "checkpoints" / f"{stop:09d}.zip"
        model.save(path)
        write_json(output / "training.json", {
            "step": stop, "additional_ticks": sum(w["timesteps"] for w in windows),
            "checkpoint_sha256": digest(path), "seconds": perf_counter() - start,
            "initial_ppo_epoch_updates": initial_updates, "final_ppo_epoch_updates": model._n_updates,
        })


def original_assessment(model, resources, config, course_id, definition, output):
    prior = read_json(SOURCE / "config.json")
    ids = [course_id] * prior["eval_episodes_per_course"]["training"]
    results, traces = {}, {}
    with closing(ParkourBatch([definition] * len(ids), resources=resources, track_position=True,
                             track_movement=True, **config["episode"])) as batch:
        for mode in ("greedy", "sampled"):
            rows = []
            metrics = evaluate_policy(model, batch, ids, config["eval_seed"], mode == "greedy", trace_rows=rows)
            traces[mode] = LANDING["describe"](rows, definition)
            results[mode] = LANDING["summarize"](traces[mode], metrics, batch.single_action_space.nvec)
    write_json(output / "original-64.json", results)
    with (output / "original-64-traces.json.gz").open("xb") as stream, \
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as traces_file:
        traces_file.write((json.dumps(traces, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode())


def evaluate(run, output, config, resources, resource_dir, exporter, *, plan=PLAN, slots=None,
             start_step=START, continuation=None):
    check_provenance(run, config, resource_dir)
    original, = read_json(SOURCE / "config.json")["training_ids"]
    validation = GENERAL["validation_cases"](FROZEN)
    validation_ids = [c["id"] for c in validation]
    ids = config["training_ids"]
    slots = len(ids) if slots is None else slots
    plan_hashes = plan_digests(plan, continuation)
    courses = load_courses({**config, "training_ids": [*ids, original], "validation_ids": validation_ids}, exporter)
    if run == SOURCE and start_step == START:
        step, source = START, TRAINER["checkpoint"](SOURCE, START)
    else:
        record = read_json(run / "training.json")
        step = start_step + config["total_timesteps"]
        source = run / "checkpoints" / f"{step:09d}.zip"
        if (record["step"] != step or record["additional_ticks"] != config["total_timesteps"]
                or record["checkpoint_sha256"] != digest(source)
                or read_json(run / "config.json") != config
                or read_json(run / "provenance.json")["plan_sha256"] != plan_hashes):
            raise ValueError("expected the fixed end checkpoint of the predeclared run")
    model = TRAINER["TimedPPO"].load(source, device="cpu")
    if (model.get_env() is not None or model.num_timesteps != step
            or (run != SOURCE and (model.n_steps != config["ppo"]["n_steps"] or model.n_envs != slots))
            or model.observation_space.shape != (OBSERVATION_WIDTH,)
            or tuple(model.action_space.nvec) != ACTION_SIZES):
        raise ValueError("evaluation checkpoint has incompatible spaces or state")
    state = GENERAL["policy_state_digest"](model)
    rng = torch.random.get_rng_state()
    output.mkdir(parents=True)
    with torch.inference_mode(), (output / "episodes.jsonl").open("x", encoding="utf-8", newline="\n") as summaries, \
            (output / "trajectories.jsonl.gz").open("xb") as stream, \
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as traces:
        for suite, course_ids in (("training", ids), ("original", [original]), ("validation", validation_ids)):
            for cid in course_ids:
                definition = courses[cid]
                for identity, trace_sha, frames in GENERAL["evaluate_course"](
                    model, resources, config["episode"], cid, definition, suite, "original",
                ):
                    record = {**identity, "trace_sha256": trace_sha, **GENERAL["diagnostics"](frames, definition)}
                    record["failure"] = GENERAL["classify_failure"](record)
                    record["displacement_xz"] = [frames[-1]["position"][i] - frames[0]["position"][i] for i in (0, 2)]
                    summaries.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    traces.write((json.dumps({**identity, "frames": frames}, separators=(",", ":"),
                                             allow_nan=False) + "\n").encode())
        original_assessment(model, resources, config, original, courses[original], output)
    if GENERAL["policy_state_digest"](model) != state or model.num_timesteps != step:
        raise RuntimeError("evaluation changed policy state")
    if not torch.equal(torch.random.get_rng_state(), rng):
        raise RuntimeError("evaluation changed the caller's Torch RNG")
    write_json(output / "protocol.json", {
        "schema": 1, "step": step, "checkpoint_sha256": digest(source), "policy_state_sha256": state,
        "plan_sha256": plan_hashes, "training_ids": ids, "original_id": original,
        "validation_ids": validation_ids, "validation_sha256": GENERAL["VALIDATION_SHA256"],
        "world_seed": GENERAL["WORLD_SEED"], "action_seeds": GENERAL["ACTION_SEEDS"],
        "original_64_seed": config["eval_seed"],
        "evidence_sha256": {file.name: digest(file) for file in sorted(output.iterdir())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", type=Path, default=ROOT / "target/release/parkour-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
        if name != "select":
            command.add_argument("--rollout-comparison", action="store_true", help="use the M6b3 rollout size")
        if name == "train":
            command.add_argument("before", type=Path)
        if name == "evaluate":
            command.add_argument("--run", type=Path, default=SOURCE)
    args = parser.parse_args()
    TRAINER["configure_runtime"]()
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    resources = Resources(resource_dir)
    if args.command == "select":
        select(args.output, resources, args.exporter)
    elif args.command == "train":
        train(args.output, args.before, configuration(args.rollout_comparison), resources, resource_dir, args.exporter)
    else:
        evaluate(args.run.resolve(), args.output, configuration(args.rollout_comparison),
                 resources, resource_dir, args.exporter)


if __name__ == "__main__":
    main()
