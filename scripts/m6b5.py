#!/usr/bin/env python3
"""Verify restoration, run the frozen M6b5 continuation, or evaluate its final checkpoint."""

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

M6B4 = runpy.run_path(str(Path(__file__).with_name("m6b4.py")))
M6B2 = M6B4["M6B2"]
TRAINER = M6B2["TRAINER"]
ROOT, PLAN, SLOTS = (M6B4[key] for key in ("ROOT", "PLAN", "SLOTS"))
read_json, digest = (M6B4[key] for key in ("read_json", "digest"))
SOURCE_RUN = ROOT / "experiments/m6b4-evidence/training"
CONTINUATION = ROOT / "experiments/m6b5-plan/continuation.json"

import numpy as np
import torch


def configuration():
    config, pools = M6B4["configuration"]()
    plan = read_json(CONTINUATION)
    start, additional = plan["source_lifetime_ticks"], plan["additional_ticks"]
    prior, final = plan["prior_branch_ticks"], plan["final_branch_ticks"]
    source = SOURCE_RUN / "checkpoints" / f"{start:09d}.zip"
    windows = SOURCE_RUN / "windows.json"
    record = read_json(SOURCE_RUN / "training.json")
    provenance = read_json(SOURCE_RUN / "provenance.json")
    if (config != read_json(SOURCE_RUN / "config.json") or config["total_timesteps"] != prior
            or provenance["plan_sha256"] != M6B2["plan_digests"](PLAN)
            or record["step"] != start or record["additional_ticks"] != prior
            or record["checkpoint_sha256"] != plan["source_checkpoint_sha256"]
            or digest(source) != plan["source_checkpoint_sha256"] or digest(windows) != plan["source_window_sha256"]
            or plan["segment_seed"] != (config["seed"] + start) % 2**32
            or prior + additional != final or start + additional != plan["final_lifetime_ticks"]
            or config["environment_slots"] != SLOTS or config["ppo"]["n_steps"] * SLOTS != 2048):
        raise ValueError("M6b5 requires the frozen M6b4 endpoint, training plan and exposure totals")
    totals = Counter()
    for window in read_json(windows):
        totals.update({cid: row["ticks"] for cid, row in window["per_course"].items()})
    if (totals.keys() != set(config["training_ids"]) or not all(ticks > 0 for ticks in totals.values())
            or any(sum(totals[cid] for cid in pool) != prior // SLOTS for pool in pools)):
        raise ValueError("invalid archived course exposure")
    return {**config, "total_timesteps": additional}, pools, plan, source, totals


def adam_steps(model):
    optimizer = model.policy.optimizer
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError("the restored optimizer must be Adam")
    return [int(state["step"].item()) for state in optimizer.state.values()]


def smoke(source, config, plan, make_env, new_batch):
    """Compare two fresh first rollouts and verify one isolated optimizer update and reload."""
    start, seed = plan["source_lifetime_ticks"], plan["segment_seed"]
    policy_digest = M6B2["GENERAL"]["policy_state_digest"]
    rollout = config["ppo"]["n_steps"] * SLOTS
    fields = ("observations", "actions", "rewards", "episode_starts", "values", "log_probs", "advantages", "returns")
    with closing(make_env(new_batch())) as env:
        model = M6B2["restore"](source, env, seed, config, start_step=start)
        if model._n_updates != 768 or adam_steps(model) != [6144] * 12:
            raise RuntimeError("unexpected M6b4 optimizer counters")
        with patch.object(model, "train") as optimize, patch.object(env, "reset", wraps=env.reset) as reset:
            stats = model.learn_window(rollout, env)
        optimize.assert_called_once()
        reset.assert_called_once()
        expected = {field: getattr(model.rollout_buffer, field).copy() for field in fields}
        expected_active = env.active.copy()
        expected_courses = env.course_report()
        if (model.num_timesteps != start + rollout or expected["observations"].shape != (256, 8, 421)
                or expected["actions"].shape != (256, 8, 4) or sum(stats["action_counts"][0]) != rollout):
            raise RuntimeError("unexpected rollout shape or tick count")
    with closing(make_env(new_batch())) as env, TemporaryDirectory() as scratch:
        model = M6B2["restore"](source, env, seed, config, start_step=start)
        initial_policy = policy_digest(model)
        original_train = model.train

        def verify_and_update():
            for field, values in expected.items():
                np.testing.assert_array_equal(getattr(model.rollout_buffer, field), values, err_msg=field)
            np.testing.assert_array_equal(env.active, expected_active)
            if env.course_report() != expected_courses:
                raise RuntimeError("fresh restore changed course scheduling or outcomes")
            original_train()

        with patch.object(model, "train", side_effect=verify_and_update) as optimize:
            model.learn_window(rollout, env)
        optimize.assert_called_once()
        expected_adam_step = 6144 + config["ppo"]["n_epochs"] * rollout // config["ppo"]["batch_size"]
        if (model.num_timesteps != start + rollout or model._n_updates != 772
                or adam_steps(model) != [expected_adam_step] * 12 or policy_digest(model) == initial_policy):
            raise RuntimeError("the resumed PPO update did not advance policy and optimizer state")
        path = Path(scratch) / "smoke.zip"
        model.save(path)
        reloaded = TRAINER["TimedPPO"].load(path, device="cpu")
        torch.testing.assert_close(reloaded.policy.state_dict(), model.policy.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(reloaded.policy.optimizer.state_dict(), model.policy.optimizer.state_dict(), rtol=0, atol=0)
        print("Restored 12 Adam entries at step 6144. Independent first rollouts and course reports matched.")
        print(f"One {rollout}-tick smoke update changed the policy, advanced Adam to {expected_adam_step}, "
              "and reloaded both states exactly from a temporary checkpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exporter", type=Path, default=ROOT / "target/release/parkour-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    commands.add_parser("train").add_argument("output", type=Path)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    TRAINER["configure_runtime"]()
    resource_dir = Path(os.environ["HORIZON_RESOURCES"])
    config, pools, plan, source, totals = configuration()
    M6B2["check_provenance"](SOURCE_RUN, config, resource_dir)
    resources = M6B2["Resources"](resource_dir)
    ids = config["training_ids"]
    start = plan["source_lifetime_ticks"]

    def make_env(batch):
        return M6B4["RotatingCourseEnv"](batch, ids, pools, initial_ticks=totals)

    if args.command == "smoke":
        courses = M6B2["load_courses"](config, args.exporter)
        smoke(source, config, plan, make_env, lambda: M6B2["make_batch"](ids, courses, config, resources))
    elif args.command == "train":
        ancestor = start - plan["prior_branch_ticks"]
        diagnostic_steps = tuple(ancestor + ticks for ticks in plan["diagnostic_branch_ticks"])
        M6B2["train"](args.output, None, config, resources, resource_dir, args.exporter, plan=PLAN,
                      slots=SLOTS, make_env=make_env, start_step=start, source=source,
                      continuation=CONTINUATION, diagnostic_steps=diagnostic_steps)
    else:
        M6B2["evaluate"](args.run.resolve(), args.output, config, resources, resource_dir, args.exporter,
                         plan=PLAN, slots=SLOTS, start_step=start, continuation=CONTINUATION)


if __name__ == "__main__":
    main()
