"""Detached worker. One synchronous full-map PPO policy and one complete course."""

from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
from statistics import fmean, median
import subprocess
from time import monotonic

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from horizon_parkour import ACTION_VERSION, Resources, _native
from horizon_parkour import full_map
from horizon_parkour.experimental_rewards import reward_coefficients
from horizon_parkour.full_map import FullMapBatch, rank
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime, observation_rows
from horizon_parkour.staged import ArrivalArchive, StagedBatch
from horizon_parkour.staged_ppo import RecordDurations
from overnight_report import atomic_replace, write_json
from physics_provenance import LEGACY_FILES, load_snapshot, physics_snapshot
from replay_retention import ManagedRecordings, POLICY
from resume_archive import archive_bytes, archive_json, checkpoint_name, resume_record, verified_checkpoint
from resume_ppo import make_model, semantics, verify_model
import rl_config

HORIZON_REVISION = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
SOURCE_FILES = (
    "scripts/overnight.py", "scripts/overnight_train.py", "scripts/overnight_report.py",
    "scripts/best_recording.py", "scripts/process_lock.py", "scripts/safe_files.py",
    "scripts/resume_archive.py", "scripts/resume_ppo.py", "scripts/physics_provenance.py",
    "scripts/replay_retention.py", "scripts/rl_config.py",
    "python/horizon_parkour/__init__.py", "python/horizon_parkour/ppo.py",
    "python/horizon_parkour/full_map.py", "python/horizon_parkour/map_policy.py",
    "python/horizon_parkour/experimental_rewards.py", "python/horizon_parkour/reward_parameters.json",
    "python/horizon_parkour/staged.py", "python/horizon_parkour/staged_ppo.py",
    "rl-config/src/lib.rs", "rl-config/src/main.rs", "rl-config/Cargo.toml", "rl-config/Cargo.lock",
)


def digest(path):
    with open(path, "rb") as file:
        return file_digest(file, "sha256").hexdigest()


def schemas(config):
    if config.get("task_version") == "staged_parkour_v1":
        if (config.get("action_version"), config.get("observation_version")) != (ACTION_VERSION, 7):
            raise ValueError("staged tasks require action v7 and observation v7")
        return ACTION_VERSION, 7
    return full_map.schemas(config)


def provenance(config, physics, payload):
    action_version, observation_version = schemas(config)
    return {
        "termination_version": config["termination_version"],
        rl_config.IDENTITY: config[rl_config.IDENTITY],
        "run_settings_sha256": rl_config.settings_identity(config),
        "task_version": payload["task"]["version"],
        "policy_version": payload["policy"]["version"],
        "config_validator_sha256": digest(rl_config.validator()),
        "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "horizon_revision": HORIZON_REVISION, "minecraft_version": "26.3",
        "course_sha256": config["course_sha256"],
        "resource_sha256": {name: physics["sha256"][name] for name in LEGACY_FILES},
        "physics_manifest": physics,
        "physics_lineage": "manifest-v1",
        "native_sha256": digest(_native.__file__),
        "source_sha256": {name: digest(name) for name in SOURCE_FILES},
        "training_settings": {name: config[name] for name in ("envs", "episode", "ppo", "reward", "evaluation")},
        "cargo_lock_sha256": digest("Cargo.lock"), "uv_lock_sha256": digest("uv.lock"),
        "geometry_sha256": config["geometry_sha256"],
        "action_version": action_version, "observation_version": observation_version,
        "reward_version": config["reward_version"], "python": platform.python_version(),
        "platform": platform.platform(),
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "packages": {name: version(name) for name in ("horizon-parkour", "numpy", "gymnasium",
                                                       "stable-baselines3", "torch")},
        "initialization": "checkpoint_policy_and_adam" if config["resume"] else "random",
        "restoration": "new world and policy RNG streams, no partial rollout or episode state restored",
    }


def statistics(episodes, platform_count=0):
    rewards = [row["reward"] for row in episodes]
    length = len(episodes)
    successes = sum(row["status"] == "success" for row in episodes)
    return {
        "episodes": length,
        "mean_reward": fmean(rewards) if length else None,
        "median_reward": median(rewards) if length else None,
        "mean_length": fmean(row["ticks"] for row in episodes) if length else None,
        "successes": successes,
        "success_rate": successes / length if length else None,
        "falls": sum(row["status"] == "fell" for row in episodes),
        "timeouts": sum(row["status"] == "truncated" for row in episodes),
        "highest_reached": None,
        "highest_landed": max((row["highest_landed"] for row in episodes), default=None),
        "max_progress": max((row["route_progress"] for row in episodes), default=None),
        **{f"{key}_rates": [
            sum(row[f"first_{key}_ticks"][i] is not None for row in episodes) / length
            if length and all(row[f"first_{key}_ticks"] is not None for row in episodes)
            else None for i in range(platform_count)
        ] for key in ("reached", "landed")},
    }


class RequiredPersistenceError(RuntimeError):
    error_kind = "required_persistence"


class History:
    def __init__(self, run, stack, start, publisher):
        self.action_version = ACTION_VERSION
        self.run = run
        self.start = start
        self.ticks = 0
        self.trained_ticks = 0
        self.training_episodes = 0
        self.training_successes = 0
        self.eval_successes = 0
        self.best = None
        self.best_training = None
        self.best_training_reward = None
        self.publisher = publisher
        self.replay_publication = publisher.publication
        self.published_best = None
        self.highest_reached = None
        self.highest_landed = 0
        self.max_progress = 0.0
        self.best_complete = None
        self.latest_checkpoint = None
        self.latest_evaluation = None
        self.best_evaluation = None
        self.heartbeat = 0.0
        (run / "replays").mkdir()
        (run / "checkpoints").mkdir()
        publisher.start()
        self.logs = {name: stack.enter_context((run / f"{name}.jsonl").open("a", buffering=1, encoding="utf-8", newline="\n"))
                     for name in ("training-episodes", "training-updates", "evaluation-episodes",
                                  "evaluations", "checkpoints", "replays")}

    @property
    def seconds(self):
        return monotonic() - self.start

    def log(self, name, **record):
        self.logs[name].write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def state(self, status="running", **extra):
        self.heartbeat = self.seconds
        write_json(self.run / "state.json", {
            "status": status, "ticks": self.ticks, "trained_ticks": self.trained_ticks,
            "seconds": self.heartbeat, "training_episodes": self.training_episodes,
            "training_successes": self.training_successes, "eval_successes": self.eval_successes,
            "best_training_reward": self.best_training_reward,
            "best_training_progress": self.best_training["route_progress"] if self.best_training else None,
            "highest_reached": self.highest_reached, "highest_landed": self.highest_landed,
            "max_progress": self.max_progress,
            "replay_publication": dict(self.replay_publication.diagnostics),
            "best_replay": f"train-{self.publisher.best:08}" if self.publisher.best else None,
            "latest_checkpoint": self.latest_checkpoint,
            "best_checkpoint": self.best_evaluation["checkpoint"] if self.best_evaluation else None,
            "latest_evaluation": None if self.latest_evaluation is None else {
                "trained_ticks": self.latest_evaluation["trained_ticks"],
                "sampled_success_rate": self.latest_evaluation["summary"]["sampled"]["success_rate"],
                "greedy_success_rate": self.latest_evaluation["summary"]["greedy"]["success_rate"],
                "best_attempt_landed": self.latest_evaluation["summary"]["best_attempt_landed"],
            },
            **extra,
        })

    def replay(self, row, trace, roles):
        if not roles:
            return False
        path = Path("replays") / f"{row['id']}.json"
        trace_digest = self.publisher.archive_evaluation(row["id"], trace, roles)
        if trace_digest is None:
            return False
        self.log("replays", **row, trace=path.as_posix(), roles=roles, trace_sha256=trace_digest)
        return True

    def attempt(self, episode, frames, course, *, stream, trace_id, **extra):
        row = {
            **episode, "id": trace_id, "stream": stream,
            "env_ticks": self.ticks, "seconds": self.seconds,
            **{f"first_{key}_simulation_seconds": (
                None if episode[f"first_{key}_ticks"] is None else
                [None if tick is None else tick / 20 for tick in episode[f"first_{key}_ticks"]])
               for key in ("reached", "landed")},
            **extra,
        }
        roles = []
        self.max_progress = max(self.max_progress, row["route_progress"])
        if self.best is None or rank(row) > rank(self.best):
            self.best = row
            roles.append("deepest")
        if row["highest_landed"] > self.highest_landed:
            self.highest_landed = row["highest_landed"]
            roles.append(f"first_landed_{self.highest_landed}")
        if row["status"] == "success":
            if self.best_complete is None:
                roles.append("first_complete")
            if self.best_complete is None or rank(row) > rank(self.best_complete):
                self.best_complete = row
                roles.append("best_complete")
        trace = {"course": course, "action_version": self.action_version, "frames": frames}
        self.log(f"{stream}-episodes", **row)
        if stream == "training":
            if self.best_training_reward is None or row["reward"] > self.best_training_reward:
                self.best_training_reward = row["reward"]
            if row.get("from_spawn", True):
                best = self.best_training is None or rank(row) > rank(self.best_training)
                publish_best = self.published_best is None or rank(row) > rank(self.published_best)
                published, selected = self.publisher.publish(self.training_episodes, row, trace, best=publish_best)
                if published and publish_best:
                    self.published_best = row
                if selected:
                    path = f"replays/{row['id']}.json"
                    self.log("replays", **row, trace=path, roles=[*roles, "selected_success"],
                             trace_sha256=self.publisher.committed[0]["trace_sha256"])
                if best:
                    self.best_training = row
        return row, trace

    def checkpoint(self, model):
        relative = Path(checkpoint_name(self.trained_ticks))
        path = self.run / relative
        temp = path.with_suffix(".tmp.zip")
        try:
            model.parkour_trained_ticks = self.trained_ticks
            env = getattr(model, "get_env", lambda: None)()
            batch = getattr(env, "batch", None)
            if hasattr(batch, "archive") and batch.archive is not None:
                model.parkour_staged_depth = batch.depth
                model.parkour_staged_arrivals = batch.archive.to_json()
                model.parkour_staged_first_landings = {str(k): v for k, v in batch.first_landings.items()}
            model.save(temp)
            atomic_replace(temp, path)
            checkpoint = {
                "checkpoint": relative.as_posix(), "sha256": digest(path),
                "trained_ticks": self.trained_ticks, "model_ticks": model.num_timesteps,
                "env_ticks": self.ticks, "seconds": self.seconds,
            }
            self.log("checkpoints", **checkpoint)
        except Exception as error:
            raise RequiredPersistenceError(f"required checkpoint publication failed: {path}: {error}") from error
        self.latest_checkpoint = checkpoint
        return checkpoint


class TrainingEnv(ParkourVecEnv):
    def __init__(self, batch, history, seed):
        super().__init__(batch)
        self.history = history
        self.world_seed = seed
        self.episodes = []

    def _step_batch(self, actions):
        result = super()._step_batch(actions)
        self.history.ticks = getattr(self.batch, "native_ticks", self.history.ticks + self.num_envs)
        for slot, (episode, frames) in result[-1]["finished"].items():
            self.history.training_episodes += 1
            self.history.training_successes += int(episode["status"] == "success")
            row, _ = self.history.attempt(
                episode, frames, self.batch.course_id, stream="training",
                trace_id=f"train-{self.history.training_episodes:08}",
                world_seed=self.world_seed + int(slot),
            )
            self.episodes.append(row)
        return result


def evaluate(model, batch, settings, history, checkpoint, *, initial=False, final=False):
    episodes = {}
    best = None
    policy_seed, world_seed = settings["policy_seed"], settings["world_seed"]
    if hasattr(batch, "set_depth"):
        batch.set_depth(batch.stage_count)
    with torch.random.fork_rng(devices=[]):
        for mode, count in (("greedy", 1), ("sampled", batch.num_envs)):
            torch.manual_seed(policy_seed)
            seed = world_seed if mode == "greedy" else world_seed + 1
            active = np.arange(batch.num_envs) < count
            obs, _ = batch.reset(seed=seed, mask=active)
            actions = np.tile(batch.neutral_action, (batch.num_envs, 1))
            rows = []
            while active.any():
                # Keep the random draws at a fixed width as evaluation slots finish.
                actions[:count] = model.predict(observation_rows(obs, slice(count)),
                                                deterministic=mode == "greedy")[0]
                obs, _, term, trunc, info = batch.step(actions, active=active)
                for slot, (episode, frames) in info["finished"].items():
                    row, trace = history.attempt(
                        episode, frames, batch.course_id, stream="evaluation",
                        trace_id=f"eval-{history.trained_ticks:012}-{mode}-{slot:02}",
                        mode=mode, policy_seed=policy_seed if mode == "sampled" else None,
                        world_seed=seed + int(slot), checkpoint=checkpoint["checkpoint"],
                    )
                    if best is None or rank(row) > rank(best[0]):
                        best = row, trace
                    history.eval_successes += int(row["status"] == "success")
                    rows.append(row)
                active &= ~(term | trunc)
            episodes[mode] = statistics(rows, batch.platform_count)

    roles = ["evaluation"]
    if initial:
        roles.append("initial_policy")
    if final:
        roles.append("final_policy")
    row, trace = best
    archived = history.replay(row, trace, roles)
    summary = {
        **episodes, "best_attempt": row["id"], "best_attempt_status": row["status"],
        "best_attempt_landed": row["highest_landed"], "best_attempt_progress": row["route_progress"],
        "best_attempt_archived": bool(archived),
    }
    entry = {
        "trained_ticks": history.trained_ticks, "env_ticks": history.ticks,
        "seconds": history.seconds, "summary": summary, "checkpoint": checkpoint["checkpoint"],
        "phase": "initial" if initial else "final" if final else "periodic",
    }
    score = (episodes["sampled"]["success_rate"], *rank(row),
             sum(episodes["sampled"]["landed_rates"]))
    if history.best_evaluation is None or score > history.best_evaluation["score"]:
        history.best_evaluation = {**entry, "score": score}
        history.replay(row, trace, ["best_policy"])
    history.latest_evaluation = entry
    history.log("evaluations", **entry)
    progress = (f"Best ordered intermediate landings {row['highest_landed']}/{batch.platform_count}."
                if batch.platform_count else f"Native finish indicator {row['route_progress']:.1%}.")
    print(f"Evaluated {history.trained_ticks} optimized ticks. {progress} "
          f"Sampled success {episodes['sampled']['success_rate']:.1%}.", flush=True)
    return row, trace


class Budget(BaseCallback):
    def __init__(self, history, config):
        super().__init__()
        self.history = history
        self.config = config
        self.limit = config["steps"]
        self.stop_file = history.run / "stop.requested"

    def reason(self):
        if self.stop_file.exists():
            return "stop requested"
        if self.limit is not None and self.history.ticks + self.config["envs"] > self.limit:
            return "environment tick limit"
        if self.config["seconds"] is not None and self.history.seconds >= self.config["seconds"]:
            return "wall time limit"
        return None

    def _on_rollout_start(self):
        self.end_tick = self.num_timesteps + self.model.n_steps * self.config["envs"]

    def _on_step(self):
        if self.history.seconds - self.history.heartbeat >= 2:
            self.history.state()
        return self.num_timesteps == self.end_tick or self.reason() is None


def prepare_resume(config, metadata, payload):
    source = config["resume"]
    if source is None:
        return None
    parent, row, before = resume_record(source)
    previous = rl_config.parent_payload(parent, before, source.get(rl_config.IDENTITY))
    if rl_config.resume_contract(previous) != rl_config.resume_contract(payload):
        raise ValueError("resume resolved config compatibility mismatch")
    for key in (
        "termination_version", "task_version", "policy_version", "config_validator_sha256",
        "action_version", "observation_version", "reward_version", "native_sha256",
        "course_sha256", "geometry_sha256", "horizon_revision", "resource_sha256",
        "packages", "training_settings", "physics_manifest", "source_sha256",
    ):
        if before.get(key) != metadata[key]:
            raise ValueError(f"resume provenance mismatch: {key}")
    if before.get("physics_lineage") != "manifest-v1":
        raise ValueError("resume provenance mismatch: physics_lineage")
    return parent, row, before.get(rl_config.IDENTITY)


def restore(config, env, metadata, resume):
    if resume is None:
        model = make_model(config, env)
    else:
        parent, row, identity = resume
        with verified_checkpoint(parent, row) as checkpoint:
            expected = make_model(config, env)
            model = TimedPPO.load(checkpoint, device="cpu", seed=config["seed"], force_reset=True)
        if getattr(model, "parkour_resolved_config_sha256", None) != identity:
            raise ValueError("checkpoint resolved config identity mismatch")
        verify_model(model, expected, row, metadata)
        if hasattr(env.batch, "archive"):
            if getattr(model, "parkour_staged_arrivals", None) is not None:
                env.batch.archive = ArrivalArchive.from_json(model.parkour_staged_arrivals)
            if getattr(model, "parkour_staged_depth", None) is not None:
                env.batch.set_depth(int(model.parkour_staged_depth))
            if getattr(model, "parkour_staged_first_landings", None) is not None:
                env.batch.first_landings = {int(k): v for k, v in model.parkour_staged_first_landings.items()}
        model.set_env(env, force_reset=True)
    model.parkour_semantics = semantics(metadata)
    model.parkour_resolved_config_sha256 = metadata[rl_config.IDENTITY]
    return model


def advance_staged_depth(env, model, history):
    batch = env.batch
    summary = history.latest_evaluation["summary"]
    greedy_rates = summary["greedy"]["landed_rates"]
    sampled_rates = summary["sampled"]["landed_rates"]
    previous = batch.depth
    while batch.depth < batch.stage_count:
        index = batch.depth - 1
        greedy_ok = greedy_rates[index] == 1.0
        sampled_ok = sampled_rates[index] is not None and sampled_rates[index] >= 0.8
        if not (greedy_ok and sampled_ok):
            break
        batch.set_depth(batch.depth + 1)
    if batch.depth != previous:
        model.set_env(env, force_reset=True)
        history.ticks = batch.native_ticks
        print(f"Advanced staged curriculum to depth {batch.depth}/{batch.stage_count}.", flush=True)


def train(run):
    start = monotonic()
    launch_identity = os.environ.get(rl_config.LAUNCH_IDENTITY)
    config = archive_json(archive_bytes(run, "config.json"))
    if launch_identity is not None and os.environ.get(rl_config.LAUNCH_SETTINGS) != rl_config.settings_identity(config):
        raise ValueError("worker settings differ from launch")
    payload = rl_config.read_run(run, config, launched=launch_identity)
    config.update(rl_config.projection(payload))
    if config.get("replay_retention") != POLICY:
        raise ValueError("versioned run replay policy differs from the managed policy")
    if version("stable-baselines3") != "2.7.1":
        raise ValueError(f"{payload['policy']['version']} requires stable-baselines3==2.7.1")
    configure_runtime()

    course = archive_bytes(run, "course.json")
    if sha256(course).hexdigest() != config.get("course_sha256"):
        raise ValueError("course differs from frozen launch identity")
    definition = course.decode("utf-8")
    if json.loads(definition).get("id") != config.get("course_id"):
        raise ValueError("course ID differs from worker settings")

    with physics_snapshot(config["resources"], scratch=run) as (snapshot, physics):
        metadata = provenance(config, physics, payload)
        resume = prepare_resume(config, metadata, payload)
        resources = load_snapshot(Resources, snapshot)

    publisher = ManagedRecordings(
        run, json.loads(definition), metadata["course_sha256"],
        record_attempts=config.get("record_attempts", False), policy=config["replay_retention"],
    )
    if (publisher.course_sha256 != config["course_sha256"]
            or publisher.geometry_sha256 != config["geometry_sha256"]):
        raise ValueError("frozen course differs from its launch hashes")
    write_json(run / "provenance.json", metadata)

    with ExitStack() as stack:
        history = History(run, stack, start, publisher)
        history.state("starting")
        settings = config["evaluation"]
        staged = config["task_version"] == "staged_parkour_v1"
        if staged:
            staged_kwargs = dict(
                resources=resources, record=True, variable_holds=False,
                hop_ticks=config["episode"]["max_ticks"],
                fall_below_y=config["episode"]["fall_below_y"],
                fixed_opening_yaw=False,
                **reward_coefficients(config["reward_version"], config["reward"]),
            )
            env = TrainingEnv(
                StagedBatch(definition, config["envs"], archive=ArrivalArchive(),
                            reset_seed=config["seed"], **staged_kwargs),
                history, config["seed"],
            )
            stack.callback(env.close)
            evaluation = StagedBatch(
                definition, settings["sampled_episodes"], archive=None,
                reset_seed=settings["world_seed"], **staged_kwargs,
            )
            evaluation.set_depth(evaluation.stage_count)
            stack.callback(evaluation.close)
        else:
            kwargs = dict(
                resources=resources, record=True,
                reward_overrides=config["reward"],
                task=config["task_version"], reward_version=config["reward_version"],
                force_forward=config.get("force_forward", False),
                termination_version=config["termination_version"], **config["episode"],
            )
            env = TrainingEnv(FullMapBatch(definition, config["envs"], **kwargs), history, config["seed"])
            stack.callback(env.close)
            evaluation = FullMapBatch(definition, settings["sampled_episodes"], **kwargs)
            stack.callback(evaluation.close)
        model = restore(config, env, metadata, resume)
        model.set_logger(configure(folder=str(run), format_strings=[]))
        print(f"Initialized PPO from {metadata['initialization']} with seed {config['seed']}.", flush=True)
        history.state()
        budget = Budget(history, config)
        callbacks = [RecordDurations(adaptive_entropy=True), budget] if staged else budget
        base_ticks = model.num_timesteps
        rollout = config["ppo"]["n_steps"] * config["envs"]
        representative = evaluate(model, evaluation, settings, history, history.checkpoint(model), initial=True)
        if staged:
            advance_staged_depth(env, model, history)
        history.state()
        while budget.reason() is None:
            env.episodes.clear()
            metrics = model.learn_window(rollout, env, callback=callbacks)
            history.ticks = getattr(env.batch, "native_ticks", history.ticks)
            optimized = metrics["timesteps"] == rollout
            if optimized:
                history.trained_ticks = model.num_timesteps - base_ticks
            ppo = metrics.pop("last_update") if optimized else {}
            if optimized and not all(ppo.get(key) is not None for key in (
                "policy_gradient_loss", "value_loss", "entropy_loss", "approx_kl",
            )):
                raise RuntimeError("PPO produced missing or non-finite losses")
            history.log("training-updates", **statistics(env.episodes, env.batch.platform_count), seconds=history.seconds,
                        env_ticks=history.ticks, trained_ticks=history.trained_ticks,
                        total_episodes=history.training_episodes, optimized=optimized,
                        ticks_per_second=metrics["training_ticks_per_second"],
                        elapsed_ticks_per_second=history.ticks / history.seconds,
                        optimizer_steps=max((int(state["step"].item())
                                             for state in model.policy.optimizer.state.values()), default=0),
                        ppo=ppo)
            if (budget.reason() is None
                    and (history.trained_ticks - history.latest_checkpoint["trained_ticks"] >= settings["every_ticks"]
                         or history.seconds - history.latest_evaluation["seconds"] >= settings["every_seconds"])):
                representative = evaluate(model, evaluation, settings, history, history.checkpoint(model))
                if staged:
                    advance_staged_depth(env, model, history)
            history.state()

        reason = budget.reason()
        history.state("finalizing", reason=reason)
        model.num_timesteps = base_ticks + history.trained_ticks
        if history.latest_checkpoint["trained_ticks"] != history.trained_ticks:
            evaluate(model, evaluation, settings, history, history.checkpoint(model), final=True)
        else:
            history.replay(*representative, ["final_policy"])
        status = "stopped" if reason == "stop requested" else "completed"
        history.state(status, reason=reason, discarded_rollout_ticks=history.ticks - history.trained_ticks)
        print(f"{status} after {history.ticks} environment ticks ({reason}).", flush=True)
