"""Detached worker. One synchronous PPO policy and one complete course."""

from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import fmean, median
import subprocess
from time import monotonic

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from horizon_parkour import Resources, _native
from horizon_parkour.custom_course import (
    ControlRewards, GoalBatch, GoalRewards, REWARD_VERSION as GOAL_REWARD_VERSION,
    REWARD_VERSIONS as GOAL_REWARD_VERSIONS, schemas as goal_schemas,
)
from horizon_parkour.ppo import ParkourVecEnv, TimedPPO, configure_runtime, observation_rows
from horizon_parkour import experimental_rewards, full_map, route_course
from horizon_parkour.six_jump import (
    ACTION_VERSION, FINISH, OBSERVATION_VERSION, REWARD_VERSION, Rewards, SixJumpBatch, rank,
)
from best_recording import BestRecording, OptionalReplayPublication, immutable_json
from physics_provenance import LEGACY_FILES, load_snapshot, physics_snapshot
from resume_archive import archive_bytes, archive_json, checkpoint_name, resume_record, verified_checkpoint
from resume_ppo import make_model, semantics, verify_model
from overnight_report import read_json, write_json, atomic_replace
from replay_retention import ManagedRecordings, POLICY
import rl_config

HORIZON_REVISION = "41f822b659789780f58d32c63ddfb6887ea1b8bf"
SOURCE_FILES = ("scripts/overnight.py", "scripts/overnight_train.py", "scripts/overnight_report.py",
                "python/horizon_parkour/__init__.py", "python/horizon_parkour/ppo.py",
                "python/horizon_parkour/six_jump.py", "python/horizon_parkour/custom_course.py",
                "scripts/best_recording.py", "scripts/process_lock.py", "scripts/safe_files.py",
                "scripts/migration_paths.py")
MANIFEST_SOURCE_FILES = (*SOURCE_FILES, "python/horizon_parkour/route_course.py",
                         "scripts/resume_archive.py", "scripts/resume_ppo.py",
                         "scripts/physics_provenance.py", "scripts/replay_retention.py")
VERSIONED_SOURCE_FILES = (*MANIFEST_SOURCE_FILES, "scripts/rl_config.py",
                          "rl-config/src/lib.rs", "rl-config/src/main.rs",
                          "rl-config/Cargo.toml", "rl-config/Cargo.lock")
FULL_MAP_SOURCE_FILES = (*VERSIONED_SOURCE_FILES, "python/horizon_parkour/full_map.py",
                         "python/horizon_parkour/map_policy.py",
                         "python/horizon_parkour/experimental_rewards.py")
# Pre-registry managed runner sources at c1b9a5a (LF and CRLF).
PRE_REGISTRY_SOURCE = {
    "scripts/overnight.py": (
        "5d06f1e6f486c7d4ed882989f7cf715f0aa0e6d4319d79af92853bf88c0c3e00",
        "583847f0b31e5e9c8d5a558dd1e20fcfbec54131e022f2f440fca3b4f945f04e",
    ),
    "scripts/overnight_train.py": (
        "60251e85f5fb4b3c78a0e2793e7d21f366f882834cd1a4a6db9c212955f60cf3",
        "a2c4d13b8777b5aa196b3007c5e96d2005fc516a4fe516f8fc5c77569ecbc7db",
    ),
}
# Exact pre-Wave 2E implementations reviewed for legacy resume (LF and CRLF).
LEGACY_SOURCE = {
    "scripts/overnight.py": (
        "ce99b489938d5f50a7ff2a7dc5688028809554929df50a987ace3e81e6da6772",
        "9c1984679f53e584f3881e4d301a7f25e021df0cf95f7b70cae62fddcf67527b",
    ),
    "scripts/overnight_train.py": (
        "00c653c33bbf9b7aa2a4dbb68546b3f5a3b3657ad86d94a894ef4db3f134ee5c",
        "700d20698bbae3da44807a2ca3a1f51d88ddd4a56cf7e6f68ef22329893f0704",
    ),
    "scripts/safe_files.py": (
        "39e3d1d9bacbfd9ad96b026fc826ee7f2a5e244a3723db84ff4960a0d0c4a930",
        "c57812e6850f7ccd8bfeb433fa22e5a08e2fa76b0e8610eb7a035f98eb955af6",
    ),
}


def digest(path):
    with open(path, "rb") as file:
        return file_digest(file, "sha256").hexdigest()


def provenance(config, run, physics, payload=None):
    reward_version = config.get("reward_version", REWARD_VERSION)
    if reward_version == route_course.REWARD_VERSION:
        action_version, observation_version = route_course.schemas(config)
    elif reward_version in GOAL_REWARD_VERSIONS:
        action_version, observation_version = goal_schemas(config)
    elif reward_version in full_map.REWARD_VERSIONS:
        action_version, observation_version = full_map.schemas(config)
    else:
        action_version, observation_version = ACTION_VERSION, OBSERVATION_VERSION
    versioned = {} if payload is None else {
        **({"termination_version": config["termination_version"]} if "termination_version" in config else {}),
        rl_config.IDENTITY: config[rl_config.IDENTITY],
        "run_settings_sha256": rl_config.settings_identity(config),
        "task_version": payload["task"]["version"],
        "policy_version": payload["policy"]["version"],
        "config_validator_sha256": digest(rl_config.validator()),
    }
    source_files = MANIFEST_SOURCE_FILES if payload is None else VERSIONED_SOURCE_FILES
    if config.get("policy_version") == full_map.POLICY_VERSION:
        source_files = FULL_MAP_SOURCE_FILES
    return {
        **versioned,
        "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "horizon_revision": HORIZON_REVISION, "minecraft_version": "26.3",
        "course_sha256": (digest(run / "course.json") if payload is None else config["course_sha256"]),
        "resource_sha256": {name: physics["sha256"][name] for name in LEGACY_FILES},
        "physics_manifest": physics,
        "physics_lineage": "manifest-v1",
        "native_sha256": digest(_native.__file__),
        "source_sha256": {name: digest(name) for name in source_files},
        "training_settings": {name: config[name] for name in ("envs", "episode", "ppo", "reward", "evaluation")},
        "cargo_lock_sha256": digest("Cargo.lock"), "uv_lock_sha256": digest("uv.lock"),
        "geometry_sha256": config["geometry_sha256"],
        "action_version": action_version, "observation_version": observation_version,
        "reward_version": reward_version, "python": platform.python_version(),
        "platform": platform.platform(),
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "packages": {name: version(name) for name in ("horizon-parkour", "numpy", "gymnasium",
                                                       "stable-baselines3", "torch")},
        "initialization": "checkpoint_policy_and_adam" if config["resume"] else "random",
        "restoration": "new world and policy RNG streams, no partial rollout or episode state restored",
    }


def statistics(episodes, platform_count=FINISH):
    rewards = [row["reward"] for row in episodes]
    length = len(episodes)
    successes = sum(row["status"] == "success" for row in episodes)
    diagnostics = {}
    if length and "controls" in episodes[0]:
        diagnostics = {
            "control_totals": {key: sum(row["controls"][key] for row in episodes)
                               for key in episodes[0]["controls"]},
            "mean_reward_components": {key: fmean(row["reward_components"][key] for row in episodes)
                                       for key in episodes[0]["reward_components"]},
        }
    return {
        "episodes": length,
        "mean_reward": fmean(rewards) if length else None,
        "median_reward": median(rewards) if length else None,
        "mean_length": fmean(row["ticks"] for row in episodes) if length else None,
        "successes": successes,
        "success_rate": successes / length if length else None,
        "falls": sum(row["status"] == "fell" for row in episodes),
        "timeouts": sum(row["status"] == "truncated" for row in episodes),
        "highest_reached": max((row["highest_reached"] for row in episodes
                                if row["highest_reached"] is not None), default=None),
        "highest_landed": max((row["highest_landed"] for row in episodes), default=None),
        "max_progress": max((row["route_progress"] for row in episodes), default=None),
        **diagnostics,
        **{f"{key}_rates": [
            sum(row[f"first_{key}_ticks"][i] is not None for row in episodes) / length
            if length and all(row[f"first_{key}_ticks"] is not None for row in episodes)
            else None for i in range(platform_count)
        ] for key in ("reached", "landed")},
    }


class RequiredPersistenceError(RuntimeError):
    error_kind = "required_persistence"


class History:
    def __init__(self, run, stack, start, publisher, action_version=ACTION_VERSION, *, reached_available=True):
        self.action_version = action_version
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
        self.managed = isinstance(publisher, ManagedRecordings)
        self.replay_publication = publisher.publication if self.managed else OptionalReplayPublication()
        self.published_best = None
        self.highest_reached = 0 if reached_available else None
        self.highest_landed = 0
        self.max_progress = 0.0
        self.best_complete = None
        self.latest_checkpoint = None
        self.latest_evaluation = None
        self.best_evaluation = None
        self.heartbeat = 0.0
        (run / "replays").mkdir()
        (run / "checkpoints").mkdir()
        if self.managed:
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
            "best_replay": ((f"train-{self.publisher.best:08}" if self.publisher.best else None)
                            if self.managed else (self.best["id"] if self.best else None)),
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
            return
        path = Path("replays") / f"{row['id']}.json"
        if self.managed:
            digest = self.publisher.archive_evaluation(row["id"], trace, roles)
            if digest is None:
                return
            self.log("replays", **row, trace=path.as_posix(), roles=roles, trace_sha256=digest)
            return True
        if row["stream"] == "training":
            if not self.replay_publication.run(
                    lambda: immutable_json(self.run / path, trace), self.training_episodes):
                return
        elif not (self.run / path).exists():
            write_json(self.run / path, trace, pretty=False)
        self.log("replays", **row, trace=path.as_posix(), roles=roles)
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
        if row["highest_reached"] is None:
            self.highest_reached = None
        elif self.highest_reached is not None and row["highest_reached"] > self.highest_reached:
            self.highest_reached = row["highest_reached"]
            roles.append(f"first_reached_{self.highest_reached}")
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
            best = self.best_training is None or rank(row) > rank(self.best_training)
            if self.managed:
                publish_best = self.published_best is None or rank(row) > rank(self.published_best)
                published, selected = self.publisher.publish(self.training_episodes, row, trace, best=publish_best)
                if published and publish_best:
                    self.published_best = row
                if selected:
                    path = f"replays/{row['id']}.json"
                    self.log("replays", **row, trace=path, roles=[*roles, "selected_success"],
                             trace_sha256=self.publisher.committed[0]["trace_sha256"])
            else:
                self.replay_publication.run(
                    lambda: self.publisher.publish(self.training_episodes, row, trace, best=best),
                    self.training_episodes)
            if best:
                self.best_training = row
                roles.append("live_best")
        if not self.managed:
            self.replay(row, trace, roles)
        return row, trace

    def checkpoint(self, model):
        relative = Path(checkpoint_name(self.trained_ticks))
        path = self.run / relative
        temp = path.with_suffix(".tmp.zip")
        try:
            model.parkour_trained_ticks = self.trained_ticks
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
        self.history.ticks += self.num_envs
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
    summary = {**episodes, "best_attempt": row["id"], "best_attempt_status": row["status"],
               "best_attempt_landed": row["highest_landed"], "best_attempt_progress": row["route_progress"]}
    if history.managed:
        summary["best_attempt_archived"] = bool(archived)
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
    progress = (f"Best landing {row['highest_landed']}/{batch.platform_count}."
                if batch.platform_count else f"Best goal progress {row['route_progress']:.1%}.")
    if isinstance(batch, full_map.FullMapBatch) and batch.reward_system is not None:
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
        if self.history.seconds >= self.config["seconds"]:
            return "wall time limit"
        return None

    def _on_rollout_start(self):
        self.end_tick = self.num_timesteps + self.model.n_steps * self.config["envs"]

    def _on_step(self):
        if self.history.seconds - self.history.heartbeat >= 2:
            self.history.state()
        # Let the optimizer consume a complete final rollout when a budget ends on its last tick.
        return self.num_timesteps == self.end_tick or self.reason() is None


def prepare_resume(config, metadata, payload=None):
    source = config["resume"]
    if source is None:
        return None
    parent, row, before = resume_record(source)
    previous = rl_config.parent_payload(parent, before, source.get(rl_config.IDENTITY))
    if (previous is None) != (payload is None):
        raise ValueError("resume requires matching resolved config contracts")
    if before.get("termination_version") != metadata.get("termination_version"):
        raise ValueError("resume provenance mismatch: termination_version")
    if previous is not None:
        if "physics_manifest" not in before:
            raise ValueError("versioned source is missing physics provenance")
        if rl_config.resume_contract(previous) != rl_config.resume_contract(payload):
            raise ValueError("resume resolved config compatibility mismatch")
        for key in ("task_version", "policy_version", "config_validator_sha256"):
            if before.get(key) != metadata[key]:
                raise ValueError(f"resume provenance mismatch: {key}")
    for key in ("action_version", "observation_version", "reward_version", "native_sha256",
                "course_sha256", "geometry_sha256", "horizon_revision", "resource_sha256",
                "packages", "training_settings"):
        if before.get(key) != metadata[key]:
            raise ValueError(f"resume provenance mismatch: {key}")

    legacy = "physics_manifest" not in before
    if legacy:
        if source["allow_legacy"] is not True:
            raise ValueError("source has partial physics provenance; --allow-legacy-physics is required")
        hashes = before.get("source_sha256")
        if (not isinstance(hashes, dict) or hashes.keys() != set(SOURCE_FILES)
                or any(hashes[name] not in LEGACY_SOURCE.get(name, (metadata["source_sha256"][name],))
                       for name in SOURCE_FILES)):
            raise ValueError("resume provenance mismatch: legacy source_sha256")
        metadata["physics_lineage"] = "legacy-partial"
    else:
        if type(before["physics_manifest"]) is not dict or type(before["physics_manifest"].get("schema")) is not int:
            raise ValueError("resume provenance mismatch: physics_manifest")
        if before["physics_manifest"] != metadata["physics_manifest"]:
            raise ValueError("resume provenance mismatch: physics_manifest")
        hashes = before.get("source_sha256")
        current = metadata["source_sha256"]
        if hashes != current and not (
            payload is None and isinstance(hashes, dict) and hashes.keys() == current.keys()
            and all(hashes[name] in PRE_REGISTRY_SOURCE.get(name, (value,)) for name, value in current.items())
        ):
            raise ValueError("resume provenance mismatch: source_sha256")
        if before.get("physics_lineage") not in ("manifest-v1", "legacy-partial"):
            raise ValueError("resume provenance mismatch: physics_lineage")
        metadata["physics_lineage"] = before["physics_lineage"]
    return parent, row, legacy, before.get(rl_config.IDENTITY)


def restore(config, env, metadata, resume):
    if resume is None:
        model = make_model(config, env)
    else:
        parent, row, legacy, identity = resume
        with verified_checkpoint(parent, row) as checkpoint:
            expected = make_model(config, env)
            # Passing env to SB3 load() overwrites the archived environment count.
            model = TimedPPO.load(checkpoint, device="cpu", seed=config["seed"], force_reset=True)
        saved_identity = getattr(model, "parkour_resolved_config_sha256", None)
        if saved_identity != identity:
            raise ValueError("checkpoint resolved config identity mismatch")
        verify_model(model, expected, row, metadata, legacy=legacy)
        model.set_env(env, force_reset=True)
    model.parkour_semantics = semantics(metadata)
    if rl_config.IDENTITY in metadata:
        model.parkour_resolved_config_sha256 = metadata[rl_config.IDENTITY]
    return model


def train(run):
    start = monotonic()
    launch_identity = os.environ.get(rl_config.LAUNCH_IDENTITY)
    config = (archive_json(archive_bytes(run, "config.json")) if launch_identity is not None
              else read_json(run / "config.json"))
    if launch_identity is not None and os.environ.get(rl_config.LAUNCH_SETTINGS) != rl_config.settings_identity(config):
        raise ValueError("worker settings differ from launch")
    payload = rl_config.read_run(run, config, launched=launch_identity)
    if payload is not None:
        config.update(rl_config.projection(payload))
        if config.get("replay_retention") != POLICY:
            raise ValueError("versioned run replay policy differs from the managed policy")
        if version("stable-baselines3") != "2.7.1":
            raise ValueError(f"{payload['policy']['version']} requires stable-baselines3==2.7.1")
    configure_runtime()
    if payload is None:
        definition = (run / "course.json").read_text()
    else:
        course = archive_bytes(run, "course.json")
        if sha256(course).hexdigest() != config.get("course_sha256"):
            raise ValueError("course differs from frozen launch identity")
        definition = course.decode("utf-8")
        if json.loads(definition).get("id") != config.get("course_id"):
            raise ValueError("course ID differs from worker settings")
    reward_version = config.get("reward_version", REWARD_VERSION)
    if reward_version == route_course.REWARD_VERSION:
        batch_type, reward_type = route_course.RouteBatch, Rewards
    elif reward_version in GOAL_REWARD_VERSIONS:
        batch_type = GoalBatch
        reward_type = ControlRewards if reward_version == GOAL_REWARD_VERSION else GoalRewards
    elif reward_version == REWARD_VERSION:
        batch_type, reward_type = SixJumpBatch, Rewards
    elif reward_version in full_map.REWARD_VERSIONS and payload is not None:
        batch_type, reward_type = full_map.FullMapBatch, None
    else:
        raise ValueError(f"unsupported reward version {reward_version}")
    reward_kwargs = {} if reward_type is None else {"rewards": reward_type(**config["reward"])}
    with physics_snapshot(config["resources"], scratch=run) as (snapshot, physics):
        metadata = provenance(config, run, physics, payload)
        resume = prepare_resume(config, metadata, payload)
        resources = load_snapshot(Resources, snapshot)
    publisher_type = ManagedRecordings if "replay_retention" in config else BestRecording
    policy = {"policy": config["replay_retention"]} if publisher_type is ManagedRecordings else {}
    publisher = publisher_type(run, json.loads(definition), metadata["course_sha256"],
                               record_attempts=config.get("record_attempts", False), **policy)
    if (publisher.course_sha256 != config["course_sha256"]
            or publisher.geometry_sha256 != config["geometry_sha256"]):
        raise ValueError("frozen course differs from its launch hashes")
    write_json(run / "provenance.json", metadata)
    with ExitStack() as stack:
        history = History(run, stack, start, publisher, metadata["action_version"],
                          reached_available=reward_version not in experimental_rewards.VERSIONS)
        history.state("starting")
        settings = config["evaluation"]
        kwargs = dict(resources=resources, record=True, **reward_kwargs, **config["episode"])
        if batch_type is GoalBatch:
            kwargs["action_version"] = metadata["action_version"]
        elif batch_type is SixJumpBatch:
            kwargs["course_id"] = config.get("course_id", "six-jump")
        elif batch_type is full_map.FullMapBatch:
            kwargs["task"] = config["task_version"]
            kwargs["reward_version"] = reward_version
            kwargs["termination_version"] = config.get("termination_version")
        env = TrainingEnv(batch_type(definition, config["envs"], **kwargs), history, config["seed"])
        stack.callback(env.close)
        evaluation = batch_type(definition, settings["sampled_episodes"], **kwargs)
        stack.callback(evaluation.close)
        model = restore(config, env, metadata, resume)
        model.set_logger(configure(folder=str(run), format_strings=[]))
        print(f"Initialized PPO from {metadata['initialization']} with seed {config['seed']}.", flush=True)
        history.state()
        budget = Budget(history, config)
        base_ticks = model.num_timesteps
        rollout = config["ppo"]["n_steps"] * config["envs"]
        representative = evaluate(model, evaluation, settings, history, history.checkpoint(model), initial=True)
        history.state()
        while budget.reason() is None:
            env.episodes.clear()
            metrics = model.learn_window(rollout, env, callback=budget)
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
            history.state()

        reason = budget.reason()
        history.state("finalizing", reason=reason)
        # A partial rollout advanced the native worlds but did not update the policy or Adam.
        model.num_timesteps = base_ticks + history.trained_ticks
        if history.latest_checkpoint["trained_ticks"] != history.trained_ticks:
            evaluate(model, evaluation, settings, history, history.checkpoint(model), final=True)
        else:
            history.replay(*representative, ["final_policy"])
        status = "stopped" if reason == "stop requested" else "completed"
        history.state(status, reason=reason, discarded_rollout_ticks=history.ticks - history.trained_ticks)
        print(f"{status} after {history.ticks} environment ticks ({reason}).", flush=True)
