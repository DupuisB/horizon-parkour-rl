"""Compatibility checks for the managed worker's constant-schedule full-map PPO."""

from copy import deepcopy

from stable_baselines3.common.utils import ConstantSchedule, FloatSchedule
import torch

from horizon_parkour.map_policy import FullMapExtractorV2, FullMapPolicyV2
from horizon_parkour.ppo import TimedPPO
from horizon_parkour.staged_ppo import NativeTickBuffer
import rl_config


SEMANTICS = ("action_version", "observation_version", "reward_version", "termination_version")
SETTINGS = ("n_steps", "n_envs", "batch_size", "n_epochs", "learning_rate", "gamma", "gae_lambda",
            "ent_coef", "vf_coef", "max_grad_norm", "normalize_advantage", "target_kl",
            "use_sde", "sde_sample_freq", "rollout_buffer_class", "rollout_buffer_kwargs")


def semantics(metadata):
    return {key: metadata[key] for key in SEMANTICS}


def make_model(config, env):
    settings = deepcopy(config["ppo"])
    if config.get("policy_version") == rl_config.STAGED_POLICY:
        return TimedPPO(
            "MlpPolicy", env, device="cpu", seed=config["seed"],
            rollout_buffer_class=NativeTickBuffer, **settings,
        )
    settings["policy_kwargs"]["features_extractor_class"] = FullMapExtractorV2
    return TimedPPO(FullMapPolicyV2, env, device="cpu", seed=config["seed"], **settings)


def schedule_value(schedule):
    if schedule is None:
        return None
    if type(schedule) is not FloatSchedule or type(schedule.value_schedule) is not ConstantSchedule:
        raise ValueError("checkpoint PPO schedule must be constant")
    return schedule.value_schedule.val


def optimizer_groups(policy):
    names = {parameter: name for name, parameter in policy.named_parameters()}
    return [
        {**group, "params": [names.get(param) for param in group["params"]]}
        for group in policy.optimizer.param_groups
    ]


def verify_optimizer(model, expected, steps):
    optimizer = model.policy.optimizer
    if (type(optimizer) is not type(expected.policy.optimizer)
            or optimizer_groups(model.policy) != optimizer_groups(expected.policy)):
        raise ValueError("checkpoint PPO optimizer parameter groups mismatch")

    if not steps:
        if optimizer.state:
            raise ValueError("untrained checkpoint has optimizer state")
        return
    if optimizer.state.keys() != set(model.policy.parameters()):
        raise ValueError("checkpoint PPO optimizer is missing parameter state")
    for parameter, state in optimizer.state.items():
        if (state.keys() != {"step", "exp_avg", "exp_avg_sq"}
                or not isinstance(state["step"], torch.Tensor)
                or state["step"].numel() != 1 or state["step"].item() != steps):
            raise ValueError("checkpoint PPO optimizer step mismatch")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = state[key]
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape
                    or tensor.dtype != parameter.dtype or not torch.isfinite(tensor).all()):
                raise ValueError(f"checkpoint PPO optimizer state mismatch: {key}")


def verify_model(model, expected, row, metadata):
    recorded_semantics = getattr(model, "parkour_semantics", None)
    if recorded_semantics != semantics(metadata):
        raise ValueError("checkpoint PPO action, observation or reward semantics mismatch")
    for key in SETTINGS:
        if key == "ent_coef" and expected.rollout_buffer_class is NativeTickBuffer:
            if model.ent_coef not in (0.015, 0.006, 0.002):
                raise ValueError("checkpoint PPO adaptive entropy coefficient out of range")
            continue
        if getattr(model, key) != getattr(expected, key):
            raise ValueError(f"checkpoint PPO setting mismatch: {key}")
    for key in ("lr_schedule", "clip_range", "clip_range_vf"):
        if schedule_value(getattr(model, key)) != schedule_value(getattr(expected, key)):
            raise ValueError(f"checkpoint PPO schedule mismatch: {key}")
    if (model.action_space != expected.action_space or model.observation_space != expected.observation_space
            or model.policy.action_space != expected.policy.action_space
            or model.policy.observation_space != expected.policy.observation_space):
        raise ValueError("checkpoint PPO spaces mismatch")
    if (model.policy_class is not expected.policy_class or model.policy_kwargs != expected.policy_kwargs
            or repr(model.policy) != repr(expected.policy)
            or type(model.policy.action_dist) is not type(expected.policy.action_dist)):
        raise ValueError("checkpoint PPO policy architecture mismatch")

    rollout = expected.n_steps * expected.n_envs
    ticks = row["model_ticks"]
    if (type(model.num_timesteps) is not int or model.num_timesteps != ticks
            or ticks % rollout or row["trained_ticks"] % rollout):
        raise ValueError("checkpoint model timestep mismatch")
    trained_ticks = getattr(model, "parkour_trained_ticks", None)
    if type(trained_ticks) is not int or trained_ticks != row["trained_ticks"]:
        raise ValueError("checkpoint run-local trained tick mismatch")
    epochs = ticks // rollout * expected.n_epochs
    if model._n_updates != epochs:
        raise ValueError("checkpoint PPO inherited update count mismatch")
    verify_optimizer(model, expected, epochs * (rollout // expected.batch_size))
