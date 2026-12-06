//! Versioned managed PPO configuration shared by native and Python consumers.
use serde::{Deserialize, Serialize, de};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt, io::Read};

pub const MAX_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedConfig {
    schema: u32,
    pub action: Action,
    pub observation: Version<u8>,
    pub reward: Reward,
    pub task: Task,
    pub termination: Version<String>,
    pub policy: Policy,
    pub training: Training,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Action {
    pub version: u8,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force_forward: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Version<T> {
    pub version: T,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reward {
    pub version: String,
    #[serde(deserialize_with = "coefficients")]
    pub coefficients: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
pub struct RewardParameter {
    pub key: &'static str,
    pub label: &'static str,
    pub default: f64,
}

pub fn reward_parameters(version: &str) -> &'static [RewardParameter] {
    static PARAMETERS: std::sync::OnceLock<BTreeMap<&'static str, Vec<RewardParameter>>> =
        std::sync::OnceLock::new();
    PARAMETERS
        .get_or_init(|| {
            serde_json::from_str(include_str!(
                "../../python/horizon_parkour/reward_parameters.json"
            ))
            .expect("bundled reward parameters")
        })
        .get(version)
        .map_or(&[], Vec::as_slice)
}

pub fn valid_reward_coefficient(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub version: String,
    pub max_ticks: u32,
    pub fall_below_y: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub version: String,
    pub net_arch: [u32; 2],
    pub n_steps: u32,
    pub batch_size: u32,
    pub n_epochs: u32,
    pub learning_rate: f64,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub ent_coef: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Training {
    pub seed: u32,
    pub envs: u32,
    #[serde(deserialize_with = "optional_u64")]
    pub seconds: Option<u64>,
    #[serde(deserialize_with = "optional_u64")]
    pub steps: Option<u64>,
    pub record_attempts: bool,
    pub evaluation: Evaluation,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    pub every_ticks: u64,
    pub every_seconds: u64,
    pub sampled_episodes: u32,
    pub policy_seed: u32,
    pub world_seed: u32,
}

pub const FULL_MAP_POLICY: &str = "sb3_ppo_full_map_v2";
pub const STAGED_POLICY: &str = "sb3_ppo_staged_v1";
const TASK_GUIDED: &str = "guided_parkour_v1";
const TASK_AUTONOMOUS: &str = "autonomous_parkour_v1";
const TASK_STAGED: &str = "staged_parkour_v1";
const TERMINATION: &str = "scored_deadline_v1";

const REWARDS: &[&str] = &[
    "experimental_sparse_v1",
    "guided_potential_v1",
    "ordered_landing_v1",
    "ordered_landing_v2",
    "goal_potential_v1",
    "staged_v1",
];
const TASKS: &[&str] = &[TASK_GUIDED, TASK_AUTONOMOUS, TASK_STAGED];

fn optional_u64<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u64>, D::Error> {
    Option::deserialize(deserializer)
}

fn coefficients<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, f64>, D::Error> {
    struct Coefficients;
    impl<'de> de::Visitor<'de> for Coefficients {
        type Value = BTreeMap<String, f64>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a map of unique reward coefficients")
        }

        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut values = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, f64>()? {
                if values.insert(key.clone(), value).is_some() {
                    return Err(de::Error::custom(format!(
                        "duplicate reward coefficient: {key}"
                    )));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(Coefficients)
}

fn known<T: PartialEq + fmt::Display>(kind: &str, value: T, versions: &[T]) -> Result<(), String> {
    if versions.contains(&value) {
        Ok(())
    } else {
        Err(format!("unknown {kind} version: {value}"))
    }
}

impl ResolvedConfig {
    fn validate(&self) -> Result<(), String> {
        if self.schema != 1 {
            return Err(format!("unsupported config schema: {}", self.schema));
        }
        let action = self.action.version;
        let observation = self.observation.version;
        let reward = self.reward.version.as_str();
        let task = self.task.version.as_str();
        let policy = self.policy.version.as_str();
        known("action", action, &[7])?;
        known("observation", observation, &[6, 7])?;
        known("reward", reward, REWARDS)?;
        known("task", task, TASKS)?;
        known("policy", policy, &[FULL_MAP_POLICY, STAGED_POLICY])?;
        if self.action.force_forward && policy != FULL_MAP_POLICY {
            return Err(
                "incompatible component versions: holding forward requires a full-map policy"
                    .into(),
            );
        }
        if self.termination.version != TERMINATION {
            return Err(format!(
                "unsupported termination version: {}",
                self.termination.version
            ));
        }
        if self.policy.gamma != 0.995 {
            return Err("experimental reward v1 requires PPO gamma 0.995".into());
        }
        match (observation, reward, task, policy) {
            (6, "experimental_sparse_v1", TASK_GUIDED | TASK_AUTONOMOUS, FULL_MAP_POLICY)
            | (
                6,
                "guided_potential_v1" | "ordered_landing_v1" | "ordered_landing_v2",
                TASK_GUIDED,
                FULL_MAP_POLICY,
            )
            | (6, "goal_potential_v1", TASK_AUTONOMOUS, FULL_MAP_POLICY)
            | (7, "staged_v1", TASK_STAGED, STAGED_POLICY) => {}
            _ => {
                return Err(
                    "incompatible component versions for the versioned managed worker".into(),
                );
            }
        }
        let parameters = reward_parameters(reward);
        for (key, &value) in &self.reward.coefficients {
            if !parameters.iter().any(|parameter| parameter.key == key) {
                return Err(format!("unknown reward coefficient for {reward}: {key}"));
            }
            if !valid_reward_coefficient(value) {
                return Err(format!(
                    "reward coefficient {key} must be finite and nonnegative"
                ));
            }
        }
        self.task.validate()?;
        let training = &self.training;
        let evaluation = &training.evaluation;
        if training.envs == 0
            || training.seconds.is_some_and(|seconds| seconds == 0)
            || training
                .steps
                .is_some_and(|steps| steps < u64::from(training.envs))
            || evaluation.every_seconds == 0
            || evaluation.every_ticks == 0
            || evaluation.sampled_episodes == 0
        {
            return Err("invalid training budget or evaluation settings".into());
        }
        self.policy.validate(training.envs)
    }

    /// Validate input and serialize it in the schema's fixed field order.
    pub fn canonicalize(input: &[u8]) -> Result<Vec<u8>, String> {
        let config = Self::parse(input)?;
        config.encode()
    }

    /// Accept only canonical bytes bound to the supplied lowercase SHA-256.
    pub fn load(input: &[u8], expected_sha256: &str) -> Result<Self, String> {
        let config = Self::parse(input)?;
        if input != config.encode()? {
            return Err("resolved config is not canonical JSON".into());
        }
        if format!("{:x}", Sha256::digest(input)) != expected_sha256 {
            return Err("resolved config SHA-256 mismatch".into());
        }
        Ok(config)
    }

    fn parse(input: &[u8]) -> Result<Self, String> {
        if input.len() > MAX_BYTES {
            return Err("resolved config exceeds size limit".into());
        }
        let value: serde_json::Value =
            serde_json::from_slice(input).map_err(|error| error.to_string())?;
        if !value.is_object()
            || [
                "action",
                "observation",
                "reward",
                "task",
                "termination",
                "policy",
                "training",
            ]
            .iter()
            .any(|key| !value[*key].is_object())
            || !value["training"]["evaluation"].is_object()
        {
            return Err("resolved config and its groups must be JSON objects".into());
        }
        let config: Self = serde_json::from_slice(input).map_err(|error| error.to_string())?;
        config.validate()?;
        Ok(config)
    }

    fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub fn read(input: impl Read) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        input
            .take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        if bytes.len() > MAX_BYTES {
            return Err("resolved config exceeds size limit".into());
        }
        Ok(bytes)
    }
}

impl Task {
    fn validate(&self) -> Result<(), String> {
        if !(1..=1200).contains(&self.max_ticks) || !self.fall_below_y.is_finite() {
            return Err("invalid task episode limits".into());
        }
        Ok(())
    }
}

impl Policy {
    fn validate(&self, envs: u32) -> Result<(), String> {
        let rollout = u64::from(self.n_steps) * u64::from(envs);
        if self.net_arch != [128, 128]
            || self.n_epochs == 0
            || self.batch_size < 2
            || !rollout.is_multiple_of(u64::from(self.batch_size))
            || rollout < u64::from(self.batch_size)
            || !(0.0 < self.learning_rate && self.learning_rate.is_finite())
            || !(0.0..=1.0).contains(&self.gamma)
            || !(0.0..=1.0).contains(&self.gae_lambda)
            || !(0.0 < self.clip_range && self.clip_range <= 1.0)
            || self.ent_coef < 0.0
            || !self.ent_coef.is_finite()
        {
            return Err("invalid PPO policy architecture, rollout or coefficients".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FULL_MAP_POLICY, ResolvedConfig, STAGED_POLICY, TASK_AUTONOMOUS, TASK_GUIDED, TASK_STAGED,
        Task,
    };
    use serde_json::json;

    #[test]
    fn episode_tick_limits_match_bounds() {
        for version in [TASK_GUIDED, TASK_AUTONOMOUS, TASK_STAGED] {
            for max_ticks in [0, 1, 600, 1200, 1201] {
                let task = Task {
                    version: version.into(),
                    max_ticks,
                    fall_below_y: 60.0,
                };
                assert_eq!(
                    task.validate().is_ok(),
                    (1..=1200).contains(&max_ticks),
                    "{version} with {max_ticks} ticks"
                );
            }
        }
    }

    #[test]
    fn staged_profile_requires_matching_observation_reward_task_and_policy() {
        let valid = json!({
            "schema": 1,
            "action": {"version": 7},
            "observation": {"version": 7},
            "reward": {"version": "staged_v1", "coefficients": {}},
            "task": {"version": TASK_STAGED, "max_ticks": 80, "fall_below_y": 59.0},
            "termination": {"version": "scored_deadline_v1"},
            "policy": {
                "version": STAGED_POLICY,
                "net_arch": [128, 128],
                "n_steps": 64,
                "batch_size": 256,
                "n_epochs": 4,
                "learning_rate": 0.0003,
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.015
            },
            "training": {
                "seed": 20261107,
                "envs": 8,
                "seconds": 60,
                "steps": null,
                "record_attempts": true,
                "evaluation": {
                    "every_ticks": 32768,
                    "every_seconds": 300,
                    "sampled_episodes": 15,
                    "policy_seed": 61337,
                    "world_seed": 92611
                }
            }
        });
        let canonical = ResolvedConfig::canonicalize(&serde_json::to_vec(&valid).unwrap()).unwrap();
        assert!(ResolvedConfig::canonicalize(&canonical).is_ok());

        for mutate in [
            |cfg: &mut serde_json::Value| cfg["action"]["force_forward"] = json!(true),
            |cfg: &mut serde_json::Value| cfg["observation"]["version"] = json!(6),
            |cfg: &mut serde_json::Value| cfg["reward"]["version"] = json!("ordered_landing_v1"),
            |cfg: &mut serde_json::Value| cfg["task"]["version"] = json!(TASK_GUIDED),
            |cfg: &mut serde_json::Value| cfg["policy"]["version"] = json!(FULL_MAP_POLICY),
        ] {
            let mut bad = valid.clone();
            mutate(&mut bad);
            let error =
                ResolvedConfig::canonicalize(&serde_json::to_vec(&bad).unwrap()).unwrap_err();
            assert!(error.contains("incompatible component"), "{error}");
        }
    }

    #[test]
    fn unlimited_seconds_and_ordered_landing_v2_contracts() {
        let mut valid = json!({
            "schema": 1,
            "action": {"version": 7},
            "observation": {"version": 6},
            "reward": {"version": "ordered_landing_v2", "coefficients": {}},
            "task": {"version": TASK_GUIDED, "max_ticks": 600, "fall_below_y": 59.0},
            "termination": {"version": "scored_deadline_v1"},
            "policy": {
                "version": FULL_MAP_POLICY,
                "net_arch": [128, 128],
                "n_steps": 256,
                "batch_size": 256,
                "n_epochs": 4,
                "learning_rate": 0.0003,
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.015
            },
            "training": {
                "seed": 20261107,
                "envs": 8,
                "seconds": null,
                "steps": null,
                "record_attempts": true,
                "evaluation": {
                    "every_ticks": 131072,
                    "every_seconds": 300,
                    "sampled_episodes": 3,
                    "policy_seed": 61337,
                    "world_seed": 92611
                }
            }
        });
        let canonical = ResolvedConfig::canonicalize(&serde_json::to_vec(&valid).unwrap()).unwrap();
        assert!(ResolvedConfig::canonicalize(&canonical).is_ok());

        valid["training"]["seconds"] = json!(0);
        let error = ResolvedConfig::canonicalize(&serde_json::to_vec(&valid).unwrap()).unwrap_err();
        assert!(error.contains("invalid training budget"), "{error}");
    }
}
