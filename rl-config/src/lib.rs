//! Versioned managed PPO configuration shared by native and Python consumers.
use serde::{Deserialize, Serialize, de};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt, io::Read};

pub const MAX_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedConfig {
    schema: u32,
    pub action: Version<u8>,
    pub observation: Version<u8>,
    pub reward: Reward,
    pub task: Task,
    // Absence preserves the schema-1 historical canonical bytes and bootstrap rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<Version<String>>,
    pub policy: Policy,
    pub training: Training,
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
    pub seconds: u64,
    #[serde(deserialize_with = "optional_steps")]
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

const MANAGED_POLICY: &str = "sb3_ppo_mlp_v1";
const DRAFT_FULL_MAP_POLICY: &str = "sb3_ppo_full_map_v1";
const FULL_MAP_POLICY: &str = "sb3_ppo_full_map_v2";
const TASK_NAMED: &str = "named_route_v1";
const TASK_MARKED: &str = "marked_route_v1";
const TASK_GOAL: &str = "custom_goal_v1";
const TASK_GUIDED: &str = "guided_parkour_v1";
const TASK_AUTONOMOUS: &str = "autonomous_parkour_v1";

// Registration records existing semantic IDs. Only the compatibility table
// below admits combinations to the versioned managed worker.
const ACTIONS: &[u8] = &[1, 2, 3, 4, 5, 6, 7];
const OBSERVATIONS: &[u8] = &[1, 2, 3, 4, 5, 6];
const REWARDS: &[&str] = &[
    "six_jump_route_v1",
    "m1_ordered_route_v1",
    "m1_goal_distance_v1",
    "m1_goal_distance_v2",
    "m1_goal_distance_v3",
    "m1_goal_distance_v4",
    "m1_goal_experiment_v5",
    "native_sparse_v1",
    "experimental_sparse_v1",
    "guided_potential_v1",
    "ordered_landing_v1",
    "goal_potential_v1",
];
const TASKS: &[&str] = &[
    TASK_NAMED,
    TASK_MARKED,
    TASK_GOAL,
    TASK_GUIDED,
    TASK_AUTONOMOUS,
    "parkour_landing_v1",
    "grounded_runway_approach_v1",
    "forward_takeoff_v1",
];
const POLICIES: &[&str] = &[MANAGED_POLICY, DRAFT_FULL_MAP_POLICY, FULL_MAP_POLICY];

fn optional_steps<'de, D: serde::Deserializer<'de>>(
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
        let experimental = matches!(
            reward,
            "experimental_sparse_v1"
                | "guided_potential_v1"
                | "ordered_landing_v1"
                | "goal_potential_v1"
        );
        match self.termination.as_ref().map(|contract| contract.version.as_str()) {
            Some("scored_deadline_v1") if experimental => {}
            None if !experimental => {}
            _ => return Err("incompatible termination version: experimental rewards require scored_deadline_v1; historical rewards retain their timeout contract".into()),
        }
        if experimental && self.policy.gamma != 0.995 {
            return Err("experimental reward v1 requires PPO gamma 0.995".into());
        }
        known("action", action, ACTIONS)?;
        known("observation", observation, OBSERVATIONS)?;
        known("reward", reward, REWARDS)?;
        known("task", task, TASKS)?;
        known("policy", policy, POLICIES)?;
        match (action, observation, reward, task, policy) {
            (3, 2, "six_jump_route_v1", TASK_NAMED, MANAGED_POLICY)
            | (3, 2, "m1_ordered_route_v1", TASK_MARKED, MANAGED_POLICY)
            | (
                3 | 4,
                3,
                "m1_goal_distance_v1" | "m1_goal_distance_v2" | "m1_goal_distance_v3",
                TASK_GOAL,
                MANAGED_POLICY,
            )
            | (5, 4, "m1_goal_distance_v4", TASK_GOAL, MANAGED_POLICY)
            | (7, 6, "native_sparse_v1", TASK_GUIDED | TASK_AUTONOMOUS, FULL_MAP_POLICY) => {}
            (7, 6, "experimental_sparse_v1", TASK_GUIDED | TASK_AUTONOMOUS, FULL_MAP_POLICY)
            | (7, 6, "guided_potential_v1" | "ordered_landing_v1", TASK_GUIDED, FULL_MAP_POLICY)
            | (7, 6, "goal_potential_v1", TASK_AUTONOMOUS, FULL_MAP_POLICY) => {}
            (7, 6, "native_sparse_v1", TASK_GUIDED | TASK_AUTONOMOUS, DRAFT_FULL_MAP_POLICY) => {
                return Err("pre-review full-map config requires its original build".into());
            }
            _ => {
                return Err(
                    "incompatible component versions for the versioned managed worker".into(),
                );
            }
        }
        self.reward.validate()?;
        self.task.validate()?;
        let training = &self.training;
        let evaluation = &training.evaluation;
        if training.envs == 0
            || training.seconds == 0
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
        // Serde's derived structs also accept positional sequences. The wire
        // schema requires named objects, with the typed pass enforcing unique keys.
        let value: serde_json::Value =
            serde_json::from_slice(input).map_err(|error| error.to_string())?;
        if !value.is_object()
            || [
                "action",
                "observation",
                "reward",
                "task",
                "policy",
                "training",
            ]
            .iter()
            .any(|key| !value[*key].is_object())
            || !value["training"]["evaluation"].is_object()
            || value
                .get("termination")
                .is_some_and(|contract| !contract.is_object())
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
        // Match the native range in src/environment.rs. Custom courses
        // retain the tighter limit used by the managed controller.
        let native_max = i32::MAX as u32;
        if !(1..=native_max).contains(&self.max_ticks)
            || (self.version != TASK_NAMED && self.max_ticks > 1200)
            || !self.fall_below_y.is_finite()
        {
            return Err("invalid task episode limits".into());
        }
        Ok(())
    }
}

impl Reward {
    fn validate(&self) -> Result<(), String> {
        if matches!(
            self.version.as_str(),
            "native_sparse_v1"
                | "experimental_sparse_v1"
                | "guided_potential_v1"
                | "ordered_landing_v1"
                | "goal_potential_v1"
        ) {
            return if self.coefficients.is_empty() {
                Ok(())
            } else {
                Err("this immutable reward version has no configurable coefficients".into())
            };
        }
        let route = matches!(
            self.version.as_str(),
            "six_jump_route_v1" | "m1_ordered_route_v1"
        );
        let controls = self.version == "m1_goal_distance_v4";
        let mut keys = vec!["finish", "progress", "fell", "timeout"];
        if route {
            keys.push("landing");
        } else {
            keys.extend(["tick", "away"]);
        }
        if controls {
            keys.extend(["jump", "sprint_transition", "crouch_transition"]);
        }
        let c = &self.coefficients;
        if c.len() != keys.len() || keys.iter().any(|key| !c.contains_key(*key)) {
            return Err("invalid reward coefficient fields for this version".into());
        }
        if c.values().any(|value| !value.is_finite())
            || c["finish"] <= 0.0
            || c["fell"] > 0.0
            || c["timeout"] > 0.0
        {
            return Err("invalid reward coefficients: require finite values, positive finish, and nonpositive fall and timeout".into());
        }

        let progress = c["progress"];
        if route {
            if !(0.0..=0.1 * c["landing"]).contains(&progress) || c["landing"] >= c["finish"] {
                return Err("invalid route reward coefficients: progress must be within 10% of landing, with landing below finish".into());
            }
        } else if !(0.0..=c["finish"] / 10.0).contains(&progress)
            || c["tick"] > 0.0
            || c["away"] > 0.0
            || (controls
                && (c["jump"] != 0.0
                    || c["away"] != 0.0
                    || c["sprint_transition"] > 0.0
                    || c["crouch_transition"] > 0.0))
        {
            return Err("invalid goal reward coefficients for this version".into());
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
    use super::{TASK_GOAL, TASK_MARKED, TASK_NAMED, Task};

    #[test]
    fn episode_tick_limits_match_native_and_custom_bounds() {
        let native_max = i32::MAX as u32;
        for (version, limit) in [
            (TASK_NAMED, native_max),
            (TASK_MARKED, 1200),
            (TASK_GOAL, 1200),
        ] {
            for max_ticks in [0, 1, 1200, 1201, native_max, native_max + 1] {
                let task = Task {
                    version: version.into(),
                    max_ticks,
                    fall_below_y: 60.0,
                };
                assert_eq!(
                    task.validate().is_ok(),
                    (1..=limit).contains(&max_ticks),
                    "{version} with {max_ticks} ticks"
                );
            }
        }
    }
}
