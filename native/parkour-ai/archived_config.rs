use crate::{
    replay_files::ReplayDirectory,
    resolved_config::{ResolvedConfig, reward_parameters},
    studio_profiles::{definitions, digest_lines, version_rows},
};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, Visitor},
};
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, fmt, path::Path};

const IDENTITY: &str = "resolved_config_sha256";
const RESOLVED: &str = "resolved-config.json";
pub const UNAVAILABLE: &str = "Archived effective configuration unavailable";

pub struct Display {
    pub rows: Vec<String>,
    pub reward: Option<String>,
    pub autonomous: bool,
    pub profile_id: Option<&'static str>,
    pub profile_label: Option<&'static str>,
}

pub fn read(_root: &Path, directory: &ReplayDirectory, run: &str, data: &str) -> Display {
    match read_display(directory, run, data) {
        Ok(display) => display,
        Err(error) => {
            log::debug!("Parkour archived configuration for {run}: {error}");
            let (profile_id, profile_label) = unverified_profile(data);
            Display {
                rows: vec![UNAVAILABLE.into()],
                reward: None,
                autonomous: false,
                profile_id,
                profile_label,
            }
        }
    }
}

fn unverified_profile(data: &str) -> (Option<&'static str>, Option<&'static str>) {
    let Ok(config) = serde_json::from_str::<Value>(data) else {
        return (None, None);
    };
    let (
        Some(action),
        Some(observation),
        Some(reward),
        Some(task),
        Some(policy),
        Some(termination),
    ) = (
        config["action_version"]
            .as_u64()
            .and_then(|v| u8::try_from(v).ok()),
        config["observation_version"]
            .as_u64()
            .and_then(|v| u8::try_from(v).ok()),
        config["reward_version"].as_str(),
        config["task_version"].as_str(),
        config["policy_version"].as_str(),
        config["termination_version"].as_str(),
    )
    else {
        return (None, None);
    };
    matched_profile(
        action,
        config["force_forward"].as_bool().unwrap_or_default(),
        observation,
        reward,
        task,
        policy,
        termination,
    )
    .map_or((None, None), |def| (Some(def.id), Some(def.label)))
}

fn read_display(directory: &ReplayDirectory, run: &str, data: &str) -> Result<Display, String> {
    let strict: UniqueJson = serde_json::from_str(data).map_err(|e| e.to_string())?;
    let config = serde_json::to_value(strict).map_err(|e| e.to_string())?;
    let identity = config[IDENTITY]
        .as_str()
        .ok_or("run is missing its resolved config identity")?;
    let archive = format!("{run}/{RESOLVED}");
    let bytes = ResolvedConfig::read(directory.open_file(&archive)?)?;
    let resolved = ResolvedConfig::load(&bytes, identity)?;
    check_projection(&config, &resolved)?;

    let mut rows = vec!["Verified archived configuration".into()];
    let profile = matched_profile(
        resolved.action.version,
        resolved.action.force_forward,
        resolved.observation.version,
        &resolved.reward.version,
        &resolved.task.version,
        &resolved.policy.version,
        &resolved.termination.version,
    );
    rows.extend(profile.map(|def| def.label.to_owned()));
    rows.extend(version_rows(
        resolved.action.version,
        resolved.observation.version,
        &resolved.reward.version,
        &resolved.task.version,
        &resolved.policy.version,
        &resolved.termination.version,
    ));
    rows.push(match resolved.training.seconds {
        Some(seconds) => format!("Budget  {seconds} seconds"),
        None => "Budget  Unlimited".into(),
    });
    rows.push(format!(
        "{}  {} ticks",
        if resolved.task.version == "staged_parkour_v1" {
            "Stage hop cap"
        } else {
            "Episode cap"
        },
        resolved.task.max_ticks
    ));
    rows.push(format!("Fall below Y  {}", resolved.task.fall_below_y));
    rows.extend(
        reward_parameters(&resolved.reward.version)
            .iter()
            .map(|parameter| {
                let value = resolved
                    .reward
                    .coefficients
                    .get(parameter.key)
                    .copied()
                    .unwrap_or(parameter.default);
                format!("{}  {value}", parameter.label)
            }),
    );
    if let Some(digest) = config["course_sha256"].as_str() {
        rows.extend(digest_lines("Source SHA-256", digest));
    }
    rows.extend(digest_lines("Config SHA-256", identity));
    Ok(Display {
        rows,
        reward: Some(resolved.reward.version),
        autonomous: resolved.task.version == "autonomous_parkour_v1",
        profile_id: profile.map(|def| def.id),
        profile_label: profile.map(|def| def.label),
    })
}

fn check_projection(config: &Value, resolved: &ResolvedConfig) -> Result<(), String> {
    let mut training = as_object(&resolved.training)?;
    let mut policy = as_object(&resolved.policy)?;
    policy.remove("version");
    let architecture = policy
        .remove("net_arch")
        .expect("serialized policy architecture");
    policy.insert("policy_kwargs".into(), json!({"net_arch": architecture}));
    training.extend([
        ("action_version".into(), json!(resolved.action.version)),
        ("observation_version".into(), json!(resolved.observation.version)),
        ("reward_version".into(), json!(resolved.reward.version)),
        ("reward".into(), json!(resolved.reward.coefficients)),
        ("policy_version".into(), json!(resolved.policy.version)),
        ("task_version".into(), json!(resolved.task.version)),
        ("termination_version".into(), json!(resolved.termination.version)),
        ("episode".into(), json!({"max_ticks": resolved.task.max_ticks, "fall_below_y": resolved.task.fall_below_y})),
        ("ppo".into(), Value::Object(policy)),
    ]);
    if resolved.action.force_forward {
        training.insert("force_forward".into(), json!(true));
    } else if config.get("force_forward").is_some() {
        return Err("worker settings differ from resolved config".into());
    }
    let mut actual = Map::new();
    for key in training.keys() {
        let value = config
            .get(key)
            .ok_or_else(|| format!("missing worker setting {key}"))?;
        actual.insert(key.clone(), value.clone());
    }
    let mut expected = Value::Object(training);
    let mut actual = Value::Object(actual);
    expected.sort_all_objects();
    actual.sort_all_objects();
    if expected.to_string() != actual.to_string() {
        return Err("worker settings differ from resolved config".into());
    }
    Ok(())
}

fn as_object(value: &impl Serialize) -> Result<Map<String, Value>, String> {
    let Value::Object(object) = serde_json::to_value(value).map_err(|e| e.to_string())? else {
        return Err("expected resolved config object".into());
    };
    Ok(object)
}

fn matched_profile(
    action: u8,
    force_forward: bool,
    observation: u8,
    reward: &str,
    task: &str,
    policy: &str,
    termination: &str,
) -> Option<&'static crate::studio_profiles::Definition> {
    definitions().iter().find(|def| {
        (
            def.action,
            def.force_forward,
            def.observation,
            def.reward,
            def.task,
            def.policy,
            def.termination,
        ) == (
            action,
            force_forward,
            observation,
            reward,
            task,
            policy,
            termination,
        )
    })
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum UniqueJson {
    Object(#[serde(deserialize_with = "unique_fields")] BTreeMap<String, UniqueJson>),
    Array(Vec<UniqueJson>),
    Number(serde_json::Number),
    String(String),
    Bool(bool),
    Null,
}

fn unique_fields<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, UniqueJson>, D::Error> {
    struct UniqueFields;
    impl<'de> Visitor<'de> for UniqueFields {
        type Value = BTreeMap<String, UniqueJson>;
        fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
            out.write_str("an object with unique fields")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut fields = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if fields.insert(key, value).is_some() {
                    return Err(de::Error::custom("duplicate worker config field"));
                }
            }
            Ok(fields)
        }
    }
    deserializer.deserialize_map(UniqueFields)
}
