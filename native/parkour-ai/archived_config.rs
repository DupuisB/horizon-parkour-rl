use crate::{
    replay_files::ReplayDirectory,
    resolved_config::ResolvedConfig,
    studio_profiles::{HISTORICAL_TIMEOUT, definitions, digest_lines, version_rows},
};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, Visitor},
};
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, fmt, io::ErrorKind, path::Path};

const IDENTITY: &str = "resolved_config_sha256";
const RESOLVED: &str = "resolved-config.json";
const FULL_MAP_POLICY: &str = "sb3_ppo_full_map_v2";
const VERSION_KEYS: [&str; 3] = ["policy_version", "task_version", "termination_version"];
pub const UNAVAILABLE: &str = "Archived effective configuration unavailable";

pub struct Display {
    pub rows: Vec<String>,
    pub reward: Option<String>,
    pub autonomous: bool,
}

pub fn read(root: &Path, directory: &ReplayDirectory, run: &str, data: &str) -> Display {
    match read_display(root, directory, run, data) {
        Ok(display) => display,
        Err(error) => {
            log::debug!("Parkour archived configuration for {run}: {error}");
            Display {
                rows: vec![UNAVAILABLE.into()],
                reward: None,
                autonomous: false,
            }
        }
    }
}

fn read_display(
    root: &Path,
    directory: &ReplayDirectory,
    run: &str,
    data: &str,
) -> Result<Display, String> {
    let config: Value = serde_json::from_str(data).map_err(|e| e.to_string())?;
    let archive = format!("{run}/{RESOLVED}");
    if config.get(IDENTITY).is_none() {
        // A missing identity with a surviving sidecar is a damaged versioned
        // archive. Inspect the entry itself so a dangling link cannot hide it.
        match root.join(&archive).symlink_metadata() {
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(historical(&config)),
            Err(error) => return Err(error.to_string()),
            Ok(_) => return Err("run is missing its resolved config identity".into()),
        }
    }
    let strict: UniqueJson = serde_json::from_str(data).map_err(|e| e.to_string())?;
    let config = serde_json::to_value(strict).map_err(|e| e.to_string())?;
    let identity = config[IDENTITY]
        .as_str()
        .ok_or("invalid resolved config identity")?;
    let bytes = ResolvedConfig::read(directory.open_file(&archive)?)?;
    let resolved = ResolvedConfig::load(&bytes, identity)?;
    check_projection(&config, &resolved)?;

    let termination = resolved.termination.as_ref().map(|v| v.version.as_str());
    let mut rows = vec!["Verified archived configuration".into()];
    rows.extend(semantic_rows(
        resolved.action.version,
        resolved.observation.version,
        &resolved.reward.version,
        &resolved.task.version,
        &resolved.policy.version,
        termination,
    ));
    rows.push(format!("Budget  {} seconds", resolved.training.seconds));
    rows.push(format!("Episode cap  {} ticks", resolved.task.max_ticks));
    rows.push(format!("Fall below Y  {}", resolved.task.fall_below_y));
    append_source(&mut rows, &config);
    rows.extend(digest_lines("Config SHA-256", identity));
    Ok(Display {
        rows,
        reward: Some(resolved.reward.version),
        autonomous: resolved.task.version == "autonomous_parkour_v1",
    })
}

fn check_projection(config: &Value, resolved: &ResolvedConfig) -> Result<(), String> {
    // Mirror the existing worker projection in scripts/rl_config.py. Versioned
    // MLP archives omit task, policy and termination keys from config.json.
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
        ("episode".into(), json!({"max_ticks": resolved.task.max_ticks, "fall_below_y": resolved.task.fall_below_y})),
        ("ppo".into(), Value::Object(policy)),
    ]);
    if resolved.policy.version == FULL_MAP_POLICY {
        training.insert("policy_version".into(), json!(resolved.policy.version));
        training.insert("task_version".into(), json!(resolved.task.version));
    }
    if let Some(termination) = &resolved.termination {
        training.insert("termination_version".into(), json!(termination.version));
    }
    let mut actual = Map::new();
    for key in training.keys() {
        let value = config
            .get(key)
            .ok_or_else(|| format!("missing worker setting {key}"))?;
        actual.insert(key.clone(), value.clone());
    }
    if VERSION_KEYS
        .iter()
        .any(|key| config.get(key).is_some() && !training.contains_key(*key))
    {
        return Err("unexpected worker version setting".into());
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

fn historical(config: &Value) -> Display {
    let reward = config["reward_version"]
        .as_str()
        .unwrap_or("six_jump_route_v1");
    let goal_distance = reward.starts_with("m1_goal_distance_");
    let number = |key: &str| config[key].as_u64().and_then(|n| u8::try_from(n).ok());
    let action = number("action_version").unwrap_or(3);
    let observation = number("observation_version").unwrap_or(if goal_distance { 3 } else { 2 });
    let task = config["task_version"].as_str().unwrap_or(match reward {
        "six_jump_route_v1" => "named_route_v1",
        "m1_ordered_route_v1" => "marked_route_v1",
        _ if goal_distance => "custom_goal_v1",
        _ => "Unavailable",
    });
    let policy = config["policy_version"]
        .as_str()
        .unwrap_or("sb3_ppo_mlp_v1");
    let mut rows = vec!["Historical run metadata".into()];
    rows.extend(semantic_rows(
        action,
        observation,
        reward,
        task,
        policy,
        config["termination_version"].as_str(),
    ));
    if let Some(seconds) = config["seconds"].as_u64() {
        rows.push(format!("Budget  {seconds} seconds"));
    }
    if let (Some(max), Some(fall)) = (
        config["episode"]["max_ticks"].as_u64(),
        config["episode"]["fall_below_y"].as_f64(),
    ) {
        rows.push(format!("Episode cap  {max} ticks"));
        rows.push(format!("Fall below Y  {fall}"));
    }
    append_source(&mut rows, config);
    Display {
        rows,
        reward: Some(reward.into()),
        autonomous: task == "autonomous_parkour_v1",
    }
}

fn semantic_rows(
    action: u8,
    observation: u8,
    reward: &str,
    task: &str,
    policy: &str,
    termination: Option<&str>,
) -> Vec<String> {
    let profile = definitions().iter().find(|def| {
        (
            def.action,
            def.observation,
            def.reward,
            def.task,
            def.policy,
            def.termination,
        ) == (action, observation, reward, task, policy, termination)
    });
    profile
        .into_iter()
        .map(|def| def.label.into())
        .chain(version_rows(
            action,
            observation,
            reward,
            task,
            policy,
            termination.unwrap_or(HISTORICAL_TIMEOUT),
        ))
        .collect()
}

fn append_source(rows: &mut Vec<String>, config: &Value) {
    if let Some(digest) = config["course_sha256"].as_str() {
        rows.extend(digest_lines("Source SHA-256", digest));
    }
}

// As with the worker's archive_json, reject duplicate keys at any level when
// authenticating versioned metadata. Historical display remains permissive.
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
