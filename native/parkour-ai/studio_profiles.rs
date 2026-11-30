use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile(pub &'static str);

impl Default for Profile {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Profile {
    pub const DEFAULT: Self = Self("A1");

    pub fn definition(self) -> &'static Definition {
        definitions()
            .iter()
            .find(|def| def.id == self.0)
            .expect("bundled Studio profile")
    }

    pub fn unavailable(self, has_route: bool) -> Option<&'static str> {
        if self.definition().requires_route && !has_route {
            Some("Add valid intermediate targets in the course editor.")
        } else {
            None
        }
    }
}

#[derive(Deserialize)]
pub struct Definition {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub action: u8,
    #[serde(default)]
    pub force_forward: bool,
    pub observation: u8,
    pub reward: &'static str,
    pub task: &'static str,
    pub policy: &'static str,
    pub termination: &'static str,
    pub requires_route: bool,
    pub episode_ticks: u32,
}

impl Definition {
    pub fn profile(&self) -> Profile {
        Profile(self.id)
    }
}

pub fn definitions() -> &'static [Definition] {
    static DEFINITIONS: OnceLock<Vec<Definition>> = OnceLock::new();
    DEFINITIONS.get_or_init(|| {
        serde_json::from_str(include_str!("studio-profiles.json")).expect("bundled Studio profiles")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    Action(u8),
    Observation(u8),
    Reward(&'static str),
}

impl Version {
    pub fn matches(self, definition: &Definition) -> bool {
        match self {
            Self::Action(version) => version == definition.action,
            Self::Observation(version) => version == definition.observation,
            Self::Reward(version) => version == definition.reward,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Action,
    Observation,
    Reward,
}

impl Component {
    pub fn title(self) -> &'static str {
        match self {
            Self::Action => "Action version",
            Self::Observation => "Observation version",
            Self::Reward => "Reward version",
        }
    }

    pub fn value(self, def: &Definition) -> Version {
        match self {
            Self::Action => Version::Action(def.action),
            Self::Observation => Version::Observation(def.observation),
            Self::Reward => Version::Reward(def.reward),
        }
    }
}

impl Version {
    pub fn label(self) -> String {
        match self {
            Self::Action(version) | Self::Observation(version) => format!("v{version}"),
            Self::Reward(version) => version.into(),
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Action(7) => "Held movement, camera, jump, sprint and crouch controls.",
            Self::Observation(6) => "Full course map with player state and task features.",
            Self::Observation(7) => "Player state and ego-frame next-landing features.",
            _ => "",
        }
    }
}

pub fn version_rows(
    action: u8,
    observation: u8,
    reward: &str,
    task: &str,
    policy: &str,
    termination: &str,
) -> [String; 5] {
    [
        format!("Action v{action}   ·   Observation v{observation}"),
        format!("Reward  {reward}"),
        format!("Task  {task}"),
        format!("PPO  {policy}"),
        format!("Termination  {termination}"),
    ]
}

pub fn digest_lines(label: &str, digest: &str) -> Vec<String> {
    let mut lines = vec![label.into()];
    lines.extend(
        digest
            .as_bytes()
            .chunks(32)
            .map(|part| String::from_utf8_lossy(part).into_owned()),
    );
    lines
}
