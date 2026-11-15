use serde::Deserialize;
use std::sync::OnceLock;

pub const HISTORICAL_TIMEOUT: &str = "Historical timeout (bootstrap)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile(pub &'static str);

impl Default for Profile {
    fn default() -> Self {
        Self::M9A
    }
}

impl Profile {
    pub const M9A: Self = Self("managed_m9a");
    pub const LEGACY: Self = Self("managed_named_route");

    pub fn definition(self) -> &'static Definition {
        definitions()
            .iter()
            .find(|def| def.id == self.0)
            .expect("bundled Studio profile")
    }

    pub fn unavailable(self, built_in_six_jump: bool, has_route: bool) -> Option<&'static str> {
        if self == Self::LEGACY && !built_in_six_jump {
            Some("Select the built-in six-jump course.")
        } else if self.definition().requires_route && !has_route {
            Some("Add valid intermediate targets in the course editor.")
        } else {
            None
        }
    }
}

#[derive(Deserialize)]
pub struct Definition {
    id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub action: u8,
    pub observation: u8,
    pub reward: &'static str,
    pub task: &'static str,
    pub policy: &'static str,
    pub termination: Option<&'static str>,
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
            Self::Action(3) => "Original discrete route movement.",
            Self::Action(5) => "Relative steering with sprint and crouch toggles.",
            Self::Action(7) => "Held movement, camera, jump, sprint and crouch controls.",
            Self::Observation(2) => "Original route movement and target features.",
            Self::Observation(4) => "Goal and local terrain with control state.",
            Self::Observation(6) => "Full course map with player state and task features.",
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
