//! Versioned static course geometry, independent of any game's world storage.

use serde::{Deserialize, Serialize};
use std::{collections::HashSet, error::Error, fmt, fs, io, path::Path};

pub const FORMAT_VERSION: u32 = 1;
pub const ROUTE_VERSION: u32 = 1;
pub const MAX_ROUTE_TARGETS: usize = 64;

const HORIZONTAL_LIMIT: i32 = 30_000_000;
const MIN_BLOCK_Y: i32 = -64;
const MAX_BLOCK_Y_EXCLUSIVE: i32 = 320;

/// A stable, author-assigned identifier for a course.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CourseId(pub String);

/// The integer minimum corner of a unit block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl BlockPos {
    fn in_bounds(self) -> bool {
        let horizontal = -HORIZONTAL_LIMIT..HORIZONTAL_LIMIT;
        horizontal.contains(&self.x)
            && horizontal.contains(&self.z)
            && (MIN_BLOCK_Y..MAX_BLOCK_Y_EXCLUSIVE).contains(&self.y)
    }
}

/// Full blocks with no configurable state in format version 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub enum BlockId {
    #[serde(rename = "minecraft:stone")]
    Stone,
    #[serde(rename = "minecraft:cobblestone")]
    Cobblestone,
}

impl TryFrom<String> for BlockId {
    type Error = String;

    fn try_from(id: String) -> Result<Self, Self::Error> {
        match id.as_str() {
            "minecraft:stone" => Ok(Self::Stone),
            "minecraft:cobblestone" => Ok(Self::Cobblestone),
            _ => Err(format!("unsupported block ID {id:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub position: BlockPos,
    pub id: BlockId,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spawn {
    /// Player feet center in [x, y, z] order.
    pub position: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
}

/// Inclusive corners of a rectangle of target blocks on a single Y layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Goal {
    pub min: BlockPos,
    pub max: BlockPos,
}

/// Explicit intermediate landing targets, in the order authored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub version: u32,
    pub targets: Vec<BlockPos>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Course {
    pub format_version: u32,
    pub id: CourseId,
    pub blocks: Vec<Block>,
    pub spawn: Spawn,
    pub goal: Goal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Route>,
}

impl Course {
    /// Parses and validates JSON, then puts blocks in (x, y, z) order.
    pub fn from_json(json: &str) -> Result<Self, CourseError> {
        #[derive(Deserialize)]
        struct VersionHeader {
            format_version: u32,
        }

        let header: VersionHeader = serde_json::from_str(json)?;
        check_version(header.format_version)?;

        let mut course: Self = serde_json::from_str(json)?;
        course.validate()?;
        course.blocks.sort_unstable_by_key(|block| block.position);
        Ok(course)
    }

    /// Validates the course and writes canonical, pretty-printed JSON with a final newline.
    pub fn to_json(&self) -> Result<String, CourseError> {
        self.validate()?;
        let mut canonical = self.clone();
        canonical
            .blocks
            .sort_unstable_by_key(|block| block.position);
        let mut json = serde_json::to_string_pretty(&canonical)?;
        json.push('\n');
        Ok(json)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, CourseError> {
        Self::from_json(&fs::read_to_string(path)?)
    }

    /// Checks version, identity, static geometry, spawn and goal.
    pub fn validate(&self) -> Result<(), CourseError> {
        check_version(self.format_version)?;
        let mut id = self.id.0.bytes();
        if !id.next().is_some_and(is_id_alphanumeric)
            || !id.all(|byte| is_id_alphanumeric(byte) || matches!(byte, b'_' | b'-'))
        {
            return Err(CourseError::InvalidCourseId);
        }

        if self.blocks.is_empty() {
            return Err(CourseError::EmptyGeometry);
        }
        let mut occupied = HashSet::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let pos = block.position;
            if !pos.in_bounds() {
                return Err(CourseError::BlockOutOfBounds(pos));
            }
            if !occupied.insert(pos) {
                return Err(CourseError::DuplicateBlock(pos));
            }
        }

        let feet_cell = self.spawn.feet_cell()?;
        if occupied.contains(&feet_cell) {
            return Err(CourseError::SpawnInsideBlock(feet_cell));
        }
        self.goal.validate(&self.blocks)?;
        if let Some(route) = &self.route {
            let spawn_support = BlockPos {
                y: feet_cell.y - 1,
                ..feet_cell
            };
            route.validate(&occupied, spawn_support, self.goal)?;
        }
        Ok(())
    }
}

impl Route {
    fn validate(
        &self,
        occupied: &HashSet<BlockPos>,
        spawn_support: BlockPos,
        goal: Goal,
    ) -> Result<(), CourseError> {
        let invalid = |message| CourseError::InvalidRoute(message);
        if self.version != ROUTE_VERSION {
            return Err(invalid(format!("unsupported version {}", self.version)));
        }
        if !(1..=MAX_ROUTE_TARGETS).contains(&self.targets.len()) {
            return Err(invalid(format!("expected 1–{MAX_ROUTE_TARGETS} targets")));
        }
        let mut seen = HashSet::new();
        for &target in &self.targets {
            if !occupied.contains(&target) {
                return Err(invalid(format!("target {target:?} has no exported block")));
            }
            if !seen.insert(target) {
                return Err(invalid(format!("duplicate target {target:?}")));
            }
            if target == spawn_support || goal.contains(target) {
                return Err(invalid(format!(
                    "target {target:?} overlaps spawn support or goal"
                )));
            }
            if (1..=2).any(|offset| {
                occupied.contains(&BlockPos {
                    y: target.y + offset,
                    ..target
                })
            }) {
                return Err(invalid(format!(
                    "target {target:?} lacks standing clearance"
                )));
            }
        }
        Ok(())
    }
}

impl Spawn {
    fn feet_cell(self) -> Result<BlockPos, CourseError> {
        let [x, y, z] = self.position;
        let limit = f64::from(HORIZONTAL_LIMIT);
        let horizontal = -limit..limit;
        let vertical = f64::from(MIN_BLOCK_Y)..=f64::from(MAX_BLOCK_Y_EXCLUSIVE);
        if !horizontal.contains(&x) || !vertical.contains(&y) || !horizontal.contains(&z) {
            return Err(CourseError::InvalidSpawnPosition);
        }
        if !(-180.0..180.0).contains(&self.yaw) {
            return Err(CourseError::InvalidYaw);
        }
        if !(-90.0..=90.0).contains(&self.pitch) {
            return Err(CourseError::InvalidPitch);
        }
        Ok(BlockPos {
            x: x.floor() as i32,
            y: y.floor() as i32,
            z: z.floor() as i32,
        })
    }
}

impl Goal {
    fn contains(self, pos: BlockPos) -> bool {
        pos.y == self.min.y
            && (self.min.x..=self.max.x).contains(&pos.x)
            && (self.min.z..=self.max.z).contains(&pos.z)
    }

    fn validate(self, blocks: &[Block]) -> Result<(), CourseError> {
        let Self { min, max } = self;
        if !min.in_bounds() || !max.in_bounds() || min.y != max.y || min.x > max.x || min.z > max.z
        {
            return Err(CourseError::InvalidGoalBounds);
        }

        let mut supported = 0;
        for block in blocks {
            let pos = block.position;
            if !(min.x..=max.x).contains(&pos.x) || !(min.z..=max.z).contains(&pos.z) {
                continue;
            }
            if pos.y == min.y {
                supported += 1;
            }
            if pos.y == min.y + 1 {
                return Err(CourseError::ObstructedGoal(pos));
            }
        }

        // With unique block positions, the count proves coverage without scanning empty space.
        let width = i64::from(max.x) - i64::from(min.x) + 1;
        let depth = i64::from(max.z) - i64::from(min.z) + 1;
        if supported != width * depth {
            return Err(CourseError::MissingGoalSupport);
        }
        Ok(())
    }
}

fn is_id_alphanumeric(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

fn check_version(version: u32) -> Result<(), CourseError> {
    if version != FORMAT_VERSION {
        return Err(CourseError::UnsupportedVersion(version));
    }
    Ok(())
}

#[derive(Debug)]
pub enum CourseError {
    Io(io::Error),
    Json(serde_json::Error),
    UnsupportedVersion(u32),
    InvalidCourseId,
    EmptyGeometry,
    BlockOutOfBounds(BlockPos),
    DuplicateBlock(BlockPos),
    InvalidSpawnPosition,
    InvalidYaw,
    InvalidPitch,
    SpawnInsideBlock(BlockPos),
    InvalidGoalBounds,
    MissingGoalSupport,
    ObstructedGoal(BlockPos),
    InvalidRoute(String),
}

impl fmt::Display for CourseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "course I/O error: {error}"),
            Self::Json(error) => write!(f, "invalid course JSON: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(
                    f,
                    "unsupported course format version {version}; expected {FORMAT_VERSION}"
                )
            }
            Self::InvalidCourseId => write!(f, "course ID must match [a-z0-9][a-z0-9_-]*"),
            Self::EmptyGeometry => write!(f, "course must place at least one block"),
            Self::BlockOutOfBounds(pos) => write!(f, "block position out of bounds: {pos:?}"),
            Self::DuplicateBlock(pos) => write!(f, "duplicate block position: {pos:?}"),
            Self::InvalidSpawnPosition => {
                write!(f, "spawn feet must be finite and within course bounds")
            }
            Self::InvalidYaw => write!(f, "spawn yaw must be within [-180, 180) degrees"),
            Self::InvalidPitch => write!(f, "spawn pitch must be within [-90, 90] degrees"),
            Self::SpawnInsideBlock(pos) => write!(f, "spawn feet are inside a block at {pos:?}"),
            Self::InvalidGoalBounds => write!(
                f,
                "goal corners must form an ordered, in-bounds rectangle on one Y layer"
            ),
            Self::MissingGoalSupport => {
                write!(f, "goal rectangle must be fully supported by placed blocks")
            }
            Self::ObstructedGoal(pos) => write!(f, "block at {pos:?} obstructs the goal surface"),
            Self::InvalidRoute(message) => write!(f, "Invalid route: {message}"),
        }
    }
}

impl Error for CourseError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for CourseError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<serde_json::Error> for CourseError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}
