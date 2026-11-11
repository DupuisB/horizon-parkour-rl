//! Seeded construction of level, separated parkour platforms in course format v1.

use crate::course::{
    Block, BlockId, BlockPos, Course, CourseError, CourseId, FORMAT_VERSION, Goal, Spawn,
};
use std::{error::Error, fmt, ops::RangeInclusive};

const PLATFORM_Y: i32 = 63;
const MAX_PLATFORMS: u8 = 6;
const MAX_DIMENSION: u8 = 8;
const MAX_BLOCKS: usize = MAX_PLATFORMS as usize * MAX_DIMENSION as usize * MAX_DIMENSION as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CourseFamily {
    Straight,
    Diagonal,
    Sequence,
}

impl CourseFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::Straight => "straight",
            Self::Diagonal => "diagonal",
            Self::Sequence => "sequence",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratorConfig {
    pub family: CourseFamily,
    /// Empty rows along +Z between adjacent platforms, sampled per jump.
    pub gap: RangeInclusive<u8>,
    /// Magnitude of X displacement between platform origins, sampled per jump.
    /// Nonzero displacements receive a seeded sign.
    pub lateral: RangeInclusive<u8>,
    /// Size along X, sampled per platform.
    pub width: RangeInclusive<u8>,
    /// Size along Z, sampled per platform.
    pub depth: RangeInclusive<u8>,
    /// Exact number of platforms, including start and goal.
    pub platform_count: u8,
    /// Block budget for the largest possible course with this configuration.
    pub max_blocks: usize,
}

impl GeneratorConfig {
    pub fn new(family: CourseFamily) -> Self {
        let (lateral, platform_count) = match family {
            CourseFamily::Straight => (0..=0, 2),
            CourseFamily::Diagonal => (1..=2, 2),
            CourseFamily::Sequence => (0..=2, 4),
        };
        Self {
            family,
            gap: 1..=3,
            lateral,
            width: 2..=4,
            depth: 2..=4,
            platform_count,
            max_blocks: 64,
        }
    }

    fn validate(&self) -> Result<usize, GenerationError> {
        let (lateral_bounds, platform_counts) = match self.family {
            CourseFamily::Straight => (0..=0, 2..=2),
            CourseFamily::Diagonal => (1..=4, 2..=2),
            CourseFamily::Sequence => (0..=4, 3..=MAX_PLATFORMS),
        };
        for (name, range, bounds) in [
            ("gap", &self.gap, 1..=6),
            ("lateral displacement", &self.lateral, lateral_bounds),
            ("platform width", &self.width, 1..=MAX_DIMENSION),
            ("platform depth", &self.depth, 1..=MAX_DIMENSION),
        ] {
            if range.is_empty() || !bounds.contains(range.start()) || !bounds.contains(range.end())
            {
                return Err(GenerationError::InvalidParameter(name));
            }
        }
        if !platform_counts.contains(&self.platform_count) {
            return Err(GenerationError::InvalidParameter("platform count"));
        }
        if !(1..=MAX_BLOCKS).contains(&self.max_blocks) {
            return Err(GenerationError::InvalidParameter("maximum block count"));
        }
        let largest_course = usize::from(self.platform_count)
            * usize::from(*self.width.end())
            * usize::from(*self.depth.end());
        if largest_course > self.max_blocks {
            return Err(GenerationError::BlockBudget {
                required: largest_course,
                limit: self.max_blocks,
            });
        }
        Ok(largest_course)
    }
}

/// Generates complete geometry from a seed and a validated configuration.
pub fn generate_course(seed: u64, config: &GeneratorConfig) -> Result<Course, GenerationError> {
    let largest_course = config.validate()?;
    let mut random = SplitMix64(seed);
    let start = BlockPos {
        x: 0,
        y: PLATFORM_Y,
        z: 0,
    };
    let mut min = start;
    let mut max = start;
    let mut blocks = Vec::with_capacity(largest_course);
    for platform in 0..config.platform_count {
        if platform > 0 {
            let lateral = random.sample(&config.lateral);
            let sign = if random.next() & 1 == 0 { -1 } else { 1 };
            min.x += sign * lateral;
            // A positive gap separates the inclusive Z ranges regardless of X displacement.
            min.z = max.z + 1 + random.sample(&config.gap);
        }
        max = BlockPos {
            x: min.x + random.sample(&config.width) - 1,
            y: min.y,
            z: min.z + random.sample(&config.depth) - 1,
        };
        let id = if platform + 1 == config.platform_count {
            BlockId::Cobblestone
        } else {
            BlockId::Stone
        };
        for x in min.x..=max.x {
            for z in min.z..=max.z {
                blocks.push(Block {
                    position: BlockPos { x, y: min.y, z },
                    id,
                });
            }
        }
    }
    blocks.sort_unstable_by_key(|block| block.position);

    let course = Course {
        format_version: FORMAT_VERSION,
        id: CourseId(format!(
            "m5a-{}-{seed:016x}-n{}-g{}-{}-l{}-{}-w{}-{}-d{}-{}",
            config.family.name(),
            config.platform_count,
            config.gap.start(),
            config.gap.end(),
            config.lateral.start(),
            config.lateral.end(),
            config.width.start(),
            config.width.end(),
            config.depth.start(),
            config.depth.end(),
        )),
        blocks,
        spawn: Spawn {
            position: [
                f64::from(start.x) + 0.5,
                f64::from(start.y + 1),
                f64::from(start.z) + 0.5,
            ],
            yaw: 0.0,
            pitch: 0.0,
        },
        goal: Goal { min, max },
        route: None,
    };
    course.validate().map_err(GenerationError::Course)?;
    let jumps = i32::from(config.platform_count - 1);
    let max_shift = jumps * i32::from(*config.lateral.end());
    let x_bounds = -max_shift..max_shift + i32::from(*config.width.end());
    let z_bounds = 0..i32::from(config.platform_count) * i32::from(*config.depth.end())
        + jumps * i32::from(*config.gap.end());
    if course.blocks.len() > largest_course
        || course.blocks.iter().any(|block| {
            let pos = block.position;
            pos.y != PLATFORM_Y || !x_bounds.contains(&pos.x) || !z_bounds.contains(&pos.z)
        })
    {
        return Err(GenerationError::InvalidGeometry(
            "blocks exceed configured bounds",
        ));
    }
    // The centered spawn fits over a single supporting cube. All blocks are below
    // its feet, so the full standing hitbox and the goal have clear space above.
    if course
        .blocks
        .binary_search_by_key(&start, |block| block.position)
        .is_err()
    {
        return Err(GenerationError::InvalidGeometry("spawn lacks support"));
    }
    Ok(course)
}

#[derive(Debug)]
pub enum GenerationError {
    InvalidParameter(&'static str),
    BlockBudget { required: usize, limit: usize },
    InvalidGeometry(&'static str),
    Course(CourseError),
}

impl fmt::Display for GenerationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(name) => {
                write!(f, "{name} is outside the supported generator bounds")
            }
            Self::BlockBudget { required, limit } => write!(
                f,
                "configuration may need {required} blocks, exceeding the limit of {limit}"
            ),
            Self::InvalidGeometry(reason) => write!(f, "invalid generated geometry: {reason}"),
            Self::Course(error) => write!(f, "generated course failed v1 validation: {error}"),
        }
    }
}

impl Error for GenerationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Course(error) => Some(error),
            _ => None,
        }
    }
}

pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn sample(&mut self, range: &RangeInclusive<u8>) -> i32 {
        let span = u64::from(range.end() - range.start()) + 1;
        i32::from(*range.start()) + (self.next() % span) as i32
    }
}
