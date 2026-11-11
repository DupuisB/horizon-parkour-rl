//! Bounded snapshots for Creative authoring. This module is also built into the staged client.

use serde::{Deserialize, Serialize};

pub type Cell = [i32; 3];

const MAX_SIDE: i64 = 64;
const MAX_CELLS: i64 = 16_384;
pub const MAX_BLOCKS: usize = 8_192;

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct SpawnMarker {
    pub position: [f64; 3],
    pub yaw: f64,
    pub pitch: f64,
}

impl SpawnMarker {
    pub fn standing(position: [f64; 3], yaw: f32, pitch: f32) -> Result<Self, String> {
        let [x, y, z] = position;
        if !(-30_000_000.0..30_000_000.0).contains(&x)
            || !(-30_000_000.0..30_000_000.0).contains(&z)
            || !(-63.0..=320.0).contains(&y)
            || y.fract() != 0.0
        {
            return Err("Stand on a full block's top face to mark spawn.".into());
        }
        if !yaw.is_finite() || !(-90.0..=90.0).contains(&pitch) {
            return Err("Spawn facing is outside the course angle range.".into());
        }
        let yaw = f64::from(yaw) % 360.0;
        let yaw = if yaw >= 180.0 {
            yaw - 360.0
        } else if yaw < -180.0 {
            yaw + 360.0
        } else {
            yaw
        };
        Ok(Self {
            position,
            yaw,
            pitch: f64::from(pitch),
        })
    }
}

/// Private transport to the course writer. Only the writer produces M1 JSON.
#[derive(Debug, Deserialize, Serialize)]
pub struct Snapshot {
    pub blocks: Vec<(Cell, String)>,
    pub spawn: SpawnMarker,
    pub goal: Cell,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_max: Option<Cell>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub route: Vec<Cell>,
}

pub fn validate_name(name: &str) -> Result<(), String> {
    let alphanumeric = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let mut bytes = name.bytes();
    if name.len() <= 64
        && bytes.next().is_some_and(alphanumeric)
        && bytes.all(|b| alphanumeric(b) || matches!(b, b'-' | b'_'))
    {
        Ok(())
    } else {
        Err("Use a 1–64 character name matching [a-z0-9][a-z0-9_-]*.".into())
    }
}

pub struct Region {
    min: Cell,
    max: Cell,
}

impl Region {
    /// Level height is (bottom Y, number of layers).
    pub fn new(a: Cell, b: Cell, (bottom, height): (i32, i32)) -> Result<Self, String> {
        let min = std::array::from_fn(|axis| a[axis].min(b[axis]));
        let max = std::array::from_fn(|axis| a[axis].max(b[axis]));
        if min[1] < bottom.max(-64) || max[1] >= (bottom + height).min(320) {
            return Err("Selection is outside the exportable world height.".into());
        }
        for axis in [0, 2] {
            if min[axis] < -30_000_000 || max[axis] >= 30_000_000 {
                return Err("Selection is outside the M1 horizontal coordinate range.".into());
            }
        }
        let sides: [i64; 3] =
            std::array::from_fn(|axis| i64::from(max[axis]) - i64::from(min[axis]) + 1);
        if sides.iter().any(|&side| side > MAX_SIDE) || sides.iter().product::<i64>() > MAX_CELLS {
            return Err(format!(
                "Selection exceeds {MAX_SIDE} blocks per axis or {MAX_CELLS} total cells."
            ));
        }
        Ok(Self { min, max })
    }

    pub fn bounds(&self) -> (Cell, Cell) {
        (self.min, self.max)
    }

    pub fn dimensions(&self) -> Cell {
        std::array::from_fn(|axis| self.max[axis] - self.min[axis] + 1)
    }

    pub fn contains(&self, cell: Cell) -> bool {
        (0..3).all(|axis| (self.min[axis]..=self.max[axis]).contains(&cell[axis]))
    }

    pub fn check_loaded(&self, loaded: impl Fn(Cell) -> bool) -> Result<(), String> {
        for cx in (self.min[0] >> 4)..=(self.max[0] >> 4) {
            for cz in (self.min[2] >> 4)..=(self.max[2] >> 4) {
                if !loaded([cx << 4, self.min[1], cz << 4]) {
                    return Err(format!(
                        "Chunk ({cx}, {cz}) is unloaded. Move closer and retry."
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn cells(&self) -> impl Iterator<Item = Cell> + '_ {
        (self.min[0]..=self.max[0]).flat_map(move |x| {
            (self.min[1]..=self.max[1])
                .flat_map(move |y| (self.min[2]..=self.max[2]).map(move |z| [x, y, z]))
        })
    }

    /// Takes one bounded server-side snapshot. The read callback returns None for unavailable cells.
    pub fn capture(
        &self,
        spawn: SpawnMarker,
        goal: Cell,
        [player_width, player_height]: [f64; 2],
        loaded: impl Fn(Cell) -> bool,
        read: impl Fn(Cell) -> Option<String>,
    ) -> Result<Snapshot, String> {
        let [x, y, z] = spawn.position;
        let feet = spawn.position.map(|value| value.floor() as i32);
        let support = [feet[0], feet[1] - 1, feet[2]];
        if !self.contains(support) {
            return Err("The block beneath spawn must be inside the selection.".into());
        }
        if !self.contains(goal) {
            return Err("The goal block must be inside the selection.".into());
        }
        self.check_loaded(loaded)?;

        let read = |cell| {
            read(cell).ok_or_else(|| format!("Block {cell:?} is unavailable in the loaded world."))
        };
        let mut blocks = Vec::new();
        for cell in self.cells() {
            let state = read(cell)?;
            if is_air(&state) {
                continue;
            }
            if !is_platform(&state) {
                return Err(format!("Unsupported block {state} at {cell:?}."));
            }
            if blocks.len() == MAX_BLOCKS {
                return Err(format!("Selection exceeds {MAX_BLOCKS} non-air blocks."));
            }
            blocks.push((cell, state));
        }
        if !is_platform(&read(support)?) {
            return Err(format!(
                "Spawn needs stone or cobblestone support at {support:?}."
            ));
        }
        if !is_platform(&read(goal)?) {
            return Err(format!(
                "Goal needs a stone or cobblestone block at {goal:?}."
            ));
        }

        let half = player_width / 2.0;
        // The occupied cells of the standing hitbox, with exclusive upper faces.
        for bx in (x - half).floor() as i32..(x + half).ceil() as i32 {
            for by in feet[1]..(y + player_height).ceil() as i32 {
                for bz in (z - half).floor() as i32..(z + half).ceil() as i32 {
                    let cell = [bx, by, bz];
                    let state = read(cell)?;
                    if !is_air(&state) {
                        return Err(format!(
                            "Spawn clearance is blocked by {state} at {cell:?}."
                        ));
                    }
                }
            }
        }
        let above = [goal[0], goal[1] + 1, goal[2]];
        let state = read(above)?;
        if !is_air(&state) {
            return Err(format!(
                "Goal surface is obstructed by {state} at {above:?}."
            ));
        }
        Ok(Snapshot {
            blocks,
            spawn,
            goal,
            goal_max: None,
            route: Vec::new(),
        })
    }
}

pub fn is_platform(state: &str) -> bool {
    matches!(state, "minecraft:stone" | "minecraft:cobblestone")
}

pub fn is_air(state: &str) -> bool {
    matches!(
        state,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}
