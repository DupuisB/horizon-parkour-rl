//! Independent parkour episodes driven by Horizon's controlled movement tick.

use crate::course::{BlockId, BlockPos, Course, CourseError, Goal};
use horizon_client_lib::{
    assets::Assets,
    chunk::Chunk,
    collisions,
    motion::{MotionResources, MotionWorld, PlayerMotion},
    sprint::Keys,
    world::World,
};
use horizon_core::{geometry::Vec3, random::LegacyRandom};
use horizon_world::{
    block_collision::BlockCollisionRegistry,
    registry::{BlockRegistry, BlockStateId},
};
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

const DEFAULT_WORLD_SEED: i64 = 42;
const CONTACT_EPSILON: f64 = 1e-6;

/// Prepared Minecraft Java 26.3 tables. Load once and borrow for each course.
pub struct HorizonResources {
    assets: Assets,
    collisions: BlockCollisionRegistry<'static>,
    motion: MotionResources,
}

impl HorizonResources {
    pub fn load(root: impl AsRef<Path>) -> Result<Self, EnvironmentError> {
        let root = root.as_ref();
        let movement_table = root.join("movement-properties.nbt");
        if !movement_table.is_file() {
            return Err(EnvironmentError::MissingMovementTable(movement_table));
        }
        let load_error = |stage, source| {
            EnvironmentError::Horizon(format!("loading {stage} from {}: {source}", root.display()))
        };
        let assets = Assets::load(root).map_err(|error| load_error("assets", error))?;
        let collisions = collisions::load(root, assets.registry)
            .map_err(|error| load_error("collisions", error))?;
        let motion = MotionResources::load(root, &assets)
            .map_err(|error| load_error("motion tables", error))?;
        Ok(Self {
            assets,
            collisions,
            motion,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeConfig {
    /// The episode truncates after this many controlled ticks unless it terminates first.
    pub max_ticks: u32,
    /// Falling strictly below this world Y coordinate terminates the episode.
    pub fall_below_y: f64,
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        Self {
            max_ticks: 200,
            fall_below_y: -64.0,
        }
    }
}

/// Held keys for one tick. Opposing movement keys cancel under Horizon's keyboard rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerAction {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sprint: bool,
    pub sneak: bool,
    /// Optional absolute Minecraft yaw in degrees in [-180, 180), applied before movement.
    pub yaw: Option<f32>,
}

impl PlayerAction {
    fn keys(self) -> Keys {
        Keys {
            forward: self.forward,
            backward: self.backward,
            left: self.left,
            right: self.right,
            jump: self.jump,
            sprint: self.sprint,
            shift: self.sneak,
            ..Keys::default()
        }
    }
}

fn default_requested_keys() -> Keys {
    Keys {
        sprint: true,
        ..Keys::default()
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum JumpGate {
    Level,
    #[default]
    Edge,
    Buffered,
}

pub(crate) const JUMP_BUFFER_TICKS: u8 = 4;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlAdapter {
    pub jump: JumpGate,
    pub sprint_at_reset: bool,
    pub force_sprint_off: bool,
    pub double_tap: bool,
}

impl Default for ControlAdapter {
    fn default() -> Self {
        Self {
            jump: JumpGate::Edge,
            sprint_at_reset: true,
            force_sprint_off: true,
            double_tap: false,
        }
    }
}

impl ControlAdapter {
    fn reset_keys(self) -> Keys {
        Keys {
            sprint: self.sprint_at_reset,
            ..default_requested_keys()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// Feet center in world [X, Y, Z], with +X east, +Y up and +Z south.
    pub position: [f64; 3],
    /// Horizon's stored post-tick velocity in blocks per tick, in world [X, Y, Z].
    pub velocity: [f64; 3],
    /// Degrees. Zero faces +Z and +90 faces -X.
    pub yaw: f32,
    pub grounded: bool,
    pub sprinting: bool,
    pub supporting_block: Option<BlockPos>,
    /// Number of completed episode ticks. Reset starts at zero.
    pub tick: u32,
    /// Goal top-face center minus player feet, in world [X, Y, Z].
    pub goal_offset: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Failure {
    Fell,
    InvalidPlayerState,
    PhysicsError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeStatus {
    Running,
    Success,
    Failure(Failure),
    Truncated,
}

impl EpisodeStatus {
    pub fn terminated(self) -> bool {
        matches!(self, Self::Success | Self::Failure(_))
    }

    pub fn truncated(self) -> bool {
        self == Self::Truncated
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub observation: Observation,
    pub status: EpisodeStatus,
    pub reward: f64,
}

#[derive(Debug)]
pub enum EnvironmentError {
    Course(CourseError),
    InvalidConfig,
    SpawnObstructed,
    MissingMovementTable(PathBuf),
    Horizon(String),
    InvalidYaw,
    EpisodeFinished(EpisodeStatus),
    UnknownEnvironment(usize),
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Course(error) => error.fmt(f),
            Self::InvalidConfig => write!(
                f,
                "fall threshold must be finite and max ticks must be within 1..={}",
                i32::MAX
            ),
            Self::SpawnObstructed => {
                write!(f, "the standing player hitbox intersects course geometry")
            }
            Self::MissingMovementTable(path) => {
                write!(f, "missing Horizon movement table {}", path.display())
            }
            Self::Horizon(error) => write!(f, "Horizon: {error}"),
            Self::InvalidYaw => write!(f, "action yaw must be within [-180, 180) degrees"),
            Self::EpisodeFinished(status) => {
                write!(f, "episode is {status:?}; reset before stepping")
            }
            Self::UnknownEnvironment(id) => write!(f, "no parkour environment with ID {id}"),
        }
    }
}

impl Error for EnvironmentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Course(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum BatchError {
    ActionCount {
        expected: usize,
        actual: usize,
    },
    /// Preflight rejected this slot. No episode advanced.
    Rejected {
        env_id: usize,
        source: EnvironmentError,
    },
    /// Horizon failed during a tick. Results contain the completed active slots
    /// before env_id in slot order. The failed slot requires reset.
    Physics {
        env_id: usize,
        completed: Vec<StepResult>,
        source: EnvironmentError,
    },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ActionCount { expected, actual } => {
                write!(f, "expected {expected} batch actions, got {actual}")
            }
            Self::Rejected { env_id, source } => {
                write!(f, "batch rejected at slot {env_id}: {source}")
            }
            Self::Physics {
                env_id,
                source,
                completed,
            } => {
                write!(
                    f,
                    "batch stopped at slot {env_id} after {} successful ticks: {source}",
                    completed.len()
                )
            }
        }
    }
}

impl Error for BatchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ActionCount { .. } => None,
            Self::Rejected { source, .. } | Self::Physics { source, .. } => Some(source),
        }
    }
}

/// Initial conditions for one slot in a `ParkourEnvironmentSet`.
#[derive(Clone, Copy, Debug)]
pub struct EnvironmentSpec<'a> {
    pub course: &'a Course,
    pub config: EpisodeConfig,
    /// Seed for Horizon's world RNG, restored on every reset.
    pub world_seed: i64,
}

/// Fixed set of episodes with zero-based IDs in construction order.
pub struct ParkourEnvironmentSet<'a> {
    environments: Vec<ParkourEnvironment<'a>>,
}

impl<'a> ParkourEnvironmentSet<'a> {
    #[cfg(feature = "python")]
    pub(crate) fn emitted_jump(&self, env_id: usize) -> bool {
        use horizon_client_lib::{health::HealthEvent, motion::MotionEvent};

        self.environments[env_id].player.events.iter().any(|event| {
            matches!(
                event,
                MotionEvent::Health(HealthEvent::Statistic { name: "jump", .. })
            )
        })
    }

    #[cfg(feature = "python")]
    pub(crate) fn landed_on(&self, env_id: usize) -> Option<BlockPos> {
        self.environments[env_id].landed_on
    }

    #[cfg(feature = "python")]
    pub(crate) fn requested_keys(&self, env_id: usize) -> Option<Keys> {
        self.environments[env_id].requested_keys
    }

    #[cfg(feature = "python")]
    pub(crate) fn control_state(
        &self,
        env_id: usize,
    ) -> (bool, i32, u8, horizon_client_lib::pose::Pose) {
        let env = &self.environments[env_id];
        (
            env.jump_ready(),
            env.player.no_jump_delay,
            env.jump_buffer,
            env.player.pose,
        )
    }

    /// Builds each world independently using one prepared resource bundle.
    pub fn new(
        resources: &'a HorizonResources,
        specs: &[EnvironmentSpec<'_>],
    ) -> Result<Self, EnvironmentError> {
        Self::with_controls(resources, specs, None)
    }

    pub(crate) fn with_controls(
        resources: &'a HorizonResources,
        specs: &[EnvironmentSpec<'_>],
        controls: Option<ControlAdapter>,
    ) -> Result<Self, EnvironmentError> {
        let mut environments = Vec::with_capacity(specs.len());
        for spec in specs {
            let mut environment = ParkourEnvironment::with_seed(
                spec.course,
                resources,
                spec.config,
                spec.world_seed,
            )?;
            if let Some(controls) = controls {
                environment.controls = controls;
                environment.requested_keys = Some(controls.reset_keys());
            }
            environments.push(environment);
        }
        Ok(Self { environments })
    }

    /// Resets only the selected episode.
    pub fn reset(&mut self, env_id: usize) -> Result<Observation, EnvironmentError> {
        Ok(self.environment_mut(env_id)?.reset())
    }

    /// Replaces the selected slot's world RNG seed and resets the episode.
    pub fn reset_seeded(
        &mut self,
        env_id: usize,
        world_seed: i64,
    ) -> Result<Observation, EnvironmentError> {
        let env = self.environment_mut(env_id)?;
        env.initial_random = LegacyRandom::new(world_seed);
        Ok(env.reset())
    }

    /// Advances only the selected episode by one tick.
    pub fn step(
        &mut self,
        env_id: usize,
        action: PlayerAction,
    ) -> Result<StepResult, EnvironmentError> {
        self.environment_mut(env_id)?.step(action)
    }

    /// Advances every slot once, taking one action per slot and returning results in ID order.
    /// An empty set accepts an empty batch. A wrong length, invalid yaw or finished
    /// episode rejects the entire batch before stepping. Callers reset slots explicitly.
    /// A native tick error stops the batch and returns the completed prefix.
    pub fn step_batch(&mut self, actions: &[PlayerAction]) -> Result<Vec<StepResult>, BatchError> {
        self.step_slots(actions.iter().copied().map(Some))
    }

    /// Steps only slots with an action. A skipped slot may be in any episode
    /// state. Results are compacted into ascending slot order.
    pub fn step_masked(
        &mut self,
        actions: &[Option<PlayerAction>],
    ) -> Result<Vec<StepResult>, BatchError> {
        self.step_slots(actions.iter().copied())
    }

    fn step_slots(
        &mut self,
        actions: impl ExactSizeIterator<Item = Option<PlayerAction>> + Clone,
    ) -> Result<Vec<StepResult>, BatchError> {
        if actions.len() != self.environments.len() {
            return Err(BatchError::ActionCount {
                expected: self.environments.len(),
                actual: actions.len(),
            });
        }
        for (env_id, (env, action)) in self.environments.iter().zip(actions.clone()).enumerate() {
            if let Some(action) = action {
                env.validate_step(action)
                    .map_err(|source| BatchError::Rejected { env_id, source })?;
            }
        }

        let mut results = Vec::with_capacity(actions.len());
        for (env_id, (env, action)) in self.environments.iter_mut().zip(actions).enumerate() {
            let Some(action) = action else { continue };
            match env.step_validated(action) {
                Ok(result) => results.push(result),
                Err(source) => {
                    return Err(BatchError::Physics {
                        env_id,
                        completed: results,
                        source,
                    });
                }
            }
        }
        Ok(results)
    }

    #[cfg(all(test, feature = "python"))]
    pub(crate) fn clear_player_attributes_for_test(&mut self, env_id: usize) {
        use horizon_world::attributes::{
            entity::Catalog,
            live::{Identities, LiveAttributes},
        };
        let catalog = Catalog::from_json(&serde_json::json!({
            "data_version": horizon_world::DATA_VERSION,
            "attributes": [],
            "entities": {"minecraft:player": {}}
        }))
        .unwrap();
        let next: Box<dyn Identities> = Box::new(|| 0);
        self.environments[env_id].player.attributes =
            LiveAttributes::new(Arc::new(catalog), "minecraft:player", &[], next).unwrap();
    }

    fn environment_mut(
        &mut self,
        env_id: usize,
    ) -> Result<&mut ParkourEnvironment<'a>, EnvironmentError> {
        self.environments
            .get_mut(env_id)
            .ok_or(EnvironmentError::UnknownEnvironment(env_id))
    }
}

pub struct ParkourEnvironment<'a> {
    resources: &'a HorizonResources,
    world: World,
    initial_random: LegacyRandom,
    player: PlayerMotion,
    initial_player: PlayerMotion,
    goal: Goal,
    config: EpisodeConfig,
    tick: u32,
    status: EpisodeStatus,
    landed_on: Option<BlockPos>,
    requested_keys: Option<Keys>,
    controls: ControlAdapter,
    jump_buffer: u8,
}

impl<'a> ParkourEnvironment<'a> {
    pub fn new(
        course: &Course,
        resources: &'a HorizonResources,
        config: EpisodeConfig,
    ) -> Result<Self, EnvironmentError> {
        Self::with_seed(course, resources, config, DEFAULT_WORLD_SEED)
    }

    /// Starts an episode with an explicit seed for Horizon's world RNG.
    pub fn with_seed(
        course: &Course,
        resources: &'a HorizonResources,
        config: EpisodeConfig,
        world_seed: i64,
    ) -> Result<Self, EnvironmentError> {
        course.validate().map_err(EnvironmentError::Course)?;
        if !config.fall_below_y.is_finite() || !(1..=i32::MAX as u32).contains(&config.max_ticks) {
            return Err(EnvironmentError::InvalidConfig);
        }
        let world = course_world(course, resources.assets.registry, world_seed)?;
        let [x, y, z] = course.spawn.position;
        let mut player = PlayerMotion::new(&resources.motion, Vec3::new(x, y, z))
            .map_err(|error| EnvironmentError::Horizon(format!("initializing player: {error}")))?;
        // Horizon stores angles as f32. Keep rounded +180 in the documented range.
        player.yaw = match course.spawn.yaw as f32 {
            180.0 => -180.0,
            yaw => yaw,
        };
        player.head_yaw = player.yaw;
        player.pitch = course.spawn.pitch as f32;
        let mut environment = Self {
            resources,
            initial_random: world.random.clone(),
            world,
            initial_player: player.clone(),
            player,
            goal: course.goal,
            config,
            tick: 0,
            status: EpisodeStatus::Running,
            landed_on: None,
            requested_keys: None,
            controls: ControlAdapter::default(),
            jump_buffer: 0,
        };
        let bounds = environment.player.bounds();
        if !environment
            .motion()
            .no_player_collision(bounds)
            .map_err(|error| EnvironmentError::Horizon(format!("checking spawn: {error}")))?
        {
            return Err(EnvironmentError::SpawnObstructed);
        }
        Ok(environment)
    }

    /// Restores the pre-tick player and RNG. Static blocks are kept resident.
    pub fn reset(&mut self) -> Observation {
        self.player = self.initial_player.clone();
        self.world.random = self.initial_random.clone();
        self.tick = 0;
        self.status = EpisodeStatus::Running;
        self.landed_on = None;
        self.requested_keys = self.requested_keys.map(|_| self.controls.reset_keys());
        self.jump_buffer = 0;
        self.observe()
    }

    /// Advances one controlled tick. A physics error requires reset before the next step.
    pub fn step(&mut self, action: PlayerAction) -> Result<StepResult, EnvironmentError> {
        self.validate_step(action)?;
        self.step_validated(action)
    }

    fn validate_step(&self, action: PlayerAction) -> Result<(), EnvironmentError> {
        if self.status != EpisodeStatus::Running {
            return Err(EnvironmentError::EpisodeFinished(self.status));
        }
        if action
            .yaw
            .is_some_and(|yaw| !(-180.0..180.0).contains(&yaw))
        {
            return Err(EnvironmentError::InvalidYaw);
        }
        Ok(())
    }

    fn step_validated(&mut self, action: PlayerAction) -> Result<StepResult, EnvironmentError> {
        if let Some(yaw) = action.yaw {
            self.player.yaw = yaw;
        }

        let previous_y = self.player.position.y;
        let was_airborne = !self.player.ground.on_ground;
        let was_falling = self.player.fall_distance > 0.0;
        self.landed_on = None;
        // Horizon emits presentation events. This headless host drops the prior tick's queue.
        self.player.events.clear();
        if let Err(error) = self.tick_controls(action) {
            self.status = EpisodeStatus::Failure(Failure::PhysicsError);
            return Err(EnvironmentError::Horizon(format!(
                "stepping episode at tick {}: {error}",
                self.tick + 1
            )));
        }
        self.tick += 1;
        if was_airborne {
            self.landed_on = self
                .landing_contact()
                .filter(|block| previous_y > f64::from(block.y + 1) || was_falling);
        }
        self.status = if !self.player.position.is_finite()
            || !self.player.velocity.is_finite()
            || self.player.health.dead_or_dying()
        {
            EpisodeStatus::Failure(Failure::InvalidPlayerState)
        } else if self.player.position.y < self.config.fall_below_y {
            EpisodeStatus::Failure(Failure::Fell)
        } else if self.landed_on.is_some_and(|support| self.on_goal(support)) {
            EpisodeStatus::Success
        } else if self.tick == self.config.max_ticks {
            EpisodeStatus::Truncated
        } else {
            EpisodeStatus::Running
        };
        let reward = match self.status {
            EpisodeStatus::Success => 1.0,
            EpisodeStatus::Failure(_) => -1.0,
            EpisodeStatus::Running | EpisodeStatus::Truncated => 0.0,
        };
        Ok(StepResult {
            observation: self.observe(),
            status: self.status,
            reward,
        })
    }

    fn tick_controls(&mut self, action: PlayerAction) -> horizon_client_lib::Result<()> {
        let mut keys = action.keys();
        let Some(previous) = self.requested_keys else {
            return self.motion().controlled_simulation_tick(keys);
        };
        if self.controls.force_sprint_off && !keys.sprint && self.player.sprinting {
            // Key release alone leaves Horizon's sprint state active while moving forward.
            self.player.set_sprinting(false)?;
        }
        self.requested_keys = Some(keys);
        keys.jump = match self.controls.jump {
            JumpGate::Level => keys.jump,
            JumpGate::Edge => keys.jump && !previous.jump,
            JumpGate::Buffered => {
                if !keys.jump {
                    self.jump_buffer = 0;
                } else if !previous.jump {
                    self.jump_buffer = JUMP_BUFFER_TICKS;
                }
                let deliver = self.jump_buffer > 0 && self.jump_ready();
                self.jump_buffer = if deliver {
                    0
                } else {
                    self.jump_buffer.saturating_sub(1)
                };
                deliver
            }
        };
        let sprint_window = if self.controls.double_tap { 7 } else { 0 };
        self.motion()
            .controlled_simulation_tick_with_sprint_window(keys, sprint_window)
    }

    fn jump_ready(&self) -> bool {
        // Horizon decrements the delay before evaluating the dry ground jump.
        self.player.ground.on_ground && self.player.no_jump_delay <= 1
    }

    fn motion(&mut self) -> MotionWorld<'_, '_, '_> {
        MotionWorld {
            entities: &[],
            player: &mut self.player,
            scene: &mut self.world,
            assets: &self.resources.assets,
            collision_binding: &self.resources.collisions,
            resources: &self.resources.motion,
            health: &self.resources.motion.health,
        }
    }

    fn goal_y(&self) -> f64 {
        f64::from(self.goal.min.y + 1)
    }

    fn landing_contact(&self) -> Option<BlockPos> {
        let player = &self.player;
        if !player.ground.on_ground || !player.collision.below {
            return None;
        }
        let support = player.ground.supporting_block?;
        let bounds = player.bounds();
        let foot_min = bounds.min_position();
        let foot_max = bounds.max_position();
        ((player.position.y - f64::from(support.y + 1)).abs() <= CONTACT_EPSILON
            && foot_min.x < f64::from(support.x + 1)
            && foot_max.x > f64::from(support.x)
            && foot_min.z < f64::from(support.z + 1)
            && foot_max.z > f64::from(support.z))
        .then_some(BlockPos {
            x: support.x,
            y: support.y,
            z: support.z,
        })
    }

    fn on_goal(&self, support: BlockPos) -> bool {
        let Goal { min, max } = self.goal;
        let Vec3 { x, z, .. } = self.player.position;
        support.y == min.y
            && (min.x..=max.x).contains(&support.x)
            && (min.z..=max.z).contains(&support.z)
            && (f64::from(min.x)..f64::from(max.x + 1)).contains(&x)
            && (f64::from(min.z)..f64::from(max.z + 1)).contains(&z)
    }

    fn observe(&self) -> Observation {
        let Vec3 { x, y, z } = self.player.position;
        let velocity = self.player.velocity;
        let Goal { min, max } = self.goal;
        Observation {
            position: [x, y, z],
            velocity: [velocity.x, velocity.y, velocity.z],
            yaw: self.player.yaw,
            grounded: self.player.ground.on_ground,
            sprinting: self.player.sprinting,
            supporting_block: self.player.ground.supporting_block.map(|pos| BlockPos {
                x: pos.x,
                y: pos.y,
                z: pos.z,
            }),
            tick: self.tick,
            goal_offset: [
                f64::from(min.x + max.x + 1) * 0.5 - x,
                self.goal_y() - y,
                f64::from(min.z + max.z + 1) * 0.5 - z,
            ],
        }
    }
}

/// Places a validated v1 course into an empty Horizon world.
pub fn course_world(
    course: &Course,
    registry: &BlockRegistry,
    world_seed: i64,
) -> Result<World, EnvironmentError> {
    let state = |id| {
        registry
            .default_state(id)
            .ok_or_else(|| EnvironmentError::Horizon(format!("missing default state for {id}")))
    };
    let air = state("minecraft:air")?;
    // Horizon's empty sections use registry state zero.
    if air != BlockStateId(0) {
        return Err(EnvironmentError::Horizon(
            "empty chunks require air state zero".into(),
        ));
    }
    let stone = state("minecraft:stone")?;
    let cobblestone = state("minecraft:cobblestone")?;
    let mut world = World::new(air, world_seed);
    for block in &course.blocks {
        let BlockPos { x, y, z } = block.position;
        let column = (x >> 4, z >> 4);
        if !world.chunks.contains_key(&column) {
            world
                .chunks
                .insert(column, Arc::new(Chunk::empty(column.0, column.1)));
        }
        let state = match block.id {
            BlockId::Stone => stone,
            BlockId::Cobblestone => cobblestone,
        };
        world.set(x, y, z, state).map_err(|error| {
            EnvironmentError::Horizon(format!("placing course block at ({x}, {y}, {z}): {error}"))
        })?;
    }
    Ok(world)
}

#[cfg(test)]
mod tests;
