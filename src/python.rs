use crate::{
    course::Course,
    environment::{
        BatchError, EnvironmentError, EnvironmentSpec, EpisodeConfig, EpisodeStatus, Failure,
        HorizonResources, ParkourEnvironmentSet, PlayerAction, StepResult,
    },
};
use pyo3::{
    create_exception,
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use self_cell::self_cell;
use std::{path::PathBuf, rc::Rc};

mod clearance;
mod observation;
mod voxel;

create_exception!(_native, NativeBatchError, PyRuntimeError);

#[pyclass(unsendable, module = "horizon_parkour._native")]
struct Resources(Rc<HorizonResources>);

#[pymethods]
impl Resources {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        Ok(Self(Rc::new(
            HorizonResources::load(path).map_err(environment_error)?,
        )))
    }
}

fn environment_error(error: EnvironmentError) -> PyErr {
    match error {
        EnvironmentError::Horizon(_) | EnvironmentError::MissingMovementTable(_) => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => PyValueError::new_err(error.to_string()),
    }
}

self_cell!(
    struct OwnedSet {
        owner: Rc<HorizonResources>,
        #[covariant]
        dependent: ParkourEnvironmentSet,
    }
);

const TURNS: [f32; 7] = [-15.0, -6.0, -2.0, 0.0, 2.0, 6.0, 15.0];
type Movement = (
    Py<PyBytes>,
    Vec<bool>,
    Vec<f32>,
    Vec<Option<(i32, i32, i32)>>,
);
type Frames = (
    Py<PyBytes>,
    Vec<f64>,
    Vec<u8>,
    Vec<u32>,
    Option<Py<PyBytes>>,
    Option<Movement>,
);

#[pyclass(unsendable, module = "horizon_parkour._native")]
struct NativeBatch {
    set: OwnedSet,
    courses: Vec<Course>,
    max_ticks: u32,
    current_yaws: Vec<f32>,
    track_position: bool,
    track_movement: bool,
}

fn decode_action(keys: &[u8], current_yaw: f32) -> PyResult<PlayerAction> {
    let &[longitudinal, lateral, jump, sprint, crouch, heading] = keys else {
        return Err(PyValueError::new_err("invalid action width"));
    };
    if longitudinal > 2 || lateral > 2 || jump > 1 || sprint > 1 || crouch > 1 {
        return Err(PyValueError::new_err("action out of range"));
    }
    let turn = TURNS
        .get(usize::from(heading))
        .ok_or_else(|| PyValueError::new_err("action out of range"))?;
    let yaw = Some((current_yaw + turn + 180.0).rem_euclid(360.0) - 180.0);
    Ok(PlayerAction {
        forward: longitudinal == 1,
        backward: longitudinal == 2,
        left: lateral == 1,
        right: lateral == 2,
        jump: jump == 1,
        sprint: sprint == 1,
        sneak: crouch == 1,
        yaw,
    })
}

fn status_code(status: EpisodeStatus) -> u8 {
    match status {
        EpisodeStatus::Running => 0,
        EpisodeStatus::Success => 1,
        EpisodeStatus::Failure(Failure::Fell) => 2,
        EpisodeStatus::Failure(Failure::InvalidPlayerState) => 3,
        EpisodeStatus::Truncated => 4,
        EpisodeStatus::Failure(Failure::PhysicsError) => 5,
    }
}

impl NativeBatch {
    fn frames(
        &mut self,
        py: Python<'_>,
        ids: impl Iterator<Item = usize>,
        results: Vec<StepResult>,
    ) -> Frames {
        let count = results.len();
        let mut bytes = Vec::with_capacity(count * observation::WIDTH * size_of::<f32>());
        let mut rewards = Vec::with_capacity(count);
        let mut statuses = Vec::with_capacity(count);
        let mut ticks = Vec::with_capacity(count);
        let mut positions = self
            .track_position
            .then(|| Vec::with_capacity(count * size_of::<[f64; 3]>()));
        let mut velocities = Vec::new();
        let mut jumped = Vec::new();
        let mut yaws = Vec::new();
        let mut landings = Vec::new();
        for (id, result) in ids.zip(results) {
            self.current_yaws[id] = result.observation.yaw;
            let set = self.set.borrow_dependent();
            let control = set.control_state(id);
            observation::encode(
                result.observation,
                &self.courses[id],
                self.max_ticks,
                set.requested_keys(id).expect("held controls enabled"),
                control,
                &mut bytes,
            );
            rewards.push(result.reward);
            statuses.push(status_code(result.status));
            ticks.push(result.observation.tick);
            if self.track_movement {
                velocities.extend(
                    result
                        .observation
                        .velocity
                        .into_iter()
                        .flat_map(f64::to_le_bytes),
                );
                jumped.push(result.observation.tick != 0 && set.emitted_jump(id));
                yaws.push(result.observation.yaw);
                landings.push(set.landed_on(id).map(|b| (b.x, b.y, b.z)));
            }
            if let Some(positions) = &mut positions {
                positions.extend(
                    result
                        .observation
                        .position
                        .into_iter()
                        .flat_map(f64::to_le_bytes),
                );
            }
        }
        (
            PyBytes::new(py, &bytes).unbind(),
            rewards,
            statuses,
            ticks,
            positions.map(|bytes| PyBytes::new(py, &bytes).unbind()),
            self.track_movement.then(|| {
                (
                    PyBytes::new(py, &velocities).unbind(),
                    jumped,
                    yaws,
                    landings,
                )
            }),
        )
    }
}

#[pymethods]
impl NativeBatch {
    #[new]
    fn new(
        resources: PyRef<'_, Resources>,
        definitions: Vec<String>,
        max_ticks: u32,
        fall_below_y: f64,
        track_position: bool,
        track_movement: bool,
    ) -> PyResult<Self> {
        let config = EpisodeConfig {
            max_ticks,
            fall_below_y,
        };
        let courses = definitions
            .iter()
            .enumerate()
            .map(|(id, json)| {
                Course::from_json(json)
                    .map_err(|error| PyValueError::new_err(format!("course at slot {id}: {error}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let specs: Vec<_> = courses
            .iter()
            .map(|course| EnvironmentSpec {
                course,
                config,
                world_seed: 42,
            })
            .collect();
        let set = OwnedSet::try_new(Rc::clone(&resources.0), |resources| {
            ParkourEnvironmentSet::with_held_controls(resources, &specs)
        })
        .map_err(environment_error)?;
        Ok(Self {
            set,
            current_yaws: courses
                .iter()
                .map(|course| course.spawn.yaw as f32)
                .collect(),
            courses,
            max_ticks,
            track_position,
            track_movement,
        })
    }

    fn supporting_blocks(&self) -> Vec<Option<(i32, i32, i32)>> {
        let set = self.set.borrow_dependent();
        (0..self.courses.len())
            .map(|id| {
                set.supporting_block(id)
                    .map(|block| (block.x, block.y, block.z))
            })
            .collect()
    }

    fn horizontal_contacts(&self) -> Vec<bool> {
        let set = self.set.borrow_dependent();
        (0..self.courses.len())
            .map(|id| set.horizontal_contact(id))
            .collect()
    }

    fn reset(&mut self, py: Python<'_>, slots: Vec<(usize, Option<i64>)>) -> PyResult<Frames> {
        if slots.iter().any(|(id, _)| *id >= self.courses.len()) {
            return Err(PyValueError::new_err("invalid reset slot"));
        }
        let results = self
            .set
            .with_dependent_mut(|_, set| {
                slots
                    .iter()
                    .map(|&(id, seed)| {
                        let observation = match seed {
                            Some(seed) => set.reset_seeded(id, seed),
                            None => set.reset(id),
                        }?;
                        Ok(StepResult {
                            observation,
                            reward: 0.0,
                            status: EpisodeStatus::Running,
                        })
                    })
                    .collect::<Result<Vec<_>, EnvironmentError>>()
            })
            .map_err(environment_error)?;
        Ok(self.frames(py, slots.into_iter().map(|(id, _)| id), results))
    }

    fn step(&mut self, py: Python<'_>, actions: Vec<Option<Vec<u8>>>) -> PyResult<Frames> {
        if actions.len() != self.courses.len() {
            return Err(PyValueError::new_err("invalid action count"));
        }
        let actions = actions
            .into_iter()
            .enumerate()
            .map(|(id, keys)| {
                keys.map(|keys| decode_action(&keys, self.current_yaws[id]))
                    .transpose()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let active = actions
            .iter()
            .enumerate()
            .filter_map(|(id, keys)| keys.map(|_| id));
        match self
            .set
            .with_dependent_mut(|_, set| set.step_masked(&actions))
        {
            Ok(results) => Ok(self.frames(py, active, results)),
            Err(error) => {
                let message = error.to_string();
                match error {
                    BatchError::Physics {
                        env_id, completed, ..
                    } => {
                        let frames =
                            self.frames(py, active.take_while(|&id| id < env_id), completed);
                        Err(NativeBatchError::new_err((message, env_id, frames)))
                    }
                    _ => Err(PyValueError::new_err(message)),
                }
            }
        }
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Resources>()?;
    module.add_class::<NativeBatch>()?;
    module.add_class::<clearance::ClearanceGeometry>()?;
    module.add_class::<voxel::VoxelGeometry>()?;
    module.add("VOXEL_SHAPE", voxel::SHAPE)?;
    module.add(
        "NativeBatchError",
        module.py().get_type::<NativeBatchError>(),
    )?;
    module.add("HELD_OBSERVATION_WIDTH", observation::WIDTH)?;
    module.add("HELD_STATE_WIDTH", observation::STATE_WIDTH)?;
    module.add("CLEARANCE_3D_WIDTH", clearance::WIDTH)?;
    module.add("RUNWAY_WIDTH", clearance::RUNWAY_WIDTH)?;
    module.add("FLANK_WIDTH", clearance::FLANK_WIDTH)?;
    module.add("YAW_CHOICES", TURNS.len())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyTuple;

    #[test]
    fn a_horizon_tick_error_crosses_the_boundary_with_only_the_completed_active_prefix() {
        Python::initialize();
        Python::attach(|py| {
            let root = std::env::var_os("HORIZON_RESOURCES").expect("set HORIZON_RESOURCES");
            let resources = Py::new(py, Resources::new(root.into()).unwrap()).unwrap();
            let flat = include_str!("../fixtures/courses/flat-platform.json");
            let mut batch = NativeBatch::new(
                resources.borrow(py),
                vec![flat.to_string(); 4],
                40,
                60.0,
                true,
                true,
            )
            .unwrap();
            batch
                .set
                .with_dependent_mut(|_, set| set.clear_player_attributes_for_test(2));
            let forward_sprint = || Some(vec![1, 0, 0, 1, 0, 3]);
            let error = batch
                .step(
                    py,
                    vec![forward_sprint(), None, forward_sprint(), forward_sprint()],
                )
                .unwrap_err();
            assert!(error.is_instance_of::<NativeBatchError>(py));
            let args = error
                .value(py)
                .getattr("args")
                .unwrap()
                .cast_into::<PyTuple>()
                .unwrap();
            let message = args.get_item(0).unwrap().extract::<String>().unwrap();
            assert!(message.contains("after 1 successful ticks"));
            assert!(message.contains("Horizon: stepping episode at tick 1"));
            assert!(message.contains("missing movement attribute"), "{message}");
            assert_eq!(args.get_item(1).unwrap().extract::<usize>().unwrap(), 2);
            let (_, rewards, statuses, ticks, positions, movement) =
                args.get_item(2).unwrap().extract::<Frames>().unwrap();
            assert_eq!(rewards, [0.0]);
            assert_eq!(statuses, [0]);
            assert_eq!(ticks, [1]);
            assert_eq!(movement.unwrap().1, [false]);
            assert_eq!(
                positions.unwrap().bind(py).as_bytes().len(),
                size_of::<[f64; 3]>()
            );

            let rejection = batch.step(py, vec![forward_sprint(); 4]).unwrap_err();
            assert!(rejection.is_instance_of::<PyValueError>(py));
            assert!(rejection.to_string().contains("PhysicsError"));
            let (_, _, _, ticks, _, _) = batch
                .step(
                    py,
                    vec![forward_sprint(), forward_sprint(), None, forward_sprint()],
                )
                .unwrap();
            assert_eq!(ticks, [2, 1, 1]);
            batch.reset(py, vec![(2, None)]).unwrap();
            let (_, _, _, ticks, _, _) = batch
                .step(py, vec![None, None, forward_sprint(), None])
                .unwrap();
            assert_eq!(ticks, [1]);
        });
    }
}
