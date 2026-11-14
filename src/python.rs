use crate::{
    course::Course,
    environment::{
        BatchError, ControlAdapter, EnvironmentError, EnvironmentSpec, EpisodeConfig,
        EpisodeStatus, Failure, HorizonResources, JUMP_BUFFER_TICKS, JumpGate,
        ParkourEnvironmentSet, PlayerAction, StepResult,
    },
    reachability::candidate_headings,
};
use pyo3::{
    create_exception,
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use self_cell::self_cell;
use std::{path::PathBuf, rc::Rc};

mod observation;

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

const YAW_CHOICES: usize = 7;
const TURNS_V4: [f32; 7] = [-15.0, -6.0, -2.0, 0.0, 2.0, 6.0, 15.0];
const HEADINGS_V3: [f32; 5] = [0.0, -22.5, -45.0, 22.5, 45.0];
const CONTROL_OBSERVATION_WIDTH: usize = 3;
const BUFFERED_OBSERVATION_WIDTH: usize = 10;
const HELD_ACTION_VERSION: u8 = 7;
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
    headings: Vec<Vec<f32>>,
    relative: bool,
    action_version: u8,
    current_yaws: Vec<f32>,
    track_position: bool,
    track_movement: bool,
}

fn action(
    keys: &[u8],
    headings: &[f32],
    action_version: u8,
    current_yaw: Option<f32>,
) -> PyResult<PlayerAction> {
    let (longitudinal, lateral, jump, sprint, crouch, heading) = match (action_version >= 5, keys) {
        (true, &[longitudinal, lateral, jump, sprint, crouch, heading]) => {
            (longitudinal, lateral, jump, sprint, crouch, heading)
        }
        (false, &[longitudinal, lateral, jump, sprint, heading]) => {
            (longitudinal, lateral, jump, sprint, 0, heading)
        }
        _ => return Err(PyValueError::new_err("invalid action width")),
    };
    let out_of_range = || PyValueError::new_err("action out of range");
    if longitudinal > 2 || lateral > 2 || jump > 1 || sprint > 1 || crouch > 1 {
        return Err(PyValueError::new_err("action out of range"));
    }
    let yaw = match (current_yaw, usize::from(heading)) {
        (Some(yaw), index) => {
            let turn = TURNS_V4.get(index).ok_or_else(out_of_range)?;
            Some((yaw + turn + 180.0).rem_euclid(360.0) - 180.0)
        }
        (None, 0) => None,
        (None, index) => Some(*headings.get(index - 1).ok_or_else(out_of_range)?),
    };
    Ok(PlayerAction {
        forward: longitudinal == 1,
        backward: longitudinal == 2,
        left: lateral == 1,
        right: lateral == 2,
        jump: jump == 1,
        sprint: (sprint == 1) != matches!(action_version, 5 | 6),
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
        let width = match self.action_version {
            HELD_ACTION_VERSION => observation::HELD_WIDTH,
            6 => observation::WIDTH + CONTROL_OBSERVATION_WIDTH + BUFFERED_OBSERVATION_WIDTH,
            5 => observation::WIDTH + CONTROL_OBSERVATION_WIDTH,
            _ => observation::WIDTH,
        };
        let mut bytes = Vec::with_capacity(count * width * size_of::<f32>());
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
            if self.action_version == HELD_ACTION_VERSION {
                let (ready, _, _, pose) = set.control_state(id);
                observation::encode_held(
                    result.observation,
                    &self.courses[id],
                    self.max_ticks,
                    set.requested_keys(id).expect("held action has an adapter"),
                    ready,
                    pose,
                    &mut bytes,
                );
            } else {
                observation::encode(
                    result.observation,
                    &self.courses[id],
                    self.max_ticks,
                    &mut bytes,
                );
                if let Some(keys) = set.requested_keys(id) {
                    bytes.extend(
                        [!keys.sprint, keys.shift, keys.jump]
                            .into_iter()
                            .flat_map(|state| f32::from(state).to_le_bytes()),
                    );
                }
            }
            if self.action_version == 6 {
                use horizon_client_lib::pose::Pose;
                let (ready, delay, pending, pose) = self.set.borrow_dependent().control_state(id);
                let values = [
                    f32::from(ready),
                    delay as f32 / 10.0,
                    f32::from(pending) / f32::from(JUMP_BUFFER_TICKS),
                    f32::from(result.observation.supporting_block.is_some()),
                    f32::from(pose == Pose::Crouching),
                    f32::from(pose == Pose::Swimming),
                    f32::from(!matches!(
                        pose,
                        Pose::Standing | Pose::Crouching | Pose::Swimming
                    )),
                ];
                bytes.extend(values.into_iter().flat_map(f32::to_le_bytes));
                // Signed logarithmic compression preserves direction and distinguishes
                // far offsets that saturate the historical channels.
                bytes.extend(
                    result
                        .observation
                        .goal_offset
                        .into_iter()
                        .flat_map(|offset| {
                            let encoded = if offset.is_finite() {
                                offset.signum() * offset.abs().ln_1p()
                                    / (1.0 + f64::from(u32::MAX)).ln()
                            } else {
                                0.0
                            };
                            (encoded.clamp(-1.0, 1.0) as f32).to_le_bytes()
                        }),
                );
            }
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
                jumped.push(
                    result.observation.tick != 0 && self.set.borrow_dependent().emitted_jump(id),
                );
                yaws.push(result.observation.yaw);
                landings.push(
                    self.set
                        .borrow_dependent()
                        .landed_on(id)
                        .map(|b| (b.x, b.y, b.z)),
                );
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
    #[pyo3(signature = (resources, definitions, max_ticks, fall_below_y, track_position, track_movement, action_version=2, controls=None))]
    #[allow(clippy::too_many_arguments)] // Preserve the positional Python constructor.
    fn new(
        resources: PyRef<'_, Resources>,
        definitions: Vec<String>,
        max_ticks: u32,
        fall_below_y: f64,
        track_position: bool,
        track_movement: bool,
        action_version: u8,
        controls: Option<(u8, bool, bool, bool)>,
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
        let headings = match action_version {
            1 => vec![Vec::new(); courses.len()],
            2 => courses
                .iter()
                .map(|course| {
                    std::iter::once(0.0)
                        .chain(candidate_headings(course))
                        .collect()
                })
                .collect(),
            3 => vec![HEADINGS_V3.to_vec(); courses.len()],
            4..=HELD_ACTION_VERSION => vec![Vec::new(); courses.len()],
            _ => return Err(PyValueError::new_err("unsupported action version")),
        };
        let adapter = match (action_version, controls) {
            (6, settings) => {
                let (jump, sprint_at_reset, force_sprint_off, double_tap) =
                    settings.unwrap_or((2, true, true, false));
                if force_sprint_off && double_tap {
                    return Err(PyValueError::new_err(
                        "double-tap sprint requires key-release semantics",
                    ));
                }
                let jump = match jump {
                    0 => JumpGate::Level,
                    1 => JumpGate::Edge,
                    2 => JumpGate::Buffered,
                    _ => return Err(PyValueError::new_err("invalid jump gate")),
                };
                Some(ControlAdapter {
                    jump,
                    sprint_at_reset,
                    force_sprint_off,
                    double_tap,
                })
            }
            (_, Some(_)) => {
                return Err(PyValueError::new_err(
                    "experimental controls require action v6",
                ));
            }
            (5, None) => Some(ControlAdapter::default()),
            (HELD_ACTION_VERSION, None) => Some(ControlAdapter {
                jump: JumpGate::Level,
                sprint_at_reset: false,
                force_sprint_off: true,
                double_tap: false,
            }),
            (_, None) => None,
        };
        let set = OwnedSet::try_new(Rc::clone(&resources.0), |resources| {
            ParkourEnvironmentSet::with_controls(resources, &specs, adapter)
        })
        .map_err(environment_error)?;
        Ok(Self {
            set,
            relative: action_version >= 4,
            action_version,
            current_yaws: courses
                .iter()
                .map(|course| course.spawn.yaw as f32)
                .collect(),
            headings,
            courses,
            max_ticks,
            track_position,
            track_movement,
        })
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
            .zip(&self.headings)
            .enumerate()
            .map(|(id, (keys, headings))| {
                keys.map(|keys| {
                    action(
                        &keys,
                        headings,
                        self.action_version,
                        self.relative.then_some(self.current_yaws[id]),
                    )
                })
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
    module.add(
        "NativeBatchError",
        module.py().get_type::<NativeBatchError>(),
    )?;
    module.add("OBSERVATION_WIDTH", observation::WIDTH)?;
    module.add("HELD_OBSERVATION_WIDTH", observation::HELD_WIDTH)?;
    module.add("HELD_STATE_WIDTH", observation::HELD_STATE_WIDTH)?;
    module.add("YAW_CHOICES", YAW_CHOICES)?;
    module.add("YAW_CHOICES_V3", HEADINGS_V3.len() + 1)?;
    module.add("YAW_CHOICES_V4", TURNS_V4.len())?;
    module.add("CONTROL_OBSERVATION_WIDTH", CONTROL_OBSERVATION_WIDTH)?;
    module.add("BUFFERED_OBSERVATION_WIDTH", BUFFERED_OBSERVATION_WIDTH)?;
    module.add("JUMP_BUFFER_TICKS", JUMP_BUFFER_TICKS)?;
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
                2,
                None,
            )
            .unwrap();
            batch
                .set
                .with_dependent_mut(|_, set| set.clear_player_attributes_for_test(2));
            let forward_sprint = || Some(vec![1, 0, 0, 1, 0]);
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
