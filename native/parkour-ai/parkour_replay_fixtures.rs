use crate::{course::Course, replay::Replay};

pub const COURSE: &str = r#"{
  "format_version": 1,
  "id": "native-test",
  "blocks": [
    {"position":{"x":-1,"y":63,"z":0}, "id":"minecraft:stone"},
    {"position":{"x":1,"y":63,"z":2}, "id":"minecraft:cobblestone"}
  ],
  "spawn":{"position":[-0.5,64,0.5],"yaw":90,"pitch":-15},
  "goal":{"min":{"x":1,"y":63,"z":2},"max":{"x":1,"y":63,"z":2}}
}"#;

pub const TRACE: &str = r#"{
  "course":"native-test", "action_version":3,
  "checkpoint":"checkpoints/ticks-123.zip", "model_ticks":123,
  "frames":[
    {"tick":0,"position":[-0.5,64,0.5],"status":"running","yaw":90},
    {"tick":1,"position":[0.5,65.1,-0.1],"status":"running","action":[1,0,1,0],"heading":2,"yaw":-22.5},
    {"tick":2,"position":[1.5000000000000002,64,2.5],"status":"success","action":[1,0,0,0],"heading":0,"yaw":-22.5}
  ]
}"#;

pub fn recording() -> (Course, Replay) {
    let course = Course::from_json(COURSE).unwrap();
    let replay = Replay::new(&course, serde_json::from_str(TRACE).unwrap()).unwrap();
    (course, replay)
}
