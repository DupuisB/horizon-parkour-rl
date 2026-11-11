use horizon_parkour_rl::course::{
    Block, BlockId, BlockPos, Course, CourseError, CourseId, FORMAT_VERSION, Goal, Spawn,
};
use serde_json::json;
use std::fs;

fn pos(x: i32, y: i32, z: i32) -> BlockPos {
    BlockPos { x, y, z }
}

fn stone(position: BlockPos) -> Block {
    Block {
        position,
        id: BlockId::Stone,
    }
}

fn course() -> Course {
    Course {
        format_version: FORMAT_VERSION,
        id: CourseId("test-course_1".into()),
        blocks: vec![
            stone(pos(0, 63, 0)),
            Block {
                position: pos(1, 63, 0),
                id: BlockId::Cobblestone,
            },
        ],
        spawn: Spawn {
            position: [0.5, 64.0, 0.5],
            yaw: 0.0,
            pitch: 0.0,
        },
        goal: Goal {
            min: pos(1, 63, 0),
            max: pos(1, 63, 0),
        },
        route: None,
    }
}

#[test]
fn json_round_trip_preserves_fields_and_float_bits() {
    let mut expected = course();
    expected.spawn.position[0] = f64::from_bits(0.5_f64.to_bits() + 1);
    expected.spawn.pitch = -0.0;
    let json = expected.to_json().unwrap();
    let loaded = Course::from_json(&json).unwrap();

    assert!(json.contains("\"format_version\": 1"));
    assert!(json.contains("\"id\": \"minecraft:cobblestone\""));
    assert_eq!(loaded, expected);
    assert_eq!(
        loaded.spawn.position.map(f64::to_bits),
        expected.spawn.position.map(f64::to_bits)
    );
    assert_eq!(loaded.spawn.pitch.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(loaded.to_json().unwrap(), json);
}

#[test]
fn output_is_deterministic_across_block_orders_and_json_whitespace() {
    let expected = course();
    let mut reversed = expected.clone();
    reversed.blocks.reverse();
    let original_order = reversed.blocks.clone();
    let compact = serde_json::to_string(&reversed).unwrap();
    let canonical = expected.to_json().unwrap();

    assert_eq!(reversed.to_json().unwrap(), canonical);
    assert_eq!(reversed.blocks, original_order);
    let loaded = Course::from_json(&compact).unwrap();
    assert_eq!(loaded.blocks, expected.blocks);
    assert_eq!(loaded.to_json().unwrap(), canonical);
    assert!(canonical.ends_with('\n'));
}

#[test]
fn save_and_load_replace_a_file_only_after_validation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("course.json");
    let mut course = course();

    course.save(&path).unwrap();
    assert_eq!(Course::load(&path).unwrap(), course);

    course.id = CourseId("updated-course".into());
    course.save(&path).unwrap();
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        course.to_json().unwrap()
    );

    course.blocks.clear();
    assert!(matches!(
        course.save(&path),
        Err(CourseError::EmptyGeometry)
    ));
    assert_eq!(Course::load(&path).unwrap().id.0, "updated-course");
}

#[test]
fn failed_file_replacement_cleans_up_the_temporary_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("destination");
    fs::create_dir(&path).unwrap();
    assert!(matches!(course().save(&path), Err(CourseError::Io(_))));
    assert!(path.is_dir());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn rejects_duplicate_block_positions_even_with_different_ids() {
    let mut course = course();
    course.blocks[1].position = course.blocks[0].position;
    let json = serde_json::to_string(&course).unwrap();
    assert!(matches!(
        Course::from_json(&json),
        Err(CourseError::DuplicateBlock(BlockPos { x: 0, y: 63, z: 0 }))
    ));
    assert!(matches!(
        course.to_json(),
        Err(CourseError::DuplicateBlock(_))
    ));
}

#[test]
fn rejects_invalid_course_ids() {
    for id in ["", "-test", "Test", "test/name", "test name", "test\n", "é"] {
        let mut course = course();
        course.id = CourseId(id.into());
        assert!(matches!(
            course.validate(),
            Err(CourseError::InvalidCourseId)
        ));
    }
}

#[test]
fn rejects_invalid_and_unsupported_block_ids() {
    for id in [
        json!("stone"),
        json!("Minecraft:stone"),
        json!("minecraft:oak_slab"),
        json!("minecraft:unknown_block"),
        json!("minecraft:stone[variant=granite]"),
        json!({"minecraft:stone": null}),
        json!(1),
    ] {
        let mut input = serde_json::to_value(course()).unwrap();
        input["blocks"][0]["id"] = id;
        assert!(matches!(
            Course::from_json(&input.to_string()),
            Err(CourseError::Json(_))
        ));
    }
}

#[test]
fn rejects_unsupported_properties_and_duplicate_json_fields() {
    let mut input = serde_json::to_value(course()).unwrap();
    input["blocks"][0]["properties"] = json!({});
    let err = Course::from_json(&input.to_string()).unwrap_err();
    assert!(err.to_string().contains("unknown field `properties`"));

    let input = course().to_json().unwrap().replace(
        "\"format_version\": 1,",
        "\"format_version\": 1, \"format_version\": 2,",
    );
    assert!(matches!(
        Course::from_json(&input),
        Err(CourseError::Json(_))
    ));
}

#[test]
fn enforces_block_bounds_and_integer_json_coordinates() {
    let mut course = course();
    course.blocks.push(stone(pos(-30_000_000, -64, 29_999_999)));
    course.blocks.push(stone(pos(29_999_999, 319, -30_000_000)));
    course.validate().unwrap();

    for bad in [
        pos(-30_000_001, 64, 0),
        pos(0, 64, 30_000_000),
        pos(0, -65, 0),
        pos(0, 320, 0),
    ] {
        let mut invalid = course.clone();
        invalid.blocks.push(stone(bad));
        assert!(matches!(
            invalid.validate(),
            Err(CourseError::BlockOutOfBounds(position)) if position == bad
        ));
    }
    for bad in [json!(0.5), json!(2_147_483_648_i64), json!("1")] {
        let mut input = serde_json::to_value(&course).unwrap();
        input["blocks"][0]["position"]["x"] = bad;
        assert!(matches!(
            Course::from_json(&input.to_string()),
            Err(CourseError::Json(_))
        ));
    }
}

#[test]
fn rejects_nonfinite_and_out_of_bounds_spawn_positions() {
    for (axis, bad) in [
        (0, f64::NAN),
        (1, f64::INFINITY),
        (2, f64::NEG_INFINITY),
        (0, 30_000_000.0),
        (2, -30_000_000.5),
        (1, -64.5),
        (1, 320.5),
    ] {
        let mut course = course();
        course.spawn.position[axis] = bad;
        assert!(matches!(
            course.to_json(),
            Err(CourseError::InvalidSpawnPosition)
        ));
    }
    let input = course().to_json().unwrap().replace("64.0", "1e999");
    assert!(matches!(
        Course::from_json(&input),
        Err(CourseError::Json(_))
    ));
}

#[test]
fn checks_spawn_angles_and_floors_negative_feet_coordinates() {
    let mut course = course();
    course.spawn = Spawn {
        position: [-0.5, 64.5, 0.5],
        yaw: -180.0,
        pitch: 90.0,
    };
    course.validate().unwrap();
    course.spawn.yaw = 180.0;
    assert!(matches!(course.validate(), Err(CourseError::InvalidYaw)));
    course.spawn.yaw = f64::NAN;
    assert!(matches!(course.validate(), Err(CourseError::InvalidYaw)));
    course.spawn.yaw = 0.0;
    for bad in [-90.1, 90.1, f64::INFINITY] {
        course.spawn.pitch = bad;
        assert!(matches!(course.validate(), Err(CourseError::InvalidPitch)));
    }
    course.spawn.pitch = -90.0;
    let occupied = pos(-1, 64, 0);
    course.blocks.push(stone(occupied));
    assert!(matches!(
        course.validate(),
        Err(CourseError::SpawnInsideBlock(position)) if position == occupied
    ));
    course.spawn.position[1] = 65.0;
    course.validate().unwrap();
}

#[test]
fn rejects_invalid_goal_bounds() {
    for (min, max) in [
        (pos(2, 63, 0), pos(1, 63, 0)),
        (pos(0, 63, 1), pos(0, 63, 0)),
        (pos(0, 62, 0), pos(1, 63, 0)),
        (pos(0, 320, 0), pos(1, 320, 0)),
    ] {
        let mut course = course();
        course.goal = Goal { min, max };
        assert!(matches!(
            course.validate(),
            Err(CourseError::InvalidGoalBounds)
        ));
    }
}

#[test]
fn requires_a_fully_supported_unobstructed_goal_surface() {
    let mut course = course();
    course.goal.max = pos(3, 63, 0);
    course.blocks.push(stone(course.goal.max));
    assert!(matches!(
        course.validate(),
        Err(CourseError::MissingGoalSupport)
    ));
    course.blocks.push(stone(pos(2, 63, 0)));
    course.validate().unwrap();

    let obstruction = pos(2, 64, 0);
    course.blocks.push(stone(obstruction));
    assert!(matches!(
        course.validate(),
        Err(CourseError::ObstructedGoal(position)) if position == obstruction
    ));

    course.goal.min = pos(-30_000_000, 319, -30_000_000);
    course.goal.max = pos(29_999_999, 319, 29_999_999);
    assert!(matches!(
        course.validate(),
        Err(CourseError::MissingGoalSupport)
    ));
    course.goal.min = course.goal.max;
    course.blocks.push(stone(course.goal.max));
    course.spawn.position = [29_999_999.5, 320.0, 29_999_999.5];
    course.validate().unwrap();
}

#[test]
fn gates_format_versions_before_reading_the_v1_schema() {
    assert!(Course::from_json(&course().to_json().unwrap()).is_ok());
    for version in [0, 2, u32::MAX] {
        let input = json!({"format_version": version, "future_geometry": []});
        assert!(matches!(
            Course::from_json(&input.to_string()),
            Err(CourseError::UnsupportedVersion(found)) if found == version
        ));
        let mut course = course();
        course.format_version = version;
        assert!(matches!(
            course.to_json(),
            Err(CourseError::UnsupportedVersion(_))
        ));
    }
    for input in [
        "{}",
        r#"{"format_version":"1"}"#,
        r#"{"format_version":-1}"#,
    ] {
        assert!(matches!(
            Course::from_json(input),
            Err(CourseError::Json(_))
        ));
    }
}
