use horizon_parkour_rl::course::{BlockId, BlockPos, Course, FORMAT_VERSION};
use std::path::Path;

fn xyz(pos: BlockPos) -> [i32; 3] {
    [pos.x, pos.y, pos.z]
}

fn check_fixture(
    id: &str,
    stone: &[[i32; 3]],
    cobblestone: &[[i32; 3]],
    spawn: [f64; 3],
    yaw: f64,
    goal: [[i32; 3]; 2],
) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/courses")
        .join(format!("{id}.json"));
    let course = Course::load(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));

    assert_eq!(course.format_version, FORMAT_VERSION);
    assert_eq!(course.id.0, id);
    assert_eq!(course.spawn.position, spawn);
    assert_eq!(course.spawn.yaw, yaw);
    assert_eq!(course.spawn.pitch, 0.0);
    assert_eq!([xyz(course.goal.min), xyz(course.goal.max)], goal);
    for (id, expected) in [(BlockId::Stone, stone), (BlockId::Cobblestone, cobblestone)] {
        let actual: Vec<_> = course
            .blocks
            .iter()
            .filter(|block| block.id == id)
            .map(|block| xyz(block.position))
            .collect();
        assert_eq!(actual, expected);
    }

    let json = course.to_json().unwrap();
    let round_trip = Course::from_json(&json).unwrap();
    assert_eq!(round_trip, course);
    assert_eq!(round_trip.to_json().unwrap(), json);
}

#[test]
fn loads_flat_platform() {
    check_fixture(
        "flat-platform",
        &[[0, 63, 0], [0, 63, 1], [1, 63, 0], [1, 63, 1]],
        &[[0, 63, 2], [1, 63, 2]],
        [0.5, 64.0, 0.5],
        0.0,
        [[0, 63, 2], [1, 63, 2]],
    );
}

#[test]
fn loads_two_platform_gap() {
    check_fixture(
        "two-platform-gap",
        &[[0, 63, 0], [0, 63, 1], [1, 63, 0], [1, 63, 1]],
        &[[0, 63, 4], [0, 63, 5], [1, 63, 4], [1, 63, 5]],
        [0.5, 64.0, 0.5],
        0.0,
        [[0, 63, 4], [1, 63, 5]],
    );
}

#[test]
fn loads_diagonal_jump() {
    check_fixture(
        "diagonal-jump",
        &[[-2, 63, 0], [-2, 63, 1]],
        &[[1, 63, 3], [1, 63, 4]],
        [-1.5, 64.0, 0.5],
        -45.0,
        [[1, 63, 3], [1, 63, 4]],
    );
}

#[test]
fn loads_platform_sequence() {
    check_fixture(
        "platform-sequence",
        &[[0, 63, 0], [0, 63, 1], [0, 63, 4], [1, 64, 7]],
        &[[1, 64, 10], [1, 64, 11]],
        [0.5, 64.0, 0.5],
        0.0,
        [[1, 64, 10], [1, 64, 11]],
    );
}
