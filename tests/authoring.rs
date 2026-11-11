use horizon_parkour_rl::{
    authoring::{Cell, Region, Snapshot, SpawnMarker, validate_name},
    course::{BlockId, BlockPos, Course, FORMAT_VERSION},
};
use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

const HEIGHT: (i32, i32) = (-64, 384);
const STANDING: [f64; 2] = [0.6_f32 as f64, 1.8_f32 as f64];
const START: Cell = [-1, 100, 15];
const GOAL: Cell = [0, 101, 18];

fn region() -> Region {
    Region::new(GOAL, START, HEIGHT).unwrap()
}

fn spawn() -> SpawnMarker {
    SpawnMarker::standing([-0.5, 101.0, 15.5], 355.0, -12.5).unwrap()
}

fn geometry() -> BTreeMap<Cell, &'static str> {
    BTreeMap::from([
        (START, "minecraft:stone"),
        ([-1, 100, 16], "minecraft:cave_air"),
        ([0, 100, 17], "minecraft:void_air"),
        (GOAL, "minecraft:cobblestone"),
        ([0, 101, 19], "minecraft:oak_planks"), // outside the selected boundary
    ])
}

fn capture(blocks: &BTreeMap<Cell, &str>, spawn: SpawnMarker) -> Result<Snapshot, String> {
    region().capture(
        spawn,
        GOAL,
        STANDING,
        |_| true,
        |cell| Some(blocks.get(&cell).copied().unwrap_or("minecraft:air").into()),
    )
}

#[test]
fn inclusive_reversed_corners_keep_negative_coordinates_elevation_and_gaps() {
    let snapshot = capture(&geometry(), spawn()).unwrap();
    assert_eq!(
        snapshot.blocks,
        [
            (START, "minecraft:stone".into()),
            (GOAL, "minecraft:cobblestone".into()),
        ]
    );
    assert_eq!(snapshot.spawn.position, [-0.5, 101.0, 15.5]);
    assert_eq!(snapshot.spawn.yaw, -5.0);
    assert_eq!(snapshot.spawn.pitch, -12.5);
    assert_eq!(snapshot.goal, GOAL);
}

#[test]
fn axis_volume_occupied_and_world_limits_are_enforced() {
    assert!(Region::new([0, -64, 0], [63, -61, 63], HEIGHT).is_ok());
    assert!(Region::new([0, -64, 0], [64, -64, 0], HEIGHT).is_err());
    assert!(Region::new([0, -64, 0], [63, -60, 63], HEIGHT).is_err());
    assert!(Region::new([0, 319, 0], [0, 320, 0], HEIGHT).is_err());
    assert!(Region::new([i32::MIN, 0, 0], [i32::MAX, 0, 0], HEIGHT).is_err());
    let region = Region::new([-32, 100, -32], [31, 102, 31], HEIGHT).unwrap();
    let error = region
        .capture(
            spawn(),
            GOAL,
            STANDING,
            |_| true,
            |_| Some("minecraft:stone".into()),
        )
        .unwrap_err();
    assert!(error.contains("8192 non-air blocks"), "{error}");
}

#[test]
fn unloaded_chunks_are_rejected_before_reading_and_missing_reads_fail_closed() {
    let error = region()
        .capture(
            spawn(),
            GOAL,
            STANDING,
            |cell| cell[2] < 16,
            |_| panic!("read before preflight"),
        )
        .unwrap_err();
    assert_eq!(error, "Chunk (-1, 1) is unloaded. Move closer and retry.");

    let error = region()
        .capture(spawn(), GOAL, STANDING, |_| true, |_| None)
        .unwrap_err();
    assert!(error.contains("[-1, 100, 15] is unavailable"), "{error}");
}

#[test]
fn unsupported_non_air_in_selection_is_reported_with_its_exact_state() {
    let mut blocks = geometry();
    let stairs = "minecraft:oak_stairs[facing=east,waterlogged=true]";
    blocks.insert([-1, 100, 16], stairs);
    let error = capture(&blocks, spawn()).unwrap_err();
    assert_eq!(
        error,
        format!("Unsupported block {stairs} at [-1, 100, 16].")
    );
}

#[test]
fn spawn_requires_supported_exact_feet_and_clear_standing_hitbox() {
    assert!(SpawnMarker::standing([-0.5, 101.25, 15.5], 0.0, 0.0).is_err());
    assert!(SpawnMarker::standing([f64::NAN, 101.0, 15.5], 0.0, 0.0).is_err());
    assert_eq!(
        SpawnMarker::standing(spawn().position, 180.0, 0.0)
            .unwrap()
            .yaw,
        -180.0
    );
    let mut blocks = geometry();
    blocks.remove(&START);
    assert!(
        capture(&blocks, spawn())
            .unwrap_err()
            .contains("Spawn needs")
    );
    blocks.insert(START, "minecraft:stone");
    blocks.insert([-2, 102, 15], "minecraft:stone"); // above and outside the cuboid
    let edge = SpawnMarker::standing([-0.9, 101.0, 15.5], 0.0, 0.0).unwrap();
    assert!(
        capture(&blocks, edge)
            .unwrap_err()
            .contains("Spawn clearance")
    );
}

#[test]
fn goal_requires_selected_support_and_clear_surface() {
    let mut blocks = geometry();
    blocks.remove(&GOAL);
    assert!(
        capture(&blocks, spawn())
            .unwrap_err()
            .contains("Goal needs")
    );
    blocks.insert(GOAL, "minecraft:cobblestone");
    blocks.insert([0, 102, 18], "minecraft:stone");
    assert!(
        capture(&blocks, spawn())
            .unwrap_err()
            .contains("Goal surface")
    );
    assert!(
        region()
            .capture(
                spawn(),
                [0, 101, 19],
                STANDING,
                |_| true,
                |_| panic!("goal outside region")
            )
            .unwrap_err()
            .contains("goal block must be inside")
    );
}

fn export(dir: &Path, name: &str, snapshot: &Snapshot) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_parkour-export"))
        .arg(dir)
        .arg(name)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(snapshot).unwrap())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn export_names_are_single_safe_path_components() {
    for valid in ["a", "0", "sky-course_01"] {
        validate_name(valid).unwrap();
    }
    let temp = tempfile::tempdir().unwrap();
    for invalid in [
        "",
        "../escape",
        "a/b",
        "a\\b",
        "/root",
        "A",
        "_start",
        "space name",
        "a.json",
    ] {
        assert!(validate_name(invalid).is_err(), "{invalid}");
    }
    assert!(validate_name(&"a".repeat(65)).is_err());
    let destination = temp.path().join("exports");
    assert!(
        !export(
            &destination,
            "../escape",
            &capture(&geometry(), spawn()).unwrap()
        )
        .status
        .success()
    );
    assert!(!destination.exists());
    assert!(!temp.path().join("escape.json").exists());
}

#[test]
fn backend_round_trip_is_canonical_and_existing_output_is_preserved() {
    let mut snapshot = capture(&geometry(), spawn()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let one = temp.path().join("one");
    let two = temp.path().join("two");
    let first = export(&one, "elevated-gap", &snapshot);
    assert!(first.status.success(), "{first:?}");
    let path = one.join("elevated-gap.json");
    assert!(
        String::from_utf8(first.stdout)
            .unwrap()
            .contains(path.to_str().unwrap())
    );
    let bytes = std::fs::read(&path).unwrap();

    snapshot.blocks.reverse();
    let second = export(&two, "elevated-gap", &snapshot);
    assert!(second.status.success(), "{second:?}");
    assert_eq!(bytes, std::fs::read(two.join("elevated-gap.json")).unwrap());
    let course = Course::load(&path).unwrap();
    assert_eq!(course.to_json().unwrap().as_bytes(), bytes);
    assert_eq!(course.format_version, FORMAT_VERSION);
    assert_eq!(course.blocks[0].id, BlockId::Stone);
    assert_eq!(course.blocks[1].id, BlockId::Cobblestone);
    assert_eq!(course.spawn.position, snapshot.spawn.position);
    assert_eq!(course.spawn.yaw, snapshot.spawn.yaw);
    assert_eq!(course.spawn.pitch, snapshot.spawn.pitch);
    assert_eq!(
        course.goal.min,
        BlockPos {
            x: 0,
            y: 101,
            z: 18
        }
    );
    assert_eq!(course.goal.max, course.goal.min);
    assert_eq!(course.goal.min.y + 1, 102);

    snapshot.spawn.yaw = 45.0;
    let duplicate = export(&one, "elevated-gap", &snapshot);
    assert!(!duplicate.status.success());
    assert!(
        String::from_utf8(duplicate.stderr)
            .unwrap()
            .contains("already exists")
    );
    assert_eq!(bytes, std::fs::read(&path).unwrap());
}

#[test]
fn backend_reports_structural_validation_failures_without_publishing() {
    let mut snapshot = capture(&geometry(), spawn()).unwrap();
    snapshot.goal = [0, 100, 17];
    let temp = tempfile::tempdir().unwrap();
    let output = export(temp.path(), "invalid", &snapshot);
    assert!(!output.status.success());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("goal rectangle must be fully supported")
    );
    assert!(!temp.path().join("invalid.json").exists());
}

#[test]
fn backend_keeps_explicit_target_order_and_rejects_invalid_targets() {
    let mut blocks = geometry();
    let first = [0, 101, 17];
    let second = [-1, 100, 16];
    for target in [first, second] {
        blocks.insert(target, "minecraft:stone");
    }
    let mut snapshot = capture(&blocks, spawn()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    snapshot.route = vec![first, second];
    let output = export(temp.path(), "ordered", &snapshot);
    assert!(output.status.success(), "{output:?}");
    let path = temp.path().join("ordered.json");
    let course = Course::load(&path).unwrap();
    let route = course.route.unwrap();
    assert_eq!(route.version, 1);
    assert_eq!(
        route.targets,
        [first, second].map(|[x, y, z]| BlockPos { x, y, z })
    );
    for invalid in [
        vec![GOAL],
        vec![START],
        vec![[9, 100, 16]],
        vec![first, first],
    ] {
        snapshot.route = invalid;
        let output = export(temp.path(), "invalid-route", &snapshot);
        assert!(!output.status.success());
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .contains("Invalid route")
        );
        assert!(!temp.path().join("invalid-route.json").exists());
    }
    snapshot
        .blocks
        .push(([first[0], first[1] + 2, first[2]], "minecraft:stone".into()));
    snapshot.route = vec![first];
    let output = export(temp.path(), "obstructed-route", &snapshot);
    assert!(!output.status.success());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("standing clearance")
    );
    assert!(!temp.path().join("obstructed-route.json").exists());
}

#[test]
fn course_copy_keeps_original_coordinates_and_never_replaces_an_existing_export() {
    let dir = tempfile::tempdir().unwrap();
    let source = include_str!("../fixtures/courses/six-jump.json");
    let copy = || {
        let mut child = Command::new(env!("CARGO_BIN_EXE_parkour-export"))
            .arg("--copy")
            .arg(dir.path())
            .arg("six-jump-copy")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(source.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };
    assert!(copy().status.success());
    let mut expected = Course::from_json(source).unwrap();
    expected.id.0 = "six-jump-copy".into();
    let path = dir.path().join("six-jump-copy.json");
    assert_eq!(Course::load(&path).unwrap(), expected);
    let original = std::fs::read(&path).unwrap();
    assert!(!copy().status.success());
    assert_eq!(std::fs::read(&path).unwrap(), original);
}
