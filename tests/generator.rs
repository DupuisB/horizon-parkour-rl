use horizon_parkour_rl::{
    course::{BlockId, BlockPos, Course, FORMAT_VERSION, Goal},
    generator::{CourseFamily, GenerationError, GeneratorConfig, generate_course},
};
use std::{collections::HashSet, fs, process::Command};

const FAMILIES: [CourseFamily; 3] = [
    CourseFamily::Straight,
    CourseFamily::Diagonal,
    CourseFamily::Sequence,
];

#[test]
fn generation_and_json_round_trips_are_deterministic() {
    for family in FAMILIES {
        let config = GeneratorConfig::new(family);
        for seed in [0, 1, 12345, u64::MAX] {
            let course = generate_course(seed, &config).unwrap();
            let json = course.to_json().unwrap();
            let repeated = generate_course(seed, &config).unwrap();
            assert_eq!(repeated, course);
            assert_eq!(repeated.to_json().unwrap(), json);
            let loaded = Course::from_json(&json).unwrap();
            assert_eq!(loaded, course);
            assert_eq!(loaded.to_json().unwrap(), json);
        }
    }
}

#[test]
fn independent_cli_processes_export_identical_loader_compatible_json() {
    let directory = tempfile::tempdir().unwrap();
    for family in FAMILIES {
        let [first, second] = ["first.json", "second.json"].map(|file| directory.path().join(file));
        for path in [&first, &second] {
            let run = Command::new(env!("CARGO_BIN_EXE_generate-course"))
                .args(["--seed", "12345", "--family", family.name(), "--output"])
                .arg(path)
                .output()
                .unwrap();
            assert!(run.status.success(), "{run:?}");
        }
        assert_eq!(fs::read(&first).unwrap(), fs::read(&second).unwrap());
        let expected = generate_course(12345, &GeneratorConfig::new(family)).unwrap();
        assert_eq!(Course::load(&first).unwrap(), expected);
        assert_eq!(
            fs::read_to_string(&first).unwrap(),
            expected.to_json().unwrap()
        );
    }
}

#[test]
fn cli_rejects_invalid_seed_without_creating_output() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("course.json");
    let run = Command::new(env!("CARGO_BIN_EXE_generate-course"))
        .args(["--seed", "-1", "--family", "straight", "--output"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("--seed"));
    assert!(!path.exists());
}

// Reconstruct rectangles from the exported blocks by grouping consecutive Z rows.
fn assert_layout(course: &Course, config: &GeneratorConfig) {
    course.validate().unwrap();
    assert_eq!(course.format_version, FORMAT_VERSION);
    assert_eq!(course.spawn.position, [0.5, 64.0, 0.5]);
    assert_eq!((course.spawn.yaw, course.spawn.pitch), (0.0, 0.0));
    assert!(course.blocks.len() <= config.max_blocks);
    let mut by_row = course.blocks.clone();
    by_row.sort_unstable_by_key(|block| block.position.z);
    assert!(by_row.iter().all(|block| block.position.y == 63));
    let mut platforms = Vec::new();
    let mut remaining = by_row.as_slice();
    while let Some(first) = remaining.first() {
        let rows = remaining
            .windows(2)
            .position(|pair| pair[1].position.z - pair[0].position.z > 1);
        let (pad, rest) = remaining.split_at(rows.map_or(remaining.len(), |index| index + 1));
        let min_x = pad.iter().map(|block| block.position.x).min().unwrap();
        let max_x = pad.iter().map(|block| block.position.x).max().unwrap();
        let min = BlockPos {
            x: min_x,
            ..first.position
        };
        let max = BlockPos {
            x: max_x,
            ..pad.last().unwrap().position
        };
        let width = u8::try_from(max.x - min.x + 1).unwrap();
        let depth = u8::try_from(max.z - min.z + 1).unwrap();
        assert!(config.width.contains(&width));
        assert!(config.depth.contains(&depth));
        assert_eq!(pad.len(), usize::from(width) * usize::from(depth));
        let material = if rest.is_empty() {
            BlockId::Cobblestone
        } else {
            BlockId::Stone
        };
        assert!(pad.iter().all(|block| block.id == material));
        platforms.push(Goal { min, max });
        remaining = rest;
    }
    assert_eq!(platforms.len(), usize::from(config.platform_count));
    assert_eq!(platforms[0].min, BlockPos { x: 0, y: 63, z: 0 });
    assert_eq!(course.goal, *platforms.last().unwrap());
    for pair in platforms.windows(2) {
        let lateral = u8::try_from(pair[1].min.x.abs_diff(pair[0].min.x)).unwrap();
        let gap = u8::try_from(pair[1].min.z - pair[0].max.z - 1).unwrap();
        assert!(config.lateral.contains(&lateral));
        assert!(config.gap.contains(&gap));
    }
}

#[test]
fn validates_one_thousand_seeds_per_family_and_measures_geometry_diversity() {
    for family in FAMILIES {
        let config = GeneratorConfig::new(family);
        let mut layouts = HashSet::new();
        for seed in 0..1_000 {
            let course = generate_course(seed, &config).unwrap();
            assert_layout(&course, &config);
            layouts.insert(
                course
                    .blocks
                    .iter()
                    .map(|block| block.position)
                    .collect::<Vec<_>>(),
            );
        }
        println!(
            "{}: 1,000 seeds, {} distinct block layouts",
            family.name(),
            layouts.len()
        );
        assert!(layouts.len() >= 100);
    }
}

#[test]
fn accepts_minimum_and_maximum_layouts_with_exact_block_budgets() {
    for (config, count) in [
        (
            GeneratorConfig {
                gap: 1..=1,
                width: 1..=1,
                depth: 1..=1,
                max_blocks: 2,
                ..GeneratorConfig::new(CourseFamily::Straight)
            },
            2,
        ),
        (
            GeneratorConfig {
                gap: 6..=6,
                lateral: 4..=4,
                width: 8..=8,
                depth: 8..=8,
                platform_count: 6,
                max_blocks: 384,
                ..GeneratorConfig::new(CourseFamily::Sequence)
            },
            384,
        ),
    ] {
        for seed in [0, u64::MAX] {
            let course = generate_course(seed, &config).unwrap();
            assert_layout(&course, &config);
            assert_eq!(course.blocks.len(), count);
        }
    }
}

#[test]
fn rejects_out_of_range_parameters_and_insufficient_worst_case_budget() {
    let straight = GeneratorConfig::new(CourseFamily::Straight);
    let diagonal = GeneratorConfig::new(CourseFamily::Diagonal);
    let sequence = GeneratorConfig::new(CourseFamily::Sequence);
    let reversed_gap = std::ops::RangeInclusive::new(3, 1);
    for (config, field) in [
        (
            GeneratorConfig {
                gap: reversed_gap,
                ..straight.clone()
            },
            "gap",
        ),
        (
            GeneratorConfig {
                gap: 0..=2,
                ..straight.clone()
            },
            "gap",
        ),
        (
            GeneratorConfig {
                gap: 1..=7,
                ..straight.clone()
            },
            "gap",
        ),
        (
            GeneratorConfig {
                width: 0..=1,
                ..straight.clone()
            },
            "platform width",
        ),
        (
            GeneratorConfig {
                depth: 1..=9,
                ..straight.clone()
            },
            "platform depth",
        ),
        (
            GeneratorConfig {
                lateral: 0..=1,
                ..straight.clone()
            },
            "lateral displacement",
        ),
        (
            GeneratorConfig {
                lateral: 0..=1,
                ..diagonal
            },
            "lateral displacement",
        ),
        (
            GeneratorConfig {
                lateral: 4..=5,
                ..sequence.clone()
            },
            "lateral displacement",
        ),
        (
            GeneratorConfig {
                platform_count: 3,
                ..straight.clone()
            },
            "platform count",
        ),
        (
            GeneratorConfig {
                platform_count: 2,
                ..sequence.clone()
            },
            "platform count",
        ),
        (
            GeneratorConfig {
                platform_count: 7,
                ..sequence
            },
            "platform count",
        ),
        (
            GeneratorConfig {
                max_blocks: 0,
                ..straight.clone()
            },
            "maximum block count",
        ),
        (
            GeneratorConfig {
                max_blocks: 385,
                ..straight.clone()
            },
            "maximum block count",
        ),
    ] {
        assert!(
            matches!(generate_course(0, &config), Err(GenerationError::InvalidParameter(name)) if name == field)
        );
    }
    assert!(matches!(
        generate_course(
            0,
            &GeneratorConfig {
                max_blocks: 31,
                ..straight
            }
        ),
        Err(GenerationError::BlockBudget {
            required: 32,
            limit: 31
        })
    ));
}
