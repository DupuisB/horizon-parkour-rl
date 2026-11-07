use crate::{
    replay::{Replay, Status, orientation},
    view::View,
};
use horizon_client_lib::{
    gizmos::{Gizmos, Line},
    hud::{HudAtlas, HudBatch, rgba},
};
use horizon_parkour_rl::course::{Course, Goal};

const GOAL: u32 = 0xFFFF_D500;
const PATH: u32 = 0xFF26_BAFF;
const LAUNCH: u32 = 0xFFEC_70FF;
const SUCCESS: u32 = 0xFF56_F051;
const FAILURE: u32 = 0xFFFF_5548;

pub fn world(course: &Course, replay: Option<&Replay>) -> Gizmos {
    let mut overlay = Gizmos::default();
    let corners = goal_corners(course.goal).map(|mut corner| {
        // Lift the outline just above the block faces to avoid z-fighting.
        corner[1] += 0.012;
        corner
    });
    for index in 0..corners.len() {
        overlay.line(
            corners[index],
            corners[(index + 1) % corners.len()],
            GOAL,
            4.0,
        );
    }
    if let Some(replay) = replay {
        for pair in replay.frames().windows(2) {
            let [before, after] = [pair[0], pair[1]];
            if before.position != after.position {
                overlay.on_top.push(Line {
                    start: before.position,
                    end: after.position,
                    color: PATH,
                    width: 3.0,
                });
            }
        }
        for pair in replay.frames().windows(2) {
            if pair[1].jumped == Some(true) {
                marker(&mut overlay, pair[0].position, 0.16, LAUNCH);
            }
        }
        let end = replay.last();
        let color = if end.status == Status::Success {
            SUCCESS
        } else {
            FAILURE
        };
        marker(&mut overlay, end.position, 0.24, color);
    }
    overlay
}

fn goal_corners(Goal { min, max }: Goal) -> [[f64; 3]; 4] {
    let [x0, x1] = [f64::from(min.x), f64::from(max.x + 1)];
    let [z0, z1] = [f64::from(min.z), f64::from(max.z + 1)];
    let y = f64::from(min.y + 1);
    [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]
}

fn marker(overlay: &mut Gizmos, position: [f64; 3], radius: f64, color: u32) {
    for axis in 0..3 {
        let mut start = position;
        let mut end = position;
        start[axis] -= radius;
        end[axis] += radius;
        overlay.on_top.push(Line {
            start,
            end,
            color,
            width: 4.0,
        });
    }
}

fn vector([x, y, z]: [f64; 3]) -> String {
    format!("{x:.5}, {y:.5}, {z:.5}")
}

fn diagnostics(course: &Course, replay: Option<&Replay>) -> Vec<String> {
    let Some(replay) = replay else {
        return vec![
            "Course spawn".into(),
            format!("Feet XYZ  {}", vector(course.spawn.position)),
            angles(orientation(course), false),
        ];
    };
    let frame = replay.current();
    let velocity = frame.velocity.map_or_else(|| "unavailable".into(), vector);
    let grounded = frame.grounded.map_or(
        "unavailable",
        |grounded| {
            if grounded { "true" } else { "false" }
        },
    );
    let mut action = frame.action.map_or_else(
        || "none (reset)".into(),
        |[forward, lateral, jump, sprint]| {
            let modes = frame.crouch.map_or_else(
                || format!("sprint {sprint}"),
                |crouch| format!("sprint {} / crouch {}", 1 - sprint, u8::from(crouch)),
            );
            format!(
                "{} / {} / jump {jump} / {modes}",
                ["neutral", "forward", "back"][forward as usize],
                ["neutral", "left", "right"][lateral as usize]
            )
        },
    );
    if let Some(heading) = frame.heading {
        action.push_str(&format!(" / heading {heading}"));
    }
    vec![
        format!(
            "Tick {}/{}  {:?}  |  Outcome {:?}",
            frame.tick,
            replay.last_tick(),
            frame.status,
            replay.last().status
        ),
        format!("Feet XYZ  {}", vector(frame.position)),
        angles(replay.current_orientation(), frame.yaw.is_some()),
        format!("Velocity XYZ  {velocity}  (blocks/tick)"),
        format!("Grounded  {grounded}"),
        format!("Action  {action}"),
    ]
}

fn angles([yaw, pitch]: [f32; 2], recorded: bool) -> String {
    let source = if recorded {
        "recorded look"
    } else {
        "fixed course look"
    };
    format!("Yaw {yaw:.2}  Pitch {pitch:.2}  ({source})")
}

pub fn hud(
    atlas: &HudAtlas,
    batch: &mut HudBatch,
    course: &Course,
    replay: Option<&Replay>,
    view: &View,
) {
    atlas.font.begin_frame();
    let mut rows = diagnostics(course, replay);
    rows.push(format!(
        "[C] {}  [J/L I/K] Orbit  [U/O] Zoom",
        view.mode.label()
    ));
    let mut legend = Vec::new();
    if view.overlay {
        legend.push(("[V]", 0xFFD6_EAFF));
        if replay.is_some() {
            legend.extend([
                ("Path", PATH),
                ("Launch", LAUNCH),
                ("Success", SUCCESS),
                ("Failure", FAILURE),
            ]);
        }
        legend.push(("Goal", GOAL));
    } else {
        rows.push("[V] Overlay off".into());
    }

    let legend_width = legend
        .iter()
        .map(|(label, _)| HudBatch::text_width(atlas, label) + 8.0)
        .sum();
    let width = rows
        .iter()
        .map(|row| HudBatch::text_width(atlas, row))
        .fold(legend_width, f32::max);
    let height = (rows.len() + usize::from(view.overlay)) as f32 * 11.0;
    batch.fill(
        atlas,
        6.0,
        6.0,
        width + 8.0,
        height + 6.0,
        rgba(12, 19, 28, 220),
    );
    for (index, row) in rows.iter().enumerate() {
        batch.text(
            atlas,
            row,
            10.0,
            10.0 + index as f32 * 11.0,
            0xFFFF_FFFF,
            false,
        );
    }
    let mut x = 10.0;
    let y = 10.0 + rows.len() as f32 * 11.0;
    for (label, color) in legend {
        let color = rgba((color >> 16) as u8, (color >> 8) as u8, color as u8, 255);
        x += batch.text(atlas, label, x, y, color, false) + 8.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::example;
    use std::path::Path;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    #[test]
    fn trajectory_segments_index_recorded_samples_and_mark_recorded_events() {
        for (name, terminal_color) in [
            ("m6a6", SUCCESS),
            ("m6b3", FAILURE),
            ("m6b4-success", SUCCESS),
            ("m6b4-lateral", FAILURE),
        ] {
            let (course, replay) = example(root(), name).unwrap();
            let geometry = world(&course, Some(&replay));
            let lines = |color| {
                geometry
                    .on_top
                    .iter()
                    .filter(move |line| line.color == color)
            };
            let points: Vec<_> = lines(PATH).map(|line| (line.start, line.end)).collect();
            let expected: Vec<_> = replay
                .frames()
                .windows(2)
                .map(|pair| (pair[0].position, pair[1].position))
                .filter(|(start, end)| start != end)
                .collect();
            assert_eq!(points, expected);
            assert_eq!(points.first().unwrap().0, course.spawn.position);
            assert_eq!(points.last().unwrap().1, replay.last().position);

            let launches: Vec<_> = lines(LAUNCH).copied().collect();
            assert_eq!(launches.len(), 6);
            assert_marker(&launches[..3], replay.frames()[2].position, 0.16);
            assert_marker(&launches[3..], replay.frames()[14].position, 0.16);
            let terminal: Vec<_> = lines(terminal_color).copied().collect();
            assert_marker(&terminal, replay.last().position, 0.24);
            assert_eq!(
                lines(if terminal_color == SUCCESS {
                    FAILURE
                } else {
                    SUCCESS
                })
                .count(),
                0
            );
        }
    }

    fn assert_marker(lines: &[Line], position: [f64; 3], radius: f64) {
        assert_eq!(lines.len(), 3);
        for (axis, line) in lines.iter().enumerate() {
            let mut start = position;
            let mut end = position;
            start[axis] -= radius;
            end[axis] += radius;
            assert_eq!(line.start, start);
            assert_eq!(line.end, end);
        }
    }

    #[test]
    fn goal_outline_uses_the_m1_top_face_and_inclusive_block_corners() {
        use horizon_parkour_rl::course::BlockPos;
        assert_eq!(
            goal_corners(Goal {
                min: BlockPos {
                    x: -2,
                    y: 67,
                    z: -3
                },
                max: BlockPos { x: 0, y: 67, z: -3 },
            }),
            [
                [-2.0, 68.0, -3.0],
                [1.0, 68.0, -3.0],
                [1.0, 68.0, -2.0],
                [-2.0, 68.0, -2.0]
            ]
        );
        let (course, replay) = example(root(), "m6b4-lateral").unwrap();
        let outline = world(&course, Some(&replay)).lines;
        let corners = [
            [2.0, 64.012, 6.0],
            [3.0, 64.012, 6.0],
            [3.0, 64.012, 10.0],
            [2.0, 64.012, 10.0],
        ];
        assert_eq!(outline.len(), 4);
        for (index, line) in outline.iter().enumerate() {
            assert_eq!(line.start, corners[index]);
            assert_eq!(line.end, corners[(index + 1) % 4]);
        }
    }

    #[test]
    fn hud_uses_native_telemetry_and_identifies_unavailable_values() {
        let (course, mut replay) = example(root(), "m6a6").unwrap();
        let reset = diagnostics(&course, Some(&replay));
        assert_eq!(reset[4], "Grounded  false");
        assert_eq!(reset[5], "Action  none (reset)");
        replay.seek(15);
        assert_eq!(
            diagnostics(&course, Some(&replay)),
            [
                "Tick 15/26  Running  |  Outcome Success",
                "Feet XYZ  1.32496, 64.42000, 3.91500",
                "Yaw 0.00  Pitch 0.00  (fixed course look)",
                "Velocity XYZ  0.01664, 0.33320, 0.30242  (blocks/tick)",
                "Grounded  false",
                "Action  forward / neutral / jump 1 / sprint 1",
            ]
        );
        replay.seek(26);
        assert_eq!(diagnostics(&course, Some(&replay))[4], "Grounded  true");
        replay.seek(0);
        assert_eq!(diagnostics(&course, Some(&replay)), reset);

        let course = Course::load(root().join("fixtures/courses/two-platform-gap.json")).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m7a.json");
        std::fs::write(
            &path,
            r#"{"course":"two-platform-gap","frames":[
              {"tick":0,"position":[0.5,64,0.5],"status":"running"},
              {"tick":1,"position":[0.5,64,4.5],"status":"success","action":[1,0,0,0]}]}"#,
        )
        .unwrap();
        let replay = Replay::load(&course, &path).unwrap();
        let old = diagnostics(&course, Some(&replay));
        assert!(old[3].starts_with("Velocity XYZ  unavailable"));
        assert_eq!(old[4], "Grounded  unavailable");
        assert!(
            world(&course, Some(&replay))
                .on_top
                .iter()
                .all(|line| line.color != LAUNCH)
        );
    }
}
