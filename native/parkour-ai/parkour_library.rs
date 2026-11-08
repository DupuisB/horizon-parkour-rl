use crate::{
    authoring::{Cell, MAX_BLOCKS, Region, SpawnMarker, is_air, validate_name},
    course::{BlockPos, Course},
    replay_files::ReplayDirectory,
    replay_geometry::ReplayGeometry,
    studio_editor::Draft,
    world_identity,
};
use horizon_client::mod_api::{Host, LevelRef, NativeBlockEdit, NativeBlockRun};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const MAX_FILES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    BuiltIn,
    Owned,
    Import,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Self::BuiltIn => "Built-in",
            Self::Owned => "My course",
            Self::Import => "Import",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub source: Source,
    pub name: String,
}

pub struct Detail {
    pub entry: Entry,
    pub course: Course,
    pub digest: String,
    pub destination: Result<Draft, String>,
}

impl Detail {
    pub fn read(entry: Entry, world: &str) -> Result<Self, String> {
        let (bytes, course) = entry.read(world)?;
        let digest = format!("{:x}", Sha256::digest(bytes));
        let destination = draft(&course, (-64, 384));
        Ok(Self {
            entry,
            course,
            digest,
            destination,
        })
    }
    pub fn draw_destination(
        &self,
        primitives: &mut horizon_client::world_primitives::WorldPrimitives,
    ) {
        if let Ok(draft) = &self.destination {
            draft.draw(primitives);
            if self.course.blocks.len() <= 256 {
                for block in &self.course.blocks {
                    let pos = cell(block.position).map(f64::from);
                    primitives.box_outline(
                        pos.map(|v| v - 0.01),
                        pos.map(|v| v + 1.01),
                        0x997bf5ee,
                        1.0,
                    );
                }
            }
        }
    }
}

impl Entry {
    pub fn read(&self, world: &str) -> Result<(String, Course), String> {
        validate_name(&self.name)?;
        let read =
            |root: PathBuf| ReplayDirectory::open(&root)?.read(&format!("{}.json", self.name));
        let definition = match self.source {
            Source::BuiltIn => match self.name.as_str() {
                "six-jump" => include_str!("six-jump.json").to_owned(),
                "ceiling-two-jump" => include_str!("ceiling-two-jump.json").to_owned(),
                _ => return Err("Unknown bundled course.".into()),
            },
            Source::Owned => read(world_identity::export_dir(world)?)?,
            Source::Import => read(import_dir(world)?)?,
        };
        let course = Course::from_json(&definition).map_err(|e| format!("Invalid course: {e}"))?;
        if course.id.0 != self.name {
            return Err(format!(
                "The course ID {} must match {}.json.",
                course.id.0, self.name
            ));
        }
        Ok((definition, course))
    }

    pub fn delete(&self, world: &str) -> Result<String, String> {
        if self.source != Source::Owned {
            return Err("Only courses saved in this world can be removed.".into());
        }
        self.read(world)?;
        let dir = world_identity::export_dir(world)?;
        let source = dir.join(format!("{}.json", self.name));
        // An exclusive sibling directory provides a non-clobbering move to a recoverable backup.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let backup = dir.join(format!(".removed-{stamp}"));
        fs::create_dir(&backup).map_err(|e| format!("Cannot create removal backup: {e}"))?;
        fs::rename(&source, backup.join(source.file_name().unwrap()))
            .map_err(|e| format!("Cannot move this course to its backup: {e}"))?;
        Ok(format!("Moved {} to this save's course backup.", self.name))
    }
}

fn import_dir(world: &str) -> Result<PathBuf, String> {
    Ok(world_identity::export_dir(world)?
        .parent()
        .ok_or("No course library root.")?
        .join("_imports"))
}

fn export_dir(world: &str) -> Result<PathBuf, String> {
    Ok(world_identity::export_dir(world)?
        .parent()
        .ok_or("No course library root.")?
        .join("_exports"))
}

pub fn entries(world: &str) -> Result<Vec<Entry>, String> {
    let mut entries = ["six-jump", "ceiling-two-jump"]
        .map(|name| Entry {
            source: Source::BuiltIn,
            name: name.into(),
        })
        .to_vec();
    for (source, dir) in [
        (Source::Owned, world_identity::export_dir(world)?),
        (Source::Import, import_dir(world)?),
    ] {
        let files = match fs::read_dir(&dir) {
            Ok(files) => files,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("Cannot read course folder: {e}")),
        };
        let start = entries.len();
        for (i, file) in files.enumerate() {
            if i >= MAX_FILES {
                return Err(format!(
                    "Course folder exceeds {MAX_FILES} entries: {}",
                    dir.display()
                ));
            }
            let file = file.map_err(|e| format!("Cannot list courses: {e}"))?;
            if let Some(name) = file
                .file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                && validate_name(name).is_ok()
                && file.file_type().is_ok_and(|kind| kind.is_file())
            {
                entries.push(Entry {
                    source,
                    name: name.into(),
                });
            }
        }
        entries[start..].sort_by(|a, b| a.name.cmp(&b.name));
    }
    Ok(entries)
}

pub fn copy(entry: &Entry, world: &str, name: &str, export: bool) -> Result<String, String> {
    validate_name(name)?;
    let (bytes, _) = entry.read(world)?;
    let destination = if export {
        export_dir(world)?
    } else {
        world_identity::export_dir(world)?
    };
    save_copy(&destination, name, &bytes)?;
    Ok(format!(
        "Saved {name}.json in {}",
        if export {
            "courses/_exports"
        } else {
            "My Courses"
        }
    ))
}

/// The managed worker freezes a file from this save's export root.
pub fn prepare_training(entry: &Entry, world: &str, digest: &str) -> Result<String, String> {
    let (bytes, course) = entry.read(world)?;
    if format!("{:x}", Sha256::digest(&bytes)) != digest {
        return Err("Course changed since preview. Select it again.".into());
    }
    if entry.source == Source::Owned {
        return Ok(digest.into());
    }
    let owned = Entry {
        source: Source::Owned,
        name: entry.name.clone(),
    };
    let directory = world_identity::export_dir(world)?;
    if !directory.join(format!("{}.json", entry.name)).exists() {
        save_copy(&directory, &entry.name, &bytes)?;
    }
    let (copied, actual) = owned.read(world)?;
    if actual != course {
        return Err("A different course uses this name in My Courses. Duplicate this course under a new name.".into());
    }
    Ok(format!("{:x}", Sha256::digest(copied)))
}

fn save_copy(destination: &Path, name: &str, bytes: &str) -> Result<(), String> {
    let binary = std::env::var_os("PARKOUR_EXPORTER").ok_or(crate::training::LAUNCH_GUIDANCE)?;
    let mut child = Command::new(binary)
        .arg("--copy")
        .arg(destination)
        .arg(name)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Cannot start course writer: {e}"))?;
    let sent = child
        .stdin
        .take()
        .ok_or("Course writer has no input.")?
        .write_all(bytes.as_bytes());
    let result = child
        .wait_with_output()
        .map_err(|e| format!("Course writer failed: {e}"))?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).trim().into());
    }
    sent.map_err(|e| format!("Cannot send course to the writer: {e}"))?;
    Ok(())
}

pub fn cell(pos: BlockPos) -> Cell {
    [pos.x, pos.y, pos.z]
}

pub fn draft(course: &Course, height: (i32, i32)) -> Result<Draft, String> {
    if course.blocks.len() > MAX_BLOCKS {
        return Err(format!(
            "Studio supports at most {MAX_BLOCKS} course blocks."
        ));
    }
    let first = course.blocks.first().ok_or("Course has no blocks.")?;
    let (mut min, mut max) = (cell(first.position), cell(first.position));
    for block in &course.blocks {
        let p = cell(block.position);
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
    }
    Region::new(min, max, height)?;
    Ok(Draft {
        pos1: Some(min),
        pos2: Some(max),
        spawn: Some(SpawnMarker {
            position: course.spawn.position,
            yaw: course.spawn.yaw,
            pitch: course.spawn.pitch,
        }),
        goal: Some(cell(course.goal.min)),
        goal_max: Some(cell(course.goal.max)),
        route: course
            .route
            .iter()
            .flat_map(|route| route.targets.iter().copied().map(cell))
            .collect(),
        ..Draft::default()
    })
}

#[derive(Clone)]
struct Change {
    cell: Cell,
    before: String,
    after: &'static str,
}

struct Placement {
    geometry: ReplayGeometry,
    changes: Vec<Change>,
}

impl Placement {
    fn plan(
        course: &Course,
        height: (i32, i32),
        loaded: impl Fn(Cell) -> bool,
        read: impl Fn(Cell) -> Option<String>,
    ) -> Result<Self, String> {
        let standing = horizon_client::pose::Pose::Standing.dimensions(1.0);
        let geometry = ReplayGeometry::for_live(
            course,
            None,
            height,
            [f64::from(standing.width), f64::from(standing.height)],
        )?;
        geometry.check_loaded(loaded)?;
        let mut changes = Vec::new();
        for cell in geometry.cells() {
            let before = read(cell)
                .ok_or_else(|| format!("Cannot read {cell:?}. Move closer and retry."))?;
            let after = geometry.expected(cell);
            if before == after || is_air(&before) && after == "minecraft:air" {
                continue;
            }
            if !is_air(&before) {
                return Err(format!(
                    "Placement conflict at {cell:?}. Found {before}, need {after}."
                ));
            }
            changes.push(Change {
                cell,
                before,
                after,
            });
        }
        Ok(Self { geometry, changes })
    }

    fn commit<W: ?Sized>(
        &self,
        world: &mut W,
        loaded: impl Fn(&W, Cell) -> bool,
        read: impl Fn(&W, Cell) -> Option<String>,
        write: impl Fn(&mut W, &[Change], bool) -> Result<u64, String>,
    ) -> Result<(), String> {
        if self.changes.is_empty() {
            return Ok(());
        }
        let result = write(world, &self.changes, false).and_then(|count| {
            if count != self.changes.len() as u64 {
                return Err("Horizon placed fewer blocks than expected.".into());
            }
            self.geometry
                .validate(|p| loaded(world, p), |p| read(world, p))
        });
        if let Err(error) = result {
            let applied = self
                .changes
                .iter()
                .filter(|c| read(world, c.cell).as_deref() == Some(c.after))
                .cloned()
                .collect::<Vec<_>>();
            let restored = applied.is_empty() || write(world, &applied, true).is_ok();
            if !restored
                || self
                    .changes
                    .iter()
                    .any(|c| read(world, c.cell).as_deref() != Some(&c.before))
            {
                return Err(format!(
                    "Placement failed and rollback could not be verified. {error}"
                ));
            }
            return Err(format!("Placement rolled back. {error}"));
        }
        Ok(())
    }
}

fn bulk(changes: &[Change], rollback: bool) -> NativeBlockEdit {
    let mut edit = NativeBlockEdit::default();
    for change in changes {
        let [x, y, z] = change.cell;
        let (value, expected) = if rollback {
            (change.before.as_str(), change.after)
        } else {
            (change.after, change.before.as_str())
        };
        let index = |names: &mut Vec<String>, id: &str| {
            if let Some(i) = names.iter().position(|name| name == id) {
                return i as u32;
            }
            names.push(id.into());
            (names.len() - 1) as u32
        };
        edit.runs.push(NativeBlockRun {
            x,
            y,
            z,
            height: 1,
            surface: None,
            block: index(&mut edit.palette, value),
            only: Some(index(&mut edit.filters, expected)),
        });
    }
    edit
}

/// Keep a reserved horizontal corridor around the dedicated worlds' spawn pad.
pub fn check_staging(
    host: &dyn Host,
    draft: &Draft,
    height: (i32, i32),
    read: impl Fn(Cell) -> Option<String>,
) -> Result<(), String> {
    use horizon_client::flatgen::parkour_pad_bounds;
    const BUFFER: i32 = 32;
    let region = draft.region(height)?;
    let (min, max) = region.bounds();
    let settings = host
        .world_dir()
        .and_then(|root| horizon_client::save::world_gen_settings(&root));
    let Some(settings) = settings
        .as_ref()
        .and_then(|tag| tag.get("dimensions"))
        .and_then(|tag| tag.get("minecraft:overworld"))
        .and_then(|tag| tag.get("generator"))
        .and_then(|tag| tag.get("settings"))
    else {
        return Ok(());
    };
    let staging = horizon_client::save::text(settings.get("parkour_staging"));
    if !matches!(
        staging.as_deref(),
        Some("minecraft:stone" | "minecraft:sandstone")
    ) {
        return Ok(());
    }
    let at_origin = horizon_client::save::number(settings.get("parkour_staging_origin")) == Some(1);
    let (pad_min, pad_max) = parkour_pad_bounds(at_origin, height.0);
    if [0, 2]
        .into_iter()
        .any(|axis| max[axis] < pad_min[axis] - BUFFER || min[axis] > pad_max[axis] + BUFFER)
        || (region.contains(pad_min) && region.contains(pad_max))
    {
        return Ok(());
    }
    for x in pad_min[0]..=pad_max[0] {
        for z in pad_min[2]..=pad_max[2] {
            let cell = [x, pad_min[1], z];
            if !read(cell).is_some_and(|state| is_air(&state)) {
                return Err(format!(
                    "Staging pad at {cell:?} could catch a fall. Fly clear of it and remove the pad, or build farther away."
                ));
            }
        }
    }
    Ok(())
}

pub fn place(
    course: &Course,
    host: &mut dyn Host,
    level: LevelRef,
    player: [f64; 3],
) -> Result<(Draft, Vec<Cell>), String> {
    let height = level
        .height(host)
        .ok_or("The destination world is unavailable.")?;
    let draft = draft(course, height)?;
    check_staging(host, &draft, height, |cell| level.block_state(host, cell))?;
    let plan = Placement::plan(
        course,
        height,
        |p| level.is_loaded(host, p),
        |p| level.block_state(host, p),
    )?;
    if plan.changes.iter().any(|change| {
        let [x, y, z] = change.cell.map(f64::from);
        player[0] > x - 0.3
            && player[0] < x + 1.3
            && player[1] > y - 1.8
            && player[1] < y + 1.0
            && player[2] > z - 0.3
            && player[2] < z + 1.3
    }) {
        return Err("Move away from the destination before placing this course.".into());
    }
    plan.commit(
        host,
        |host, p| level.is_loaded(host, p),
        |host, p| level.block_state(host, p),
        |host, changes, rollback| host.edit_blocks(level.dimension(), &bulk(changes, rollback)),
    )?;
    Ok((
        draft,
        plan.changes.iter().map(|change| change.cell).collect(),
    ))
}

#[cfg(test)]
mod m8_placement_tests {
    use super::*;
    use std::collections::HashMap;
    const HEIGHT: (i32, i32) = (-64, 384);
    fn read(world: &HashMap<Cell, String>, cell: Cell) -> Option<String> {
        Some(
            world
                .get(&cell)
                .map_or("minecraft:cave_air", String::as_str)
                .into(),
        )
    }
    fn write(
        world: &mut HashMap<Cell, String>,
        changes: &[Change],
        rollback: bool,
    ) -> Result<u64, String> {
        for change in changes {
            world.insert(
                change.cell,
                if rollback {
                    change.before.clone()
                } else {
                    change.after.into()
                },
            );
        }
        Ok(changes.len() as u64)
    }

    #[test]
    fn six_jump_placement_preserves_matching_cells_and_rejects_conflicts_and_unloaded_chunks() {
        let course = Course::from_json(include_str!("six-jump.json")).unwrap();
        let mut world = HashMap::from([([0, 63, 0], "minecraft:stone".into())]);
        assert!(Placement::plan(&course, HEIGHT, |_| false, |c| read(&world, c)).is_err());
        world.insert([0, 63, 2], "minecraft:sandstone".into());
        assert!(
            Placement::plan(&course, HEIGHT, |_| true, |c| read(&world, c))
                .err()
                .unwrap()
                .contains("[0, 63, 2]")
        );
        world.remove(&[0, 63, 2]);
        let plan = Placement::plan(&course, HEIGHT, |_| true, |c| read(&world, c)).unwrap();
        assert_eq!(plan.changes.len(), course.blocks.len() - 1);
        plan.commit(&mut world, |_, _| true, read, write).unwrap();
        for block in &course.blocks {
            assert_eq!(
                world.get(&cell(block.position)).map(String::as_str),
                Some("minecraft:stone")
            );
        }
        assert!(
            Placement::plan(&course, HEIGHT, |_| true, |c| read(&world, c))
                .unwrap()
                .changes
                .is_empty()
        );
    }

    #[test]
    fn dedicated_flat_worlds_generate_the_versioned_pad_and_surrounding_void() {
        use horizon_client::{chunk::LevelShape, flatgen::FlatTerrain, streaming::ChunkGenerator};
        use horizon_world::nbt::Tag;
        let Some(root) = std::env::var_os("HORIZON_TEST_RESOURCES")
            .or_else(|| std::env::var_os("HORIZON_RESOURCES"))
        else {
            eprintln!("Set HORIZON_TEST_RESOURCES to test the dedicated terrain presets.");
            return;
        };
        let root = Path::new(&root);
        let registry = horizon_client::assets::Assets::load(root).unwrap().registry;
        let biomes = horizon_client::biome::Biomes::load(root).unwrap();
        for (material, at_origin) in [("minecraft:stone", false), ("minecraft:sandstone", true)] {
            let settings = Tag::compound([
                ("biome", Tag::String("minecraft:the_void".into())),
                ("features", Tag::Byte(0)),
                ("lakes", Tag::Byte(0)),
                (
                    "layers",
                    Tag::List(vec![Tag::compound([
                        ("block", Tag::String("minecraft:air".into())),
                        ("height", Tag::Int(1)),
                    ])]),
                ),
                ("parkour_staging", Tag::String(material.into())),
                ("parkour_staging_origin", Tag::Byte(i8::from(at_origin))),
            ]);
            let data = Tag::compound([(
                "dimensions",
                Tag::compound([(
                    "minecraft:overworld",
                    Tag::compound([(
                        "generator",
                        Tag::compound([
                            ("type", Tag::String("minecraft:flat".into())),
                            ("settings", settings),
                        ]),
                    )]),
                )]),
            )]);
            let flat = FlatTerrain::from_settings(&data, registry, &biomes, LevelShape::OVERWORLD)
                .unwrap();
            use horizon_client::flatgen::parkour_pad_bounds;
            let (min, max) = parkour_pad_bounds(at_origin, -64);
            let spawn = if at_origin {
                ((0, 0), 1)
            } else {
                ((-3, -3), -60)
            };
            assert_eq!(flat.parkour_staging_spawn(), Some(spawn));
            for cx in (min[0] >> 4)..=(max[0] >> 4) {
                for cz in (min[2] >> 4)..=(max[2] >> 4) {
                    let pad = flat.finish(flat.proto(&mut (), cx, cz));
                    for x in cx * 16..cx * 16 + 16 {
                        for z in cz * 16..cz * 16 + 16 {
                            let expected = if (min[0]..=max[0]).contains(&x)
                                && (min[2]..=max[2]).contains(&z)
                            {
                                material
                            } else {
                                "minecraft:air"
                            };
                            assert_eq!(
                                registry.state(pad.block(x, min[1], z)).unwrap().name,
                                expected
                            );
                            assert_eq!(
                                registry.state(pad.block(x, min[1] + 1, z)).unwrap().name,
                                "minecraft:air"
                            );
                        }
                    }
                }
            }
            let outside = flat.finish(flat.proto(&mut (), 1, 1));
            for y in -64..320 {
                assert_eq!(
                    registry.state(outside.block(16, y, 16)).unwrap().name,
                    "minecraft:air"
                );
            }
        }
    }

    #[test]
    fn staging_guard_reads_world_settings_before_the_chunk_folder_exists() {
        use horizon_client::save::{
            WorldGen, WorldPreset, dimension_dir, write_world_gen_settings_with,
        };
        use horizon_world::nbt::Tag;
        use std::{collections::hash_map::RandomState, hash::BuildHasher};

        struct SaveRoot(PathBuf);
        impl Host for SaveRoot {
            fn world_dir(&self) -> Option<PathBuf> {
                Some(self.0.clone())
            }
        }

        let root =
            std::env::temp_dir().join(format!("parkour-{:x}", RandomState::new().hash_one(())));
        fs::create_dir(&root).unwrap();
        write_world_gen_settings_with(
            &root,
            42,
            WorldGen {
                preset: WorldPreset::Flat,
                ..WorldGen::default()
            },
            Some(Tag::compound([(
                "parkour_staging",
                Tag::String("minecraft:sandstone".into()),
            )])),
            None,
        )
        .unwrap();
        assert!(!dimension_dir(&root, "minecraft:overworld").exists());
        let host = SaveRoot(root.clone());
        let near = Draft {
            pos1: Some([-40, 63, -40]),
            pos2: Some([-38, 63, -38]),
            ..Draft::default()
        };
        assert!(
            check_staging(&host, &near, HEIGHT, |_| Some("minecraft:sandstone".into()))
                .unwrap_err()
                .contains("Staging pad")
        );
        let course = Course::from_json(include_str!("six-jump.json")).unwrap();
        check_staging(&host, &draft(&course, HEIGHT).unwrap(), HEIGHT, |_| None).unwrap();
        write_world_gen_settings_with(
            &root,
            42,
            WorldGen {
                preset: WorldPreset::Flat,
                ..WorldGen::default()
            },
            Some(Tag::compound([
                ("parkour_staging", Tag::String("minecraft:sandstone".into())),
                ("parkour_staging_origin", Tag::Byte(1)),
            ])),
            None,
        )
        .unwrap();
        let six_jump = draft(&course, HEIGHT).unwrap();
        assert!(
            check_staging(&host, &six_jump, HEIGHT, |_| Some(
                "minecraft:sandstone".into()
            ))
            .is_err()
        );
        check_staging(&host, &six_jump, HEIGHT, |_| Some("minecraft:air".into())).unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn partial_write_restores_exact_original_air_state() {
        let course = Course::from_json(include_str!("six-jump.json")).unwrap();
        let mut world = HashMap::new();
        let plan = Placement::plan(&course, HEIGHT, |_| true, |c| read(&world, c)).unwrap();
        let result = plan.commit(
            &mut world,
            |_, _| true,
            read,
            |world, changes, rollback| {
                if rollback {
                    write(world, changes, true)
                } else {
                    write(world, &changes[..2], false)
                }
            },
        );
        assert!(result.unwrap_err().contains("rolled back"));
        for block in &course.blocks {
            assert_eq!(
                read(&world, cell(block.position)).as_deref(),
                Some("minecraft:cave_air")
            );
        }
    }
}
