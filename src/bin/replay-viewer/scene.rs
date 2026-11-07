//! Adapter to the pinned Horizon graphical client.
use crate::{
    overlay,
    replay::{Replay, orientation},
    view::{Camera, View},
};
use glam::{DVec3, Mat4, Vec3};
use horizon_client_lib::{
    Result,
    assets::{Assets, RenderAssets},
    biome::Biomes,
    blocks::BlockFacts,
    camera,
    chunk::Chunk,
    environment::{Environment, Sky},
    gfx::{Frame, Renderer, SectionKey, panorama::Faces},
    gizmos::{self, Gizmos},
    graphics::GraphicsApi,
    hud::{HudAtlas, HudBatch},
    light,
    mesher::{MeshTables, Mesher, SectionMesh},
    mobs::{self, Part},
    models, weather,
    world::World,
};
use horizon_core::biome::BiomeZoom;
use horizon_parkour_rl::{course::Course, environment::course_world};
use std::{path::Path, sync::Arc};
use winit::window::Window;

pub struct Scene {
    assets: RenderAssets,
    sections: Vec<(SectionKey, SectionMesh)>,
    player: Part,
    skin_uv: [f32; 4],
    sky: Sky,
    overlay: Gizmos,
    atlas: HudAtlas,
}

impl Scene {
    pub fn load(root: &Path, course: &Course, replay: Option<&Replay>) -> Result<Self> {
        let assets = Assets::load(root)?;
        let render = RenderAssets::load(root, &assets)?;
        let facts = BlockFacts::load(root, assets.registry)?;
        let biomes = Biomes::load(root)?;
        let visibility = models::load_visibility(root, assets.registry)?;
        let tables = MeshTables::new(&assets, &render, &facts, visibility.clone())?;
        let lights = light::LightTables::load(root, assets.registry, &facts)?;
        let mut world = course_world(course, assets.registry, 0)?;
        let mut columns: Vec<_> = world.chunks.keys().copied().collect();
        columns.sort_unstable();
        for &(x, z) in &columns {
            let lighting = light::light_chunk(&region(&world, x, z), &lights, true);
            let chunk = world.chunks.get_mut(&(x, z)).expect("listed column");
            light::apply_lighting(Arc::make_mut(chunk), lighting);
        }

        let mut mesher = Mesher {
            nether_shading: false,
            shader_pack_lighting: false,
            separate_ao: false,
            shader_pack: false,
            assets: &assets,
            render: &render,
            tables: &tables,
            biomes: &biomes,
            visibility,
            zoom: BiomeZoom::new(0),
            blend_radius: 0,
            smooth_lighting: true,
            cutout_leaves: true,
            translucent_layers: &[],
            leaf_culling: Default::default(),
        };
        let mut sections = Vec::new();
        for (x, z) in columns {
            let region = region(&world, x, z);
            for sy in 0..world.layout().sections() as i32 {
                let mut mesh = mesher.mesh(&region, sy);
                if mesh.compute_bounds().is_some() {
                    mesh.sort_solid();
                    sections.push(((x, sy, z), mesh));
                }
            }
        }

        let player =
            mobs::load_model(root, "minecraft:player#main").ok_or("missing player model")?;
        let atlas = HudAtlas::build(root)?;
        let skin = atlas
            .sprites
            .get("entity/player/wide/steve")
            .ok_or("missing default player skin")?;
        let skin_uv = [skin.u0, skin.v0, skin.u1, skin.v1];

        let plains = biomes.get(biomes.id("minecraft:plains"));
        let sky = Environment::load(root)?.sample(
            6000,
            plains.sky.map(horizon_client_lib::biome::rgb),
            plains.fog.map(horizon_client_lib::biome::rgb),
        );

        Ok(Self {
            assets: render,
            sections,
            player,
            skin_uv,
            sky,
            overlay: overlay::world(course, replay),
            atlas,
        })
    }

    pub fn renderer(&self, window: Arc<Window>) -> Result<Renderer> {
        let assets = &self.assets;
        let transparent = [0; 4];
        // The player skin and the dynamic HUD glyphs share Horizon's atlas.
        self.atlas.font.reset_cache();
        let atlas_pixels = self.atlas.pixels();
        let mut renderer = pollster::block_on(Renderer::new(
            window,
            false,
            &assets.pixels.get(),
            assets.sprite_size,
            assets.sprite_minimum_size,
            assets.texture_layers,
            &assets.sprite_mips,
            &assets.animations,
            (&atlas_pixels, self.atlas.width, self.atlas.height),
            (&transparent, 1, 1),
            (&transparent, 1, 1),
            (&transparent, 1),
            Arc::new(Faces::colour([0; 4])),
            None,
            None,
            GraphicsApi::default(),
            false,
            false,
            false,
        ))?;
        for (key, mesh) in &self.sections {
            renderer.upload(*key, mesh);
        }
        Ok(renderer)
    }

    pub fn draw(
        &self,
        renderer: &mut Renderer,
        course: &Course,
        replay: Option<&Replay>,
        view: &View,
    ) -> Result<bool> {
        let position = replay.map_or(course.spawn.position, |replay| replay.current().position);
        let feet = DVec3::from_array(position);
        let Camera {
            position: camera,
            yaw,
            pitch,
            distance,
        } = view.camera(feet);
        let [player_yaw, player_pitch] =
            replay.map_or_else(|| orientation(course), Replay::current_orientation);
        // Horizon's standing LivingEntityRenderer transform. The native model's
        // root is in model pixels with its feet below the pivot.
        let base = Mat4::from_translation((feet - camera).as_vec3())
            * Mat4::from_rotation_y((180.0 - player_yaw).to_radians())
            * Mat4::from_scale(Vec3::new(-1.0, -1.0, 1.0))
            * Mat4::from_translation(Vec3::new(0.0, -1.501, 0.0));
        let pose = |part: &Part| {
            let mut pose = part.pose;
            if part.name == "head" {
                pose[3] = player_pitch.to_radians();
            }
            pose
        };
        let mut entities = Vec::new();
        mobs::render_model(
            &self.player,
            base,
            &pose,
            self.skin_uv,
            mobs::render::FULL_BRIGHT,
            0,
            &mut entities,
        );
        let (depth_lines, top_lines) = if view.overlay {
            let matrix = camera::view_matrix(yaw, pitch);
            (
                gizmos::camera_relative(&self.overlay.lines, camera.to_array(), matrix),
                gizmos::camera_relative(&self.overlay.on_top, camera.to_array(), matrix),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut hud = HudBatch::new([renderer.config.width, renderer.config.height]);
        overlay::hud(&self.atlas, &mut hud, course, replay, view);
        renderer.render(&Frame {
            weather: &[],
            weather_time: weather::Time::new(0, 0.0),
            camera,
            yaw,
            pitch,
            fov_degrees: 55.0,
            eye: camera,
            eye_rotation: [yaw, pitch],
            first_person: false,
            bob: glam::Mat4::IDENTITY,
            spin: glam::Mat4::IDENTITY,
            sky: self.sky,
            shadow_scene_revision: (0, 0),
            shadow_cache: false,
            distance: distance * 4.0,
            detail_distance: distance * 4.0,
            depth_far: distance * 8.0,
            underwater: false,
            water_plane: None,
            cave_culling: false,
            title: false,
            sky_blocked: false,
            skybox: true,
            end_sky: false,
            end_sky_sprite: None,
            environment_fog: None,
            water_fog: [0.0; 3],
            fog: None,
            dark_disc: false,
            outline: Vec::new(),
            outline_after_terrain: false,
            outline_high_contrast: false,
            pvp: Default::default(),
            debug_lines: &depth_lines,
            debug_lines_on_top: &top_lines,
            debug_crosshair: &[],
            hud: &hud,
            glint_alpha: 0.75,
            glint_ticks: 0.0,
            nether_lighting: false,
            entities: &entities,
            static_block_entities: &[],
            visible_static_block_entity_sections: &[],
            static_block_entity_stats: Default::default(),
            entity_motion: &[],
            entity_spans: &[],
            skin: None,
            glowing: &[],
            dynamic_lights: &[],
            colored_lights: &[],
            emissive_layers: &[],
            clouds: None,
            lightning: Default::default(),
            additive: &[],
            see_through: &[],
            world_primitives: Default::default(),
            shadow_only: &[],
            celestial: &[],
            stars: None,
            hand: &[],
            hand_items: &[],
            hand_fov_degrees: 70.0,
            screen: &[],
            pack: Default::default(),
            border: None,
            game_time: 0.0,
            shader_game_time: 0.0,
            end_portal_sprites: [[0.0; 4]; 2],
            crumbling_sprite: [0.0; 4],
            ticks: 0,
            darkness: (0.0, 0.0),
            night_vision: 0.0,
            block_flicker: 0.0,
            boss_darken: 0.0,
            chunk_fade: 0.0,
            post_effects: horizon_client_lib::post_chain::Request::none(),
            menu_blur: None,
        })
    }
}

fn region(world: &World, x: i32, z: i32) -> [[Option<&Chunk>; 3]; 3] {
    std::array::from_fn(|dz| {
        std::array::from_fn(|dx| {
            world
                .chunks
                .get(&(x + dx as i32 - 1, z + dz as i32 - 1))
                .map(Arc::as_ref)
        })
    })
}
