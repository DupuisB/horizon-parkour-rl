//! Development client entry point for the Parkour AI native mod.
#![forbid(unsafe_code)]

mod archived_config;
mod authoring;
mod best_files;
mod best_loop;
mod commands;
pub mod course;
mod ghost;
mod parkour_ai;
mod parkour_library;
#[cfg(test)]
mod parkour_replay_file_tests;
#[cfg(test)]
mod parkour_replay_fixtures;
pub mod replay;
mod replay_files;
mod replay_geometry;
mod replay_session;
#[allow(dead_code)]
mod resolved_config;
mod run_browser;
mod run_index;
#[path = "parkour_studio.rs"]
mod studio;
mod studio_editor;
mod studio_profiles;
mod training;
mod world_identity;

#[global_allocator]
static ALLOCATOR: horizon_threads::Allocator = horizon_threads::ALLOCATOR;

static MOD_API_LEVEL: [u8; 27] = horizon_mods::api_level::MARK;

fn main() {
    std::hint::black_box(&MOD_API_LEVEL);
    horizon_client::mod_api::name_mods(&["parkour-ai"]);
    horizon_client::entry::main_with(vec![parkour_ai::hooks()].into());
}
