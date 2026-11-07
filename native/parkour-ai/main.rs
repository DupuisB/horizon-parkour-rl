//! Development client entry point for the Parkour AI native mod.
#![forbid(unsafe_code)]

mod authoring;
mod commands;
mod parkour_ai;

#[global_allocator]
static ALLOCATOR: horizon_threads::Allocator = horizon_threads::ALLOCATOR;

static MOD_API_LEVEL: [u8; 27] = horizon_mods::api_level::MARK;

fn main() {
    std::hint::black_box(&MOD_API_LEVEL);
    horizon_client::mod_api::name_mods(&["parkour-ai"]);
    horizon_client::entry::main_with(vec![parkour_ai::hooks()].into());
}
