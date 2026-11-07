//! Portable course definitions for Minecraft parkour research.

pub mod authoring;
#[cfg(feature = "horizon")]
pub mod benchmark;
pub mod course;
mod course_storage;
#[cfg(feature = "horizon")]
pub mod environment;
pub mod generator;
#[cfg(feature = "horizon")]
pub mod reachability;
pub mod replay;

#[cfg(feature = "python")]
mod python;
