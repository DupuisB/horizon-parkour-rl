//! Portable course definitions for Minecraft parkour research.

pub mod authoring;
pub mod course;
mod course_storage;
#[cfg(feature = "horizon")]
pub mod environment;
pub mod generator;
pub mod replay;

#[cfg(feature = "python")]
mod python;
