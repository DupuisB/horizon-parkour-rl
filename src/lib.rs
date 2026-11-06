//! Portable course definitions for Minecraft parkour research.

#[cfg(feature = "horizon")]
pub mod benchmark;
pub mod course;
#[cfg(feature = "horizon")]
pub mod environment;
pub mod generator;
#[cfg(feature = "horizon")]
pub mod reachability;

#[cfg(feature = "python")]
mod python;
