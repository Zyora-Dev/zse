//! CUDA backend for Zeru.
//!
//! Driver API bound by hand, no crates -- the same decision as the Metal
//! backend, for the same reason.

pub mod device;
pub mod driver;

pub use device::{Device, DeviceBuffer, Function, Module, Timer};
