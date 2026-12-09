//! CUDA backend for Zeru.
//!
//! Driver API bound by hand, no crates -- the same decision as the Metal
//! backend, for the same reason.

pub mod cublas;
pub mod artifact;
pub mod device;
pub mod model;
pub mod plan;
pub mod gather;
pub mod ipc;
pub mod stream;
pub mod driver;

pub use artifact::Artifact;
pub use device::{
    copy_async, copy_async_to, copy_dtoh_async, Device, DeviceBuffer, Event, Function, Graph, Module, PinnedBuffer, Stream,
    Timer,
};
pub use model::{AttnParams, ModelConfig, MoeParams, Q4Params};
pub use stream::{ExpertStream, StreamStats};

// `batch` and `http` moved to zeru-runtime: the scheduler and the HTTP
// layer were always backend-agnostic (http.rs had no CUDA references at
// all), and Metal needs both. Re-exported here so the CUDA binaries keep
// their existing paths rather than every call site moving at once.
pub use zeru_runtime::{batch, http};
