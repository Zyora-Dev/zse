//! CPU inference. The backend that runs anywhere.
//!
//! Metal needs a Mac, CUDA needs an NVIDIA card. Most Windows laptops
//! have neither -- integrated Intel or AMD graphics and nothing else --
//! so without this the engine has no path on the commonest machine
//! there is. It is slower than either GPU backend by a wide margin;
//! that is the trade for running at all.
//!
//! The arithmetic matches the GPU backends op for op: same f32
//! accumulation, same activation approximations, same norm
//! conventions. An artifact must produce the same tokens whichever
//! backend reads it, or the format means nothing.

pub mod kernels;
pub mod model;
pub mod pool;

pub use model::Model;
