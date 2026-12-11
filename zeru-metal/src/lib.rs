//! Metal backend for Zeru.
//!
//! Hand-written Objective-C bindings rather than the `metal` crate: the
//! project owns its stack, and the needed surface is about twenty selectors.

pub mod artifact;
pub mod attention;
pub mod batched;
pub mod binding;
pub mod decode;
pub mod device;
pub mod expert_store;
pub mod matmul;
pub mod model;
pub mod objc;
pub use zeru_format::safetensors;

pub use attention::{
    AttnParams, AttnSplitParams, BEST_THREADS_PER_GROUP, PAGED_ATTENTION_SPLIT_SRC,
    PAGED_ATTENTION_SRC,
};
pub use decode::{LayerShape, DECODE_SRC};
// `Storage` is re-exported because the binaries construct buffers with
// it. It was removed once to silence an unused-import warning in the
// library -- the library does not name it, five binaries do, and the
// warning was about the import rather than the export.
pub use device::{Buffer, CommandBuffer, Device, Encoder, Library, Pipeline, Storage};
pub use expert_store::{ExpertSizes, ExpertSpan, Residency, SlotMap};
pub use matmul::BEST_THREADS_PER_GROUP as Q4_BEST_THREADS;
pub use matmul::{
    dequantize_mlx, MoeParams, MoeSlotParams, Q4MlxParams, MOE_FUSED_SRC, MOE_SLOTS_SRC,
    Q4_MLX_MATMUL_SRC,
};
pub use matmul::{dequantize_q4, quantize_q4, Q4Params, Q4_MATMUL_SRC};
pub use matmul::{MOE_OFFSET_SRC, Q4_OFFSET_SRC};
pub use model::{ModelConfig, MODEL_SRC};

#[cfg(test)]
mod tests;
