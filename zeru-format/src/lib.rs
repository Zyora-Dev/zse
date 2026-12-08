//! Zeru artifact format.
//!
//! The contract between the Zeru compiler and the Zeru runtime. The compiler
//! does all graph construction, memory planning, kernel selection and layout
//! ahead of time; this crate defines the file it writes and the runtime maps.
//!
//! Design goal: opening a model should be `mmap` + read header + one
//! allocation. Everything that an engine normally does at startup — parse,
//! build graph, plan memory, select kernels, warm up — is absent here
//! because it already happened.
//!
//! No dependencies, by design.

#![forbid(unsafe_op_in_unsafe_fn)]

pub mod header;
pub mod plan;
pub mod safetensors;
pub mod tape;
pub mod tokenizer;

pub use header::{AttnKind, Header, HeaderError, ModelShape, QuantScheme, SectionRef};
pub use plan::{ArenaDesc, BufferDesc, BufferId, MemoryPlan, Residency, DEFAULT_MAX_BUFFER_BYTES};
pub use tape::{
    Op, OpKind, TapeHeader, TensorDesc, TensorId, TensorRole, INVALID_BUFFER, INVALID_TENSOR,
};

#[cfg(test)]
mod tests;
