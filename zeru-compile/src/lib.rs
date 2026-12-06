//! The Zeru compiler: checkpoint in, artifact out.
//!
//! Replaces what the engine currently hardcodes. `generate.rs` knows OLMoE
//! has 16 layers and 64 experts and where every tensor lives; the compiler
//! reads that from the checkpoint and writes it into an artifact both
//! backends can run.

pub mod arch;
pub mod emit;

pub use arch::{Arch, Behaviour};
pub use emit::Compiler;

#[cfg(test)]
mod tests;
