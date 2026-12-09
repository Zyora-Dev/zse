//! Zeru runtime: opens an artifact and executes it.
//!
//! Cold start is the headline metric, so the open path does exactly four
//! things: open(2), one pread, validate, mmap. Everything a conventional
//! engine does at startup already happened in the compiler.

pub mod batch;
pub mod http;
pub mod map;
pub mod sys;

pub use map::{Artifact, OpenError};
