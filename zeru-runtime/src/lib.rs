//! Zeru runtime: opens an artifact and executes it.
//!
//! Cold start is the headline metric, so the open path does exactly four
//! things: open(2), one pread, validate, mmap. Everything a conventional
//! engine does at startup already happened in the compiler.

pub mod batch;
pub mod http;
pub mod map;
// One `sys` surface, two implementations. Windows has no POSIX file
// or mapping calls, so sys_windows reimplements the same signatures
// over Win32 and everything above this line stays platform-free.
#[cfg(not(windows))]
pub mod sys;
#[cfg(windows)]
#[path = "sys_windows.rs"]
pub mod sys;

pub use map::{Artifact, OpenError};
