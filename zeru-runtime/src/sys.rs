//! Raw syscall bindings. Declared here rather than pulled from a crate,
//! because the whole premise is owning the stack end to end.
//!
//! These are the POSIX symbols in libSystem (macOS) / libc (Linux). We link
//! them directly; no `libc` crate, no build script.

use core::ffi::{c_char, c_int, c_void};

pub const O_RDONLY: c_int = 0;
pub const PROT_READ: c_int = 1;
pub const MAP_PRIVATE: c_int = 2;
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

// madvise hints. Values differ per-OS; these are the macOS/BSD ones, which
// happen to match Linux for the two we use.
pub const MADV_WILLNEED: c_int = 3;
pub const MADV_RANDOM: c_int = 1;

extern "C" {
    pub fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    pub fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    pub fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
}

/// Monotonic nanoseconds. Used for the only number that matters here.
pub fn now_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    }
    // CLOCK_MONOTONIC: 6 on macOS, 1 on Linux.
    #[cfg(target_os = "macos")]
    const CLOCK_MONOTONIC: c_int = 6;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_MONOTONIC: c_int = 1;

    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is a valid, properly aligned Timespec we own.
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
