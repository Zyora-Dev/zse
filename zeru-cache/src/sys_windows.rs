//! The subset of `sys.rs` this crate uses, on Win32.
//!
//! Only open, close, pread and a monotonic clock -- the expert cache
//! reads at offsets and never maps. Signatures match the POSIX module
//! exactly so callers stay platform-free.

use core::ffi::{c_char, c_int, c_void};

pub const O_RDONLY: c_int = 0;

type Handle = *mut c_void;
const INVALID_HANDLE_VALUE: Handle = usize::MAX as Handle;

const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const OPEN_EXISTING: u32 = 3;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: Handle,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share: u32,
        security: *mut c_void,
        creation: u32,
        flags: u32,
        template: Handle,
    ) -> Handle;
    fn CloseHandle(h: Handle) -> i32;
    fn ReadFile(
        h: Handle,
        buf: *mut c_void,
        to_read: u32,
        read: *mut u32,
        overlapped: *mut Overlapped,
    ) -> i32;
    fn GetFileSizeEx(h: Handle, size: *mut i64) -> i32;
    fn QueryPerformanceCounter(count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(freq: *mut i64) -> i32;
}

/// # Safety
/// `path` must be a valid NUL-terminated C string.
unsafe fn wide(path: *const c_char) -> Vec<u16> {
    let mut len = 0usize;
    // SAFETY: caller guarantees a NUL terminator.
    while unsafe { *path.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: len bytes are readable, per the scan above.
    let bytes = unsafe { core::slice::from_raw_parts(path as *const u8, len) };
    String::from_utf8_lossy(bytes)
        .encode_utf16()
        .chain(core::iter::once(0))
        .collect()
}

/// # Safety
/// `path` must be a valid NUL-terminated C string.
pub unsafe fn open(path: *const c_char, _flags: c_int) -> c_int {
    // SAFETY: as documented.
    let w = unsafe { wide(path) };
    // SAFETY: w is NUL-terminated; the rest are constants.
    let h = unsafe {
        CreateFileW(
            w.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            core::ptr::null_mut(),
        )
    };
    if h == INVALID_HANDLE_VALUE {
        return -1;
    }
    h as c_int
}

/// # Safety
/// `fd` must come from `open` and be closed once.
pub unsafe fn close(fd: c_int) -> c_int {
    // SAFETY: as documented.
    if unsafe { CloseHandle(fd as Handle) } != 0 {
        0
    } else {
        -1
    }
}

/// Positional read, via an OVERLAPPED carrying the offset so the file
/// pointer is untouched and concurrent reads do not race.
///
/// # Safety
/// `fd` must be open and `buf` must hold `count` bytes.
pub unsafe fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize {
    let mut done: usize = 0;
    while done < count {
        let chunk = core::cmp::min(count - done, u32::MAX as usize) as u32;
        let off = offset as u64 + done as u64;
        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: off as u32,
            offset_high: (off >> 32) as u32,
            event: core::ptr::null_mut(),
        };
        let mut got: u32 = 0;
        // SAFETY: buf+done is in range per the loop bound; ov is ours.
        let ok = unsafe { ReadFile(fd as Handle, buf.add(done), chunk, &mut got, &mut ov) };
        if ok == 0 {
            return if done > 0 { done as isize } else { -1 };
        }
        if got == 0 {
            break;
        }
        done += got as usize;
    }
    done as isize
}

/// Only the `lseek(fd, 0, SEEK_END)` form is used here -- callers want
/// the file length, not a cursor -- so this answers that directly and
/// leaves the file pointer alone, which pread relies on.
///
/// # Safety
/// `fd` must be open.
pub unsafe fn lseek(fd: c_int, _off: i64, _whence: c_int) -> i64 {
    let mut size: i64 = 0;
    // SAFETY: fd is a valid handle; size is ours.
    if unsafe { GetFileSizeEx(fd as Handle, &mut size) } == 0 {
        return -1;
    }
    size
}

/// Monotonic nanoseconds from the performance counter.
pub fn now_ns() -> u64 {
    let (mut c, mut f): (i64, i64) = (0, 0);
    // SAFETY: both out-pointers are valid for the call.
    unsafe {
        QueryPerformanceCounter(&mut c);
        QueryPerformanceFrequency(&mut f);
    }
    if f == 0 {
        return 0;
    }
    ((c as u128 * 1_000_000_000u128) / f as u128) as u64
}
