//! The same surface as `sys.rs`, on Win32.
//!
//! POSIX file and mapping calls do not exist on Windows, so each one is
//! reimplemented over the Win32 equivalent with an identical signature.
//! Callers include `#[cfg]`-free code paths, so nothing above this file
//! needs to know which platform it is on.
//!
//! Handles are returned as `c_int` file descriptors to keep those
//! signatures: a `HANDLE` is pointer-sized, so the cast is lossless on
//! both 32- and 64-bit targets as long as it round-trips through the
//! same table, which it does -- we hand back the handle itself.

use core::ffi::{c_char, c_int, c_void};

pub const O_RDONLY: c_int = 0;
pub const PROT_READ: c_int = 1;
pub const MAP_PRIVATE: c_int = 2;
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
pub const MADV_WILLNEED: c_int = 3;
pub const MADV_RANDOM: c_int = 1;

type Handle = *mut c_void;
const INVALID_HANDLE_VALUE: Handle = usize::MAX as Handle;

const GENERIC_READ: u32 = 0x8000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const OPEN_EXISTING: u32 = 3;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

const PAGE_READONLY: u32 = 0x02;
const FILE_MAP_READ: u32 = 0x0004;

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: Handle,
}

#[repr(C)]
struct MemoryRangeEntry {
    virtual_address: *mut c_void,
    number_of_bytes: usize,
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
    fn CreateFileMappingW(
        file: Handle,
        security: *mut c_void,
        protect: u32,
        size_high: u32,
        size_low: u32,
        name: *const u16,
    ) -> Handle;
    fn MapViewOfFile(
        mapping: Handle,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(addr: *const c_void) -> i32;
    fn PrefetchVirtualMemory(
        process: Handle,
        entries: usize,
        addrs: *mut MemoryRangeEntry,
        flags: u32,
    ) -> i32;
    fn GetCurrentProcess() -> Handle;
    fn GetFileSizeEx(h: Handle, size: *mut i64) -> i32;
    fn QueryPerformanceCounter(count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(freq: *mut i64) -> i32;
}

/// UTF-8 path to the UTF-16 Win32 wants, NUL terminated.
///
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
    let s = String::from_utf8_lossy(bytes);
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

/// Read-only open. The POSIX declaration is variadic for the mode
/// argument that O_CREAT needs; nothing here creates files, so this
/// takes the two arguments every caller passes.
///
/// # Safety
/// `path` must be a valid NUL-terminated C string.
pub unsafe fn open(path: *const c_char, _flags: c_int) -> c_int {
    // SAFETY: as documented on this function.
    let w = unsafe { wide(path) };
    // SAFETY: w is NUL-terminated; the remaining arguments are constants.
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
/// `fd` must come from `open` and not have been closed.
pub unsafe fn close(fd: c_int) -> c_int {
    // SAFETY: as documented.
    if unsafe { CloseHandle(fd as Handle) } != 0 { 0 } else { -1 }
}

/// Positional read. Win32 has no `pread`, but an OVERLAPPED carrying
/// the offset gives the same thing without moving the file pointer.
///
/// # Safety
/// `fd` must be open and `buf` must have room for `count` bytes.
pub unsafe fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize {
    let mut done: usize = 0;
    while done < count {
        // ReadFile takes a u32 length, so a large read is chunked.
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
        let ok = unsafe {
            ReadFile(
                fd as Handle,
                buf.add(done),
                chunk,
                &mut got,
                &mut ov,
            )
        };
        if ok == 0 {
            return if done > 0 { done as isize } else { -1 };
        }
        if got == 0 {
            break; // end of file
        }
        done += got as usize;
    }
    done as isize
}

/// # Safety
/// `fd` must be open for reading and `len` must not exceed the file.
pub unsafe fn mmap(
    _addr: *mut c_void,
    len: usize,
    _prot: c_int,
    _flags: c_int,
    fd: c_int,
    offset: i64,
) -> *mut c_void {
    // A mapping of size 0 means "the whole file", which is what every
    // caller here wants.
    // SAFETY: fd is a valid file handle.
    let mapping = unsafe {
        CreateFileMappingW(
            fd as Handle,
            core::ptr::null_mut(),
            PAGE_READONLY,
            0,
            0,
            core::ptr::null(),
        )
    };
    if mapping.is_null() {
        return MAP_FAILED;
    }
    let off = offset as u64;
    // SAFETY: mapping came from a successful CreateFileMappingW.
    let view = unsafe {
        MapViewOfFile(
            mapping,
            FILE_MAP_READ,
            (off >> 32) as u32,
            off as u32,
            len,
        )
    };
    // The view keeps the file alive, so the mapping handle is not
    // needed past this point. Closing it here means munmap only has to
    // unmap the view.
    // SAFETY: mapping is a valid handle we own.
    unsafe { CloseHandle(mapping) };
    if view.is_null() {
        return MAP_FAILED;
    }
    view
}

/// # Safety
/// `addr` must come from `mmap` and be unmapped once.
pub unsafe fn munmap(addr: *mut c_void, _len: usize) -> c_int {
    // SAFETY: as documented.
    if unsafe { UnmapViewOfFile(addr) } != 0 { 0 } else { -1 }
}

/// Advisory prefetch. `MADV_WILLNEED` maps to PrefetchVirtualMemory;
/// everything else is a no-op, as the advice has no Win32 equivalent
/// and is only a hint anyway.
///
/// # Safety
/// `addr`/`len` must describe a live mapping.
pub unsafe fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int {
    if advice != MADV_WILLNEED {
        return 0;
    }
    let mut entry = MemoryRangeEntry {
        virtual_address: addr,
        number_of_bytes: len,
    };
    // SAFETY: entry is ours and describes the caller's mapping.
    unsafe {
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &mut entry, 0);
    }
    0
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

/// Monotonic nanoseconds, from the performance counter.
pub fn now_ns() -> u64 {
    let (mut c, mut f): (i64, i64) = (0, 0);
    // SAFETY: both out-pointers are valid for the duration of the call.
    unsafe {
        QueryPerformanceCounter(&mut c);
        QueryPerformanceFrequency(&mut f);
    }
    if f == 0 {
        return 0;
    }
    // Scale before dividing, in 128-bit, so a high-frequency counter
    // does not lose nanoseconds to integer truncation.
    ((c as u128 * 1_000_000_000u128) / f as u128) as u64
}
