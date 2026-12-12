//! Opening an artifact.
//!
//! The entire cold-start path is here: open(2), one pread of the header,
//! validate, mmap. No parsing, no copying, no allocation proportional to
//! model size. If this file ever grows a loop over weights, the design has
//! failed.

use crate::sys;
use core::ffi::c_void;
use zeru_format::header::{Header, HeaderError, HEADER_SIZE};

#[derive(Debug)]
pub enum OpenError {
    Io(&'static str, i32),
    ShortRead { got: isize },
    Header(HeaderError),
    NotAFile,
}

/// A mapped artifact. Owns the mapping; unmaps on drop.
pub struct Artifact {
    base: *const u8,
    len: usize,
    header: Header,
}

// SAFETY: the mapping is read-only (PROT_READ) and the struct hands out only
// shared slices, so concurrent reads from several threads are sound.
unsafe impl Send for Artifact {}
unsafe impl Sync for Artifact {}

impl Artifact {
    /// Open and map. This is the cold-start path.
    pub fn open(path: &str) -> Result<Self, OpenError> {
        // NUL-terminate without allocating a CString type.
        let mut cpath = [0u8; 4096];
        let bytes = path.as_bytes();
        if bytes.len() >= cpath.len() {
            return Err(OpenError::NotAFile);
        }
        cpath[..bytes.len()].copy_from_slice(bytes);

        // SAFETY: cpath is NUL-terminated and outlives the call.
        let fd = unsafe { sys::open(cpath.as_ptr() as *const _, sys::O_RDONLY) };
        if fd < 0 {
            return Err(OpenError::Io("open", errno()));
        }

        // Guard so every early return below closes the fd.
        struct Fd(i32);
        impl Drop for Fd {
            fn drop(&mut self) {
                // SAFETY: self.0 is a valid fd we opened and have not closed.
                unsafe { sys::close(self.0) };
            }
        }
        let fd = Fd(fd);

        let len = file_len(fd.0).ok_or(OpenError::Io("fstat", errno()))?;
        if len < HEADER_SIZE as u64 {
            return Err(OpenError::Header(HeaderError::TooSmall {
                got: len as usize,
            }));
        }

        // Read only the header. We do not trust it yet, so it goes into our
        // own stack buffer, not a view into the file.
        let mut buf = [0u8; HEADER_SIZE];
        // SAFETY: buf is HEADER_SIZE bytes and fd is open.
        let n = unsafe { sys::pread(fd.0, buf.as_mut_ptr() as *mut c_void, HEADER_SIZE, 0) };
        if n != HEADER_SIZE as isize {
            return Err(OpenError::ShortRead { got: n });
        }

        // SAFETY: Header is repr(C), all-POD (integers, enums with explicit
        // discriminants, byte arrays), and buf is exactly HEADER_SIZE with
        // no stricter alignment requirement than 8, which the stack buffer
        // satisfies. We read it before validating, which is why validate()
        // must tolerate arbitrary bit patterns.
        let header: Header = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const Header) };

        header.validate(len).map_err(OpenError::Header)?;

        // SAFETY: fd is a valid read-only fd, len > 0.
        let base = unsafe {
            sys::mmap(
                core::ptr::null_mut(),
                len as usize,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                fd.0,
                0,
            )
        };
        if base == sys::MAP_FAILED {
            return Err(OpenError::Io("mmap", errno()));
        }

        // Weights are touched in execution order, but experts are random.
        // Tell the kernel so its readahead does not thrash on MoE.
        if std::env::var_os("ZERU_NO_MADVISE").is_none()
            && header.shape.is_moe()
            && !header.weights.is_empty()
        {
            // SAFETY: the range is inside the mapping we just created.
            unsafe {
                sys::madvise(
                    base.add(header.weights.offset as usize),
                    header.weights.len as usize,
                    sys::MADV_RANDOM,
                );
            }
        }

        Ok(Artifact {
            base: base as *const u8,
            len: len as usize,
            header,
        })
    }

    /// The op tape, in execution order.
    ///
    /// Every backend needs this and the Metal one had its own copy,
    /// which is how the CPU backend first walked the tape by hand and
    /// got it wrong: a 24-layer model read as 169 layers because the
    /// hand-rolled read_unaligned did not match the real stride.
    /// One reader, shared, removes that class of bug.
    pub fn ops(&self) -> &[zeru_format::tape::Op] {
        let Some(bytes) = self.section(self.header.tape) else {
            return &[];
        };
        // A TapeHeader precedes the ops -- n_ops and the decode entry
        // point. Reading from byte 0 instead treats that header as an
        // op and every subsequent one as misaligned, which is how a
        // 24-layer model first read as 169 layers of a kind that does
        // not exist.
        let hdr_size = core::mem::size_of::<zeru_format::tape::TapeHeader>();
        if bytes.len() < hdr_size {
            return &[];
        }
        // SAFETY: the section is at least hdr_size bytes, checked above.
        let th: zeru_format::tape::TapeHeader = unsafe {
            core::ptr::read_unaligned(bytes.as_ptr() as *const zeru_format::tape::TapeHeader)
        };
        let avail = (bytes.len() - hdr_size) / core::mem::size_of::<zeru_format::tape::Op>();
        let n = (th.n_ops as usize).min(avail);
        // SAFETY: Op is repr(C) plain data, n entries fit in the
        // section per the min above, and the mapping outlives the
        // slice.
        unsafe {
            core::slice::from_raw_parts(
                bytes.as_ptr().add(hdr_size) as *const zeru_format::tape::Op,
                n,
            )
        }
    }

    /// The tensor table.
    pub fn tensors(&self) -> &[zeru_format::tape::TensorDesc] {
        let Some(bytes) = self.section(self.header.tensor_table) else {
            return &[];
        };
        let n = bytes.len() / core::mem::size_of::<zeru_format::tape::TensorDesc>();
        // SAFETY: as above.
        unsafe {
            core::slice::from_raw_parts(bytes.as_ptr() as *const zeru_format::tape::TensorDesc, n)
        }
    }

    /// One tensor by id, or None when the id is INVALID_TENSOR or out
    /// of range.
    pub fn tensor(
        &self,
        id: zeru_format::tape::TensorId,
    ) -> Option<&zeru_format::tape::TensorDesc> {
        self.tensors().get(id as usize)
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn file_len(&self) -> usize {
        self.len
    }

    /// Borrow a section. Bounds were validated at open, but we re-check
    /// rather than trust the cached header, since this is cheap.
    pub fn section(&self, sec: zeru_format::SectionRef) -> Option<&[u8]> {
        let end = sec.offset.checked_add(sec.len)?;
        if end > self.len as u64 {
            return None;
        }
        // SAFETY: offset..end is within the mapping, which lives as long as
        // &self, and the mapping is read-only so no aliasing writes exist.
        Some(unsafe {
            core::slice::from_raw_parts(self.base.add(sec.offset as usize), sec.len as usize)
        })
    }

    /// Hint that a byte range will be needed soon. This is the hook the
    /// compiler's Prefetch ops drive: for MoE, the router picks experts and
    /// we start faulting their pages before the expert kernel runs.
    pub fn prefetch(&self, offset: u64, len: u64) {
        let Some(end) = offset.checked_add(len) else {
            return;
        };
        if end > self.len as u64 || len == 0 {
            return;
        }
        // SAFETY: range checked against the mapping length above.
        unsafe {
            sys::madvise(
                self.base.add(offset as usize) as *mut c_void,
                len as usize,
                sys::MADV_WILLNEED,
            );
        }
    }
}

impl Drop for Artifact {
    fn drop(&mut self) {
        // SAFETY: base/len came from a successful mmap and are unmapped once.
        unsafe { sys::munmap(self.base as *mut c_void, self.len) };
    }
}

/// The last OS error, for the message in `OpenError::Io`.
///
/// Windows has no errno: GetLastError is the equivalent, and the
/// numbers do not correspond to POSIX ones. Only the message carries
/// it, so the difference does not matter to callers.
#[cfg(not(windows))]
fn errno() -> i32 {
    extern "C" {
        #[cfg_attr(target_os = "macos", link_name = "__error")]
        #[cfg_attr(target_os = "linux", link_name = "__errno_location")]
        fn errno_location() -> *mut i32;
    }
    // SAFETY: the libc errno location is always valid for the calling thread.
    unsafe { *errno_location() }
}

#[cfg(windows)]
fn errno() -> i32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
    }
    // SAFETY: GetLastError takes nothing and is always callable.
    unsafe { GetLastError() as i32 }
}

fn file_len(fd: i32) -> Option<u64> {
    // lseek to END avoids declaring the whole stat struct, whose layout
    // differs between macOS and Linux. It comes from `sys` rather than
    // a local extern so the Windows build gets GetFileSizeEx instead of
    // a symbol that does not exist there -- declaring it here linked
    // fine on POSIX and failed only at link time on Windows, which
    // `cargo check` cannot see.
    const SEEK_END: i32 = 2;
    const SEEK_SET: i32 = 0;
    // SAFETY: fd is a valid open descriptor.
    let end = unsafe { sys::lseek(fd, 0, SEEK_END) };
    if end < 0 {
        return None;
    }
    // SAFETY: as above; restore the offset so pread-less readers still
    // work. The Windows lseek never moves a pointer, so this is a
    // no-op there.
    unsafe { sys::lseek(fd, 0, SEEK_SET) };
    Some(end as u64)
}
