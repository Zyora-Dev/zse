//! Running a compiled `.zeru` artifact.
//!
//! The checkpoint path parses 9,527 tensor descriptors and then issues a
//! separate GPU upload per tensor: measured at 0.84 s + 7.55 s = 8.4 s of
//! startup for OLMoE. None of that work depends on the prompt, so the
//! compiler does it once and writes the answer down.
//!
//! Here the weights section is mapped and wrapped as a single GPU buffer
//! with no copy, so "loading" is an mmap plus one `newBufferWithBytesNoCopy`.
//! Tensors become offsets into that buffer rather than separate allocations.
//!
//! That only works because Apple Silicon shares memory between CPU and GPU.
//! On a discrete GPU the weights still have to cross PCIe, so the CUDA port
//! keeps the per-tensor upload but drives it from the artifact's tensor
//! table instead of from tensor names.

use crate::device::{Buffer, Device};
use zeru_format::header::Header;
use zeru_format::plan::MemoryPlan;
use zeru_format::tape::{Op, TapeHeader, TensorDesc, TensorId};

/// A mapped artifact, ready to execute.
pub struct Artifact {
    base: *const u8,
    len: usize,
    header: Header,
    plan: MemoryPlan,
    ops: Vec<Op>,
    tensors: Vec<TensorDesc>,
    /// The whole weights section as one GPU buffer. Tensors index into it.
    weights: Buffer,
    weights_off: u64,
}

// SAFETY: the mapping is read-only and the struct hands out only shared
// slices and offsets, so concurrent reads are sound.
unsafe impl Send for Artifact {}
unsafe impl Sync for Artifact {}

impl Artifact {
    /// Map an artifact and bind its weights to the GPU.
    ///
    /// No per-tensor allocation, no parsing, no copying.
    pub fn open(path: &str, d: &Device) -> Result<Self, String> {
        use core::ffi::c_void;

        extern "C" {
            fn open(path: *const i8, flags: i32, ...) -> i32;
            fn close(fd: i32) -> i32;
            fn pread(fd: i32, buf: *mut c_void, n: usize, off: i64) -> isize;
            fn lseek(fd: i32, off: i64, whence: i32) -> i64;
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut c_void;
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        }
        const O_RDONLY: i32 = 0;
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const SEEK_END: i32 = 2;
        // Tell the kernel we will read all of it. Without this the
        // pages fault in one at a time on first touch, during decode,
        // and every fault stalls the GPU mid-step. ollama loads its
        // weights resident up front, which is the same thing by a
        // different route.
        const MADV_WILLNEED: i32 = 3;

        let mut cpath = [0u8; 4096];
        if path.len() >= cpath.len() {
            return Err("path too long".into());
        }
        cpath[..path.len()].copy_from_slice(path.as_bytes());

        // SAFETY: cpath is NUL-terminated by the zeroed array.
        let fd = unsafe { open(cpath.as_ptr() as *const i8, O_RDONLY) };
        if fd < 0 {
            return Err(format!("open {path} failed"));
        }
        // SAFETY: fd is open.
        let file_len = unsafe { lseek(fd, 0, SEEK_END) };
        if file_len <= 0 {
            // SAFETY: fd is open and closed once.
            unsafe { close(fd) };
            return Err("empty or unseekable artifact".into());
        }

        // Read and validate the header before trusting any offset in it.
        let mut hbuf = [0u8; zeru_format::header::HEADER_SIZE];
        // SAFETY: hbuf is HEADER_SIZE bytes and fd is open.
        let n = unsafe {
            pread(
                fd,
                hbuf.as_mut_ptr() as *mut c_void,
                zeru_format::header::HEADER_SIZE,
                0,
            )
        };
        if n != zeru_format::header::HEADER_SIZE as isize {
            // SAFETY: fd is open and closed once.
            unsafe { close(fd) };
            return Err("short header read".into());
        }
        // SAFETY: Header is repr(C) POD and validate() tolerates arbitrary
        // bit patterns, which is why it runs before anything trusts it.
        let header: Header = unsafe { core::ptr::read_unaligned(hbuf.as_ptr() as *const Header) };
        header
            .validate(file_len as u64)
            .map_err(|e| format!("{e:?}"))?;

        // SAFETY: fd is a valid read-only descriptor, file_len > 0.
        let base = unsafe {
            mmap(
                core::ptr::null_mut(),
                file_len as usize,
                PROT_READ,
                MAP_PRIVATE,
                fd,
                0,
            )
        };
        // SAFETY: fd is open and closed once; the mapping outlives it.
        unsafe { close(fd) };
        if base as usize == usize::MAX {
            return Err("mmap failed".into());
        }
        // SAFETY: base/file_len came from the successful mmap above.
        // Advisory only: a failure costs speed, not correctness.
        unsafe {
            madvise(base as *mut c_void, file_len as usize, MADV_WILLNEED);
        }
        let base = base as *const u8;

        let read_at = |off: u64| -> *const u8 {
            // SAFETY: every offset used here was bounds-checked by validate().
            unsafe { base.add(off as usize) }
        };

        // SAFETY: section offsets were validated against the file length.
        let plan: MemoryPlan = unsafe {
            core::ptr::read_unaligned(read_at(header.memory_plan.offset) as *const MemoryPlan)
        };
        // SAFETY: as above.
        let th: TapeHeader =
            unsafe { core::ptr::read_unaligned(read_at(header.tape.offset) as *const TapeHeader) };

        let ops_at = header.tape.offset as usize + core::mem::size_of::<TapeHeader>();
        let mut ops = Vec::with_capacity(th.n_ops as usize);
        for i in 0..th.n_ops as usize {
            // SAFETY: n_ops entries follow the tape header inside the section.
            ops.push(unsafe {
                core::ptr::read_unaligned(
                    base.add(ops_at + i * core::mem::size_of::<Op>()) as *const Op
                )
            });
        }

        let n_tensors = header.tensor_table.len as usize / core::mem::size_of::<TensorDesc>();
        let mut tensors = Vec::with_capacity(n_tensors);
        for i in 0..n_tensors {
            // SAFETY: the table section holds exactly n_tensors descriptors.
            tensors.push(unsafe {
                core::ptr::read_unaligned(
                    read_at(header.tensor_table.offset).add(i * core::mem::size_of::<TensorDesc>())
                        as *const TensorDesc,
                )
            });
        }

        // Every tensor must lie inside the weights section. A descriptor
        // pointing past it would read whatever followed in the file.
        for (i, t) in tensors.iter().enumerate() {
            if t.end() > header.weights.len {
                return Err(format!(
                    "tensor {i} ends at {} but the weights section is {} bytes",
                    t.end(),
                    header.weights.len
                ));
            }
        }

        // The whole weights section as ONE GPU buffer. The mapping is
        // page-aligned because the compiler aligns every section, which is
        // what newBufferWithBytesNoCopy requires.
        // SAFETY: the range lies inside the mapping, is 16 KB aligned by
        // construction, and the mapping outlives the Buffer.
        let weights = unsafe {
            d.buffer_no_copy(
                read_at(header.weights.offset) as *mut c_void,
                header.weights.len as usize,
            )
        }?;

        Ok(Artifact {
            base,
            len: file_len as usize,
            header,
            plan,
            ops,
            tensors,
            weights,
            weights_off: header.weights.offset,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }
    pub fn plan(&self) -> &MemoryPlan {
        &self.plan
    }
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }
    pub fn tensors(&self) -> &[TensorDesc] {
        &self.tensors
    }
    pub fn weights(&self) -> &Buffer {
        &self.weights
    }
    pub fn file_len(&self) -> usize {
        self.len
    }

    pub fn tensor(&self, id: TensorId) -> Option<&TensorDesc> {
        self.tensors.get(id as usize)
    }

    /// A section's bytes, from the mapping.
    ///
    /// The tokenizer travels in the artifact, so text in and text out
    /// need no Python and no checkpoint beside the file.
    pub fn section(&self, s: zeru_format::header::SectionRef) -> &[u8] {
        // SAFETY: open() checked every section lies inside the file.
        unsafe { core::slice::from_raw_parts(self.base.add(s.offset as usize), s.len as usize) }
    }

    /// CPU view of a tensor's bytes, for verification.
    pub fn tensor_bytes(&self, id: TensorId) -> Option<&[u8]> {
        let t = self.tensors.get(id as usize)?;
        let start = self.weights_off + t.data_offset;
        // SAFETY: bounds were checked at open; the mapping outlives &self.
        Some(unsafe {
            core::slice::from_raw_parts(self.base.add(start as usize), t.data_len as usize)
        })
    }
}

impl Drop for Artifact {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        }
        // SAFETY: base/len came from a successful mmap and are unmapped once.
        // The Buffer borrows this memory, so it must already be dropped --
        // field order guarantees that.
        unsafe { munmap(self.base as *mut core::ffi::c_void, self.len) };
    }
}
