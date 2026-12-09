//! Running a compiled `.zeru` artifact on CUDA.
//!
//! The checkpoint path parses 9,527 tensor descriptors and issues a
//! separate upload per tensor. The artifact carries the compiler's answer:
//! a tensor table of byte offsets into one contiguous weights section.
//!
//! The A100 is a discrete GPU, so unlike the Metal backend the weights
//! cannot simply be mapped and addressed in place -- they have to cross
//! PCIe. But they cross ONCE as a single contiguous copy rather than as
//! 9,527 separate uploads, and nothing is parsed or re-laid-out on the way.

use crate::device::{Device, DeviceBuffer};
use crate::driver::*;
use core::ffi::c_void;
use zeru_format::header::Header;
use zeru_format::plan::MemoryPlan;
use zeru_format::tape::{ExpertEntry, Op, TapeHeader, TensorDesc, TensorId};

pub struct Artifact {
    base: *const u8,
    len: usize,
    header: Header,
    plan: MemoryPlan,
    ops: Vec<Op>,
    tensors: Vec<TensorDesc>,
    /// The whole weights section, uploaded once. Tensors index into it.
    weights: DeviceBuffer,
}

// SAFETY: the mapping is read-only and only shared slices and offsets are
// handed out.
unsafe impl Send for Artifact {}
unsafe impl Sync for Artifact {}

impl Artifact {
    pub fn open(path: &str, d: &Device) -> Result<Self, String> {
        extern "C" {
            fn open(path: *const i8, flags: i32, ...) -> i32;
            fn close(fd: i32) -> i32;
            fn pread(fd: i32, buf: *mut c_void, n: usize, off: i64) -> isize;
            fn lseek(fd: i32, off: i64, whence: i32) -> i64;
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32,
                    fd: i32, off: i64) -> *mut c_void;
        }
        const O_RDONLY: i32 = 0;
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const PROT_WRITE: i32 = 2;
        const SEEK_END: i32 = 2;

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
            // SAFETY: fd is open, closed once.
            unsafe { close(fd) };
            return Err("empty or unseekable artifact".into());
        }

        // Validate the header before trusting any offset it contains.
        let mut hbuf = [0u8; zeru_format::header::HEADER_SIZE];
        // SAFETY: hbuf is HEADER_SIZE bytes, fd is open.
        let n = unsafe {
            pread(fd, hbuf.as_mut_ptr() as *mut c_void,
                  zeru_format::header::HEADER_SIZE, 0)
        };
        if n != zeru_format::header::HEADER_SIZE as isize {
            // SAFETY: fd is open, closed once.
            unsafe { close(fd) };
            return Err("short header read".into());
        }
        // SAFETY: Header is repr(C) POD; validate() tolerates arbitrary bits,
        // which is why it runs before anything trusts the contents.
        let header: Header =
            unsafe { core::ptr::read_unaligned(hbuf.as_ptr() as *const Header) };
        header.validate(file_len as u64).map_err(|e| format!("{e:?}"))?;

        // PROT_WRITE, though nothing writes: `cuMemHostRegister` refuses
        // a read-only mapping (measured: error 1 for PROT_READ, 0 for
        // PROT_READ|PROT_WRITE), and page-locking the artifact is what
        // lets a kernel read an absent expert directly instead of the
        // host fetching it. MAP_PRIVATE keeps the file untouched: a
        // write would fault in a private copy rather than reach disk.
        //
        // SAFETY: fd is a valid descriptor and file_len > 0.
        let base = unsafe {
            mmap(core::ptr::null_mut(), file_len as usize,
                 PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0)
        };
        // SAFETY: fd is open and closed once; the mapping outlives it.
        unsafe { close(fd) };
        if base as usize == usize::MAX {
            return Err("mmap failed".into());
        }
        let base = base as *const u8;
        let at = |off: u64| -> *const u8 {
            // SAFETY: offsets were bounds-checked by validate().
            unsafe { base.add(off as usize) }
        };

        // SAFETY: validated section offsets, repr(C) POD types.
        let plan: MemoryPlan = unsafe {
            core::ptr::read_unaligned(at(header.memory_plan.offset) as *const MemoryPlan)
        };
        // SAFETY: as above.
        let th: TapeHeader = unsafe {
            core::ptr::read_unaligned(at(header.tape.offset) as *const TapeHeader)
        };

        let ops_at = header.tape.offset as usize + core::mem::size_of::<TapeHeader>();
        let mut ops = Vec::with_capacity(th.n_ops as usize);
        for i in 0..th.n_ops as usize {
            // SAFETY: n_ops entries follow the tape header in the section.
            ops.push(unsafe {
                core::ptr::read_unaligned(
                    base.add(ops_at + i * core::mem::size_of::<Op>()) as *const Op)
            });
        }

        let n_tensors =
            header.tensor_table.len as usize / core::mem::size_of::<TensorDesc>();
        let mut tensors = Vec::with_capacity(n_tensors);
        for i in 0..n_tensors {
            // SAFETY: the table holds exactly n_tensors descriptors.
            tensors.push(unsafe {
                core::ptr::read_unaligned(
                    at(header.tensor_table.offset)
                        .add(i * core::mem::size_of::<TensorDesc>()) as *const TensorDesc)
            });
        }

        // A descriptor pointing past the weights section would read
        // whatever followed it in the file.
        for (i, t) in tensors.iter().enumerate() {
            if t.end() > header.weights.len {
                return Err(format!(
                    "tensor {i} ends at {} but the weights section is {} bytes",
                    t.end(), header.weights.len));
            }
        }

        // A holder process may already have these weights in VRAM.
        // Mapping its allocation was measured at 0.23 ms for 2.15 GB
        // against ~950 ms to upload 17.17 GB, so the cost disappears
        // rather than shrinking.
        //
        // Opt-in and best-effort: no holder, or one serving a different
        // artifact, falls through to the upload below. That keeps the
        // daemon an optimisation rather than a dependency.
        let wlen = header.weights.len as usize;
        if std::env::var("ZERU_WEIGHTD").is_ok() {
            if let Some((h, len)) = crate::ipc::request(path, d.ordinal()) {
                if len != wlen {
                    eprintln!("  weight holder: {len} bytes, artifact wants {wlen}; uploading");
                } else {
                    // SAFETY: the handle came from a holder on this
                    // device, and the caller is expected to outlive
                    // neither it nor the mapping.
                    match unsafe { d.open_ipc(h, len) } {
                        Ok(weights) => {
                            return Ok(Artifact {
                                base, len: file_len as usize, header, plan, ops,
                                tensors, weights,
                            });
                        }
                        Err(e) => eprintln!("  weight holder: {e}; uploading"),
                    }
                }
            }
        }

        // One contiguous upload, not 9,527. The bytes are already in the
        // layout the kernels want, so this is a straight copy.
        let weights = d.alloc(wlen)?;
        // SAFETY: the source range lies inside the mapping and the
        // destination holds exactly wlen bytes.
        unsafe {
            check(cuMemcpyHtoD_v2(weights.ptr,
                                  at(header.weights.offset) as *const c_void, wlen),
                  "upload weights")?;
        }

        Ok(Artifact {
            base, len: file_len as usize, header, plan, ops, tensors, weights,
        })
    }

    pub fn header(&self) -> &Header { &self.header }
    pub fn plan(&self) -> &MemoryPlan { &self.plan }
    pub fn ops(&self) -> &[Op] { &self.ops }
    pub fn tensors(&self) -> &[TensorDesc] { &self.tensors }
    pub fn weights(&self) -> &DeviceBuffer { &self.weights }
    pub fn weights_mut(&mut self) -> &mut DeviceBuffer { &mut self.weights }
    pub fn file_len(&self) -> usize { self.len }

    /// A section's bytes, from the mapping.
    pub fn section(&self, s: zeru_format::header::SectionRef) -> &[u8] {
        // SAFETY: validate() checked every section lies inside the file.
        unsafe {
            core::slice::from_raw_parts(
                self.base.add(s.offset as usize), s.len as usize)
        }
    }

    /// The mapped weights section on the host.
    ///
    /// Streaming gathers an expert's nine slices from here into pinned
    /// staging before a single DMA. The mapping is read-only and lives as
    /// long as the artifact, so handing out a slice is sound.
    pub fn weights_host(&self) -> &[u8] {
        // SAFETY: the mapping covers [base, base+len) and the weights
        // section was validated to lie inside it when the header was
        // parsed.
        unsafe {
            core::slice::from_raw_parts(
                self.base.add(self.header.weights.offset as usize),
                self.header.weights.len as usize,
            )
        }
    }

    /// The per-expert byte ranges, empty when the artifact predates
    /// indexing or the model is dense.
    pub fn expert_index(&self) -> Vec<ExpertEntry> {
        let sec = self.header.expert_index;
        if sec.len == 0 {
            return Vec::new();
        }
        let esz = core::mem::size_of::<ExpertEntry>();
        let n = sec.len as usize / esz;
        (0..n)
            .map(|i| {
                // SAFETY: the section lies inside the mapping and holds
                // exactly n repr(C) ExpertEntry values.
                unsafe {
                    core::ptr::read_unaligned(
                        self.base.add(sec.offset as usize + i * esz) as *const ExpertEntry,
                    )
                }
            })
            .collect()
    }

    pub fn tensor(&self, id: TensorId) -> Option<&TensorDesc> {
        self.tensors.get(id as usize)
    }
}

impl Drop for Artifact {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        // SAFETY: base/len came from a successful mmap, unmapped once.
        unsafe { munmap(self.base as *mut c_void, self.len) };
    }
}
