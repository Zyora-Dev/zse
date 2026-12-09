//! cuBLAS, loaded at run time and optional.
//!
//! Dequantising a layer's weights once into f16 and handing them to
//! cuBLAS measured 8.78x our own kernel at batch 32 and 17.37x at batch
//! 64 on a Mistral-7B FFN. Our cost doubles from batch 32 to 64; that
//! path does not move, because the unpack is per layer per step and
//! flat in batch where ours is linear.
//!
//! It is loaded with dlopen rather than linked, and that is deliberate.
//! `libcuda` ships with the NVIDIA driver, so anything that binds it
//! runs wherever a GPU works; `libcublas` is a separate package from
//! the CUDA toolkit. Linking it would mean ZSE no longer runs on a bare
//! driver install, which is the thing "no dependencies" actually buys.
//!
//! So: present means the fast path, absent means the existing kernel,
//! and the binary is identical either way. Three symbols, no build
//! change, nothing to install for anyone who does not want it.

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::OnceLock;

pub type Handle = *mut c_void;

// dlopen/dlsym from libc, which is linked anyway.
extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, sym: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

/// Column-major, and no transpose / transpose respectively. cuBLAS is
/// Fortran-ordered, so a row-major `A * B` is issued as `B^T * A^T`.
pub const OP_N: c_int = 0;
pub const OP_T: c_int = 1;

type FnCreate = unsafe extern "C" fn(*mut Handle) -> c_int;
type FnDestroy = unsafe extern "C" fn(Handle) -> c_int;
type FnHgemm = unsafe extern "C" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const u16,
    *const u16,
    c_int,
    *const u16,
    c_int,
    *const u16,
    *mut u16,
    c_int,
) -> c_int;
type FnSetStream = unsafe extern "C" fn(Handle, *mut c_void) -> c_int;

struct Lib {
    create: FnCreate,
    destroy: FnDestroy,
    hgemm: FnHgemm,
    set_stream: FnSetStream,
}

// SAFETY: these are plain function pointers into a library that stays
// loaded for the process's lifetime; dlopen is never paired with
// dlclose here.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

static LIB: OnceLock<Option<Lib>> = OnceLock::new();

fn load() -> &'static Option<Lib> {
    LIB.get_or_init(|| {
        // Version-suffixed first: the unsuffixed .so only exists where
        // the -dev package is installed, which a serving box often
        // lacks even when the runtime library is there.
        for name in ["libcublas.so.12", "libcublas.so.11", "libcublas.so"] {
            let c = CString::new(name).ok()?;
            // SAFETY: a valid NUL-terminated path and a valid mode.
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            if h.is_null() {
                continue;
            }
            let sym = |s: &str| -> *mut c_void {
                let n = CString::new(s).expect("static symbol name");
                // SAFETY: handle came from a successful dlopen.
                unsafe { dlsym(h, n.as_ptr()) }
            };
            let (c1, c2, c3, c4) = (
                sym("cublasCreate_v2"),
                sym("cublasDestroy_v2"),
                sym("cublasHgemm"),
                sym("cublasSetStream_v2"),
            );
            if c1.is_null() || c2.is_null() || c3.is_null() || c4.is_null() {
                // A library that opened but is missing a symbol is a
                // version mismatch, not an absence. Keep looking rather
                // than calling through a null pointer.
                continue;
            }
            // SAFETY: each symbol resolved and has the signature below,
            // which is stable across cuBLAS 11 and 12.
            return Some(unsafe {
                Lib {
                    create: std::mem::transmute::<*mut c_void, FnCreate>(c1),
                    destroy: std::mem::transmute::<*mut c_void, FnDestroy>(c2),
                    hgemm: std::mem::transmute::<*mut c_void, FnHgemm>(c3),
                    set_stream: std::mem::transmute::<*mut c_void, FnSetStream>(c4),
                }
            });
        }
        None
    })
}

/// Is cuBLAS usable in this process?
///
/// False is not an error: the caller runs its own kernel instead, and
/// the only difference a user sees is throughput at width.
pub fn available() -> bool {
    load().is_some()
}

/// A cuBLAS handle, closed on drop.
pub struct Cublas {
    h: Handle,
}

impl Cublas {
    /// `None` when the library is absent or the handle will not open.
    pub fn new() -> Option<Cublas> {
        let lib = load().as_ref()?;
        let mut h: Handle = std::ptr::null_mut();
        // SAFETY: `h` is a valid out-pointer for the duration of the call.
        if unsafe { (lib.create)(&mut h) } != 0 || h.is_null() {
            return None;
        }
        Some(Cublas { h })
    }

    /// Issue the GEMM on `stream` rather than the default stream, so it
    /// orders with the rest of the decode step and can be captured in a
    /// graph.
    pub fn set_stream(&self, stream: *mut c_void) -> bool {
        let Some(lib) = load().as_ref() else {
            return false;
        };
        // SAFETY: a live handle and a stream owned by the caller.
        unsafe { (lib.set_stream)(self.h, stream) == 0 }
    }

    /// `out[n, m] = a[m, k] * b[n, k]^T`, all f16, row-major.
    ///
    /// Named for how the engine uses it: `a` is a weight matrix with
    /// `m` rows of `k`, `b` is `n` activation rows of `k`, and the
    /// result is `n` rows of `m`. cuBLAS is column-major, so the
    /// operands are swapped and `a` is transposed, which is why the
    /// leading dimensions are both `k`.
    ///
    /// # Safety
    /// Every pointer must be device memory in the current context, with
    /// at least `m*k`, `n*k` and `n*m` f16 elements respectively.
    pub unsafe fn hgemm_rowmajor(
        &self,
        a: *const u16,
        b: *const u16,
        out: *mut u16,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        let Some(lib) = load().as_ref() else {
            return false;
        };
        // 1.0 and 0.0 as f16 bit patterns. Passed by pointer because
        // cuBLAS reads scalars from host memory by default.
        let alpha: u16 = 0x3C00;
        let beta: u16 = 0x0000;
        (lib.hgemm)(
            self.h,
            OP_T,
            OP_N,
            m as c_int,
            n as c_int,
            k as c_int,
            &alpha,
            a,
            k as c_int,
            b,
            k as c_int,
            &beta,
            out,
            m as c_int,
        ) == 0
    }
}

impl Drop for Cublas {
    fn drop(&mut self) {
        if let Some(lib) = load().as_ref() {
            // SAFETY: the handle came from `create` and is dropped once.
            unsafe {
                (lib.destroy)(self.h);
            }
        }
    }
}
