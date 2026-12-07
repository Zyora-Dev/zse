//! CUDA driver API bindings, written by hand.
//!
//! The same decision as the Metal backend: the project owns its stack, and
//! the surface actually needed is about fifteen entry points. Using the
//! driver API rather than the runtime API means PTX is loaded at runtime,
//! which mirrors how MSL is compiled on the Metal side and keeps the
//! artifact format's "ship source or PTX, cache the binary" plan workable.

use core::ffi::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;

/// Device attributes we query. Values from cuda.h.
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const ATTR_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const ATTR_WARP_SIZE: c_int = 10;
pub const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const ATTR_MEMORY_CLOCK_RATE: c_int = 36;
pub const ATTR_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
/// Opt-in shared memory above the default 48 KB cap. A100 allows 164 KB.
pub const FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

#[link(name = "cuda")]
extern "C" {
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
    pub fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
    /// Free and total device memory for the current context. Planning
    /// needs free, not total: another process may already hold most of
    /// the card, and a holder process holds the weights themselves.
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    pub fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    pub fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    pub fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSynchronize() -> CUresult;
    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(module: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    pub fn cuFuncSetAttribute(f: CUfunction, attrib: c_int, value: c_int) -> CUresult;
    pub fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    pub fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult;
    pub fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult;

    // --- async host-to-device, for streaming weights ---
    //
    // `cuMemcpyHtoDAsync` only overlaps with compute when the host buffer
    // is page-locked. From an ordinary `Vec<u8>` the driver cannot DMA
    // directly: it stages through an internal pinned buffer and the copy
    // serialises against the null stream, which silently halves the
    // bandwidth and removes the overlap this whole path exists for.
    //
    // So the staging buffers are allocated with `cuMemHostAlloc` once at
    // startup and reused, rather than per transfer -- pinning is a slow
    // syscall that also constrains the OS's paging.
    pub fn cuMemHostAlloc(pp: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;

    // --- IPC: share a device allocation between processes ---
    //
    // Uploading Qwen3's 17.17 GB costs ~950 ms on every start. A holder
    // process keeps the weights in VRAM and hands out a 64-byte handle;
    // mapping it was measured at 0.23 ms for 2.15 GB, so the upload
    // disappears rather than shrinking.
    //
    // The handle is opaque and process-independent, which is why it can
    // travel over a unix socket.
    pub fn cuIpcGetMemHandle(handle: *mut CUipcMemHandle, dptr: CUdeviceptr) -> CUresult;
    pub fn cuIpcOpenMemHandle_v2(
        dptr: *mut CUdeviceptr, handle: CUipcMemHandle, flags: c_uint) -> CUresult;
    pub fn cuIpcCloseMemHandle(dptr: CUdeviceptr) -> CUresult;
    /// Device address for a DEVICEMAP host allocation, so a kernel can
    /// read host memory directly over PCIe.
    pub fn cuMemHostGetDevicePointer_v2(
        dptr: *mut CUdeviceptr, p: *mut c_void, flags: c_uint) -> CUresult;
    /// Page-lock an existing mapping in place, which is how a 17 GB
    /// artifact becomes device-readable without copying it.
    pub fn cuMemHostRegister_v2(p: *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    pub fn cuMemHostUnregister(p: *mut c_void) -> CUresult;
    pub fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    pub fn cuMemcpyDtoHAsync_v2(
        dst: *mut c_void, src: CUdeviceptr, n: usize, stream: CUstream) -> CUresult;
    pub fn cuMemcpyHtoDAsync_v2(
        dst: CUdeviceptr, src: *const c_void, n: usize, stream: CUstream) -> CUresult;
    /// Make `stream` wait on `ev` without blocking the calling thread.
    /// This is how a copy on the transfer stream gates a kernel on the
    /// compute stream; `cuCtxSynchronize` would stall everything.
    pub fn cuStreamWaitEvent(stream: CUstream, ev: *mut c_void, flags: c_uint) -> CUresult;
    pub fn cuMemsetD8_v2(dst: CUdeviceptr, value: u8, n: usize) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        gx: c_uint, gy: c_uint, gz: c_uint,
        bx: c_uint, by: c_uint, bz: c_uint,
        shared: c_uint, stream: CUstream,
        params: *mut *mut c_void, extra: *mut *mut c_void,
    ) -> CUresult;
    pub fn cuGetErrorString(err: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuEventCreate(ev: *mut *mut c_void, flags: c_uint) -> CUresult;
    pub fn cuEventDestroy_v2(ev: *mut c_void) -> CUresult;
    pub fn cuEventRecord(ev: *mut c_void, stream: CUstream) -> CUresult;
    pub fn cuEventSynchronize(ev: *mut c_void) -> CUresult;
    pub fn cuEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> CUresult;

    // --- streams and graphs ---
    //
    // A decode step issues ~290 kernel launches at roughly 10us each, which
    // is ~2.9 ms of the ~7 ms a token takes. CUDA graphs capture that whole
    // sequence once and replay it as a single launch.
    //
    // This is exactly the optimisation the Metal backend could NOT do:
    // MTLCommandBuffer refuses a second commit ("commit an already
    // committed command buffer"). CUDA has no such restriction.
    pub fn cuStreamCreate(stream: *mut CUstream, flags: c_uint) -> CUresult;
    pub fn cuStreamDestroy_v2(stream: CUstream) -> CUresult;
    pub fn cuStreamSynchronize(stream: CUstream) -> CUresult;
    pub fn cuStreamBeginCapture_v2(stream: CUstream, mode: c_int) -> CUresult;
    pub fn cuStreamEndCapture(stream: CUstream, graph: *mut CUgraph) -> CUresult;
    pub fn cuGraphInstantiateWithFlags(
        exec: *mut CUgraphExec, graph: CUgraph, flags: u64) -> CUresult;
    pub fn cuGraphLaunch(exec: CUgraphExec, stream: CUstream) -> CUresult;
    pub fn cuGraphDestroy(graph: CUgraph) -> CUresult;
    pub fn cuGraphExecDestroy(exec: CUgraphExec) -> CUresult;
}

/// Opaque, process-independent handle to a device allocation.
/// 64 bytes in the driver ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUipcMemHandle(pub [u8; 64]);

impl Default for CUipcMemHandle {
    fn default() -> Self {
        CUipcMemHandle([0u8; 64])
    }
}

pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

/// Capture mode. Global would serialise against other threads' streams;
/// Relaxed is correct here because the capture is single-threaded.
pub const CAPTURE_MODE_RELAXED: c_int = 2;

/// Turn a CUresult into a readable error.
pub fn check(r: CUresult, what: &str) -> Result<(), String> {
    if r == CUDA_SUCCESS {
        return Ok(());
    }
    let mut p: *const c_char = core::ptr::null();
    // SAFETY: cuGetErrorString writes a pointer to a static string.
    unsafe { cuGetErrorString(r, &mut p) };
    let msg = if p.is_null() {
        format!("code {r}")
    } else {
        // SAFETY: p points to a NUL-terminated static string owned by CUDA.
        unsafe {
            let mut len = 0;
            while *p.add(len) != 0 {
                len += 1;
            }
            String::from_utf8_lossy(core::slice::from_raw_parts(p as *const u8, len))
                .into_owned()
        }
    };
    Err(format!("{what}: {msg}"))
}
