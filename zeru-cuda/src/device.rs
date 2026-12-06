//! Typed CUDA wrappers. Mirrors `zeru_metal::device` so the two backends
//! can be compared directly and the shared code above them stays identical.

use crate::driver::*;
use core::ffi::{c_char, c_void};

pub struct Device {
    ctx: CUcontext,
    dev: CUdevice,
}

impl Device {
    /// Open a device by ordinal.
    pub fn new(ordinal: i32) -> Result<Self, String> {
        // SAFETY: cuInit is idempotent and required before any other call.
        unsafe { check(cuInit(0), "cuInit")? };

        let mut count = 0;
        // SAFETY: count is a valid out-param.
        unsafe { check(cuDeviceGetCount(&mut count), "cuDeviceGetCount")? };
        if ordinal >= count {
            return Err(format!("device {ordinal} requested, only {count} present"));
        }

        let mut dev: CUdevice = 0;
        // SAFETY: dev is a valid out-param, ordinal is in range.
        unsafe { check(cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")? };

        let mut ctx: CUcontext = core::ptr::null_mut();
        // SAFETY: dev is valid; flags 0 is the default scheduling mode.
        unsafe { check(cuCtxCreate_v2(&mut ctx, 0, dev), "cuCtxCreate")? };

        Ok(Device { ctx, dev })
    }

    pub fn name(&self) -> String {
        let mut buf = [0i8; 256];
        // SAFETY: buf is 256 bytes and dev is valid.
        unsafe {
            if cuDeviceGetName(buf.as_mut_ptr() as *mut c_char, 256, self.dev) != CUDA_SUCCESS {
                return String::new();
            }
            let mut len = 0;
            while len < 256 && buf[len] != 0 {
                len += 1;
            }
            String::from_utf8_lossy(core::slice::from_raw_parts(buf.as_ptr() as *const u8, len))
                .into_owned()
        }
    }

    pub fn attr(&self, a: i32) -> i32 {
        let mut v = 0;
        // SAFETY: v is a valid out-param, dev is valid.
        unsafe { cuDeviceGetAttribute(&mut v, a, self.dev) };
        v
    }

    pub fn total_memory(&self) -> usize {
        let mut b = 0;
        // SAFETY: b is a valid out-param.
        unsafe { cuDeviceTotalMem_v2(&mut b, self.dev) };
        b
    }

    pub fn sm_count(&self) -> i32 { self.attr(ATTR_MULTIPROCESSOR_COUNT) }
    pub fn warp_size(&self) -> i32 { self.attr(ATTR_WARP_SIZE) }
    pub fn max_threads_per_block(&self) -> i32 { self.attr(ATTR_MAX_THREADS_PER_BLOCK) }
    pub fn max_shared_per_block(&self) -> i32 { self.attr(ATTR_MAX_SHARED_MEMORY_PER_BLOCK) }

    pub fn compute_capability(&self) -> (i32, i32) {
        (self.attr(ATTR_COMPUTE_CAPABILITY_MAJOR),
         self.attr(ATTR_COMPUTE_CAPABILITY_MINOR))
    }

    /// Theoretical peak memory bandwidth in GB/s, from clock and bus width.
    ///
    /// Reported for context only. The roofline that matters is what a
    /// streaming kernel actually achieves, which is always lower -- on the
    /// Metal side the measured figure was 130 GB/s against a higher spec.
    pub fn peak_bandwidth_gbps(&self) -> f64 {
        let clock_khz = self.attr(ATTR_MEMORY_CLOCK_RATE) as f64;
        let bus_bits = self.attr(ATTR_GLOBAL_MEMORY_BUS_WIDTH) as f64;
        clock_khz * 1e3 * bus_bits / 8.0 * 2.0 / 1e9
    }

    /// Load a module from PTX or cubin bytes.
    pub fn load_module(&self, image: &[u8]) -> Result<Module, String> {
        // cuModuleLoadData expects NUL-terminated PTX text.
        let mut owned = image.to_vec();
        if owned.last() != Some(&0) {
            owned.push(0);
        }
        let mut m: CUmodule = core::ptr::null_mut();
        // SAFETY: owned is NUL-terminated and outlives the call; CUDA copies
        // what it needs during load.
        unsafe { check(cuModuleLoadData(&mut m, owned.as_ptr() as *const c_void),
                       "cuModuleLoadData")? };
        Ok(Module { raw: m })
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuffer, String> {
        if bytes == 0 {
            return Err("zero-length allocation".into());
        }
        let mut p: CUdeviceptr = 0;
        // SAFETY: p is a valid out-param, bytes > 0.
        unsafe { check(cuMemAlloc_v2(&mut p, bytes), "cuMemAlloc")? };
        Ok(DeviceBuffer { ptr: p, len: bytes })
    }

    /// Allocate and upload.
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<DeviceBuffer, String> {
        let bytes = core::mem::size_of_val(data);
        let buf = self.alloc(bytes)?;
        // SAFETY: buf holds exactly `bytes`; data is valid for that many.
        unsafe {
            check(cuMemcpyHtoD_v2(buf.ptr, data.as_ptr() as *const c_void, bytes),
                  "cuMemcpyHtoD")?;
        }
        Ok(buf)
    }

    /// Create a stream for graph capture.
    pub fn stream(&self) -> Result<Stream, String> {
        let mut s: CUstream = core::ptr::null_mut();
        // SAFETY: s is a valid out-param; flags 0 is the default stream type.
        unsafe { check(cuStreamCreate(&mut s, 0), "cuStreamCreate")? };
        Ok(Stream { raw: s })
    }

    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: context is current.
        unsafe { check(cuCtxSynchronize(), "cuCtxSynchronize") }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: ctx was created by us and is destroyed once.
        unsafe { cuCtxDestroy_v2(self.ctx) };
    }
}

/// A stream, used for capturing a sequence of launches into a graph.
pub struct Stream { pub(crate) raw: CUstream }

impl Stream {
    /// Begin recording launches instead of executing them.
    pub fn begin_capture(&self) -> Result<(), String> {
        // SAFETY: raw is a valid stream; relaxed mode suits single-threaded
        // capture and avoids serialising against unrelated streams.
        unsafe {
            check(cuStreamBeginCapture_v2(self.raw, CAPTURE_MODE_RELAXED),
                  "cuStreamBeginCapture")
        }
    }

    /// Finish recording and build an executable graph.
    ///
    /// The returned `Graph` replays every captured launch with one call, so
    /// per-launch overhead is paid once at build time rather than per token.
    /// Buffer addresses and kernel arguments are baked in at capture, so the
    /// graph is only valid while those buffers live and only correct if the
    /// values they hold are updated in place.
    pub fn end_capture(&self) -> Result<Graph, String> {
        let mut g: CUgraph = core::ptr::null_mut();
        // SAFETY: g is a valid out-param and capture is active.
        unsafe { check(cuStreamEndCapture(self.raw, &mut g), "cuStreamEndCapture")? };
        let mut e: CUgraphExec = core::ptr::null_mut();
        // SAFETY: g is a freshly captured graph.
        unsafe {
            check(cuGraphInstantiateWithFlags(&mut e, g, 0), "cuGraphInstantiate")?;
            cuGraphDestroy(g);
        }
        Ok(Graph { exec: e, stream: self.raw })
    }

    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: raw is a valid stream.
        unsafe { check(cuStreamSynchronize(self.raw), "cuStreamSynchronize") }
    }

    /// Raw handle, for launching into this stream during capture.
    pub fn raw(&self) -> CUstream { self.raw }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: created by us, destroyed once.
        unsafe { cuStreamDestroy_v2(self.raw) };
    }
}

/// An instantiated graph: one launch replays the whole captured sequence.
pub struct Graph { exec: CUgraphExec, stream: CUstream }

impl Graph {
    pub fn launch(&self) -> Result<(), String> {
        // SAFETY: exec and stream are both valid for the graph's lifetime.
        unsafe { check(cuGraphLaunch(self.exec, self.stream), "cuGraphLaunch") }
    }

    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: stream is valid.
        unsafe { check(cuStreamSynchronize(self.stream), "cuStreamSynchronize") }
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: exec was instantiated by us and destroyed once.
        unsafe { cuGraphExecDestroy(self.exec) };
    }
}

pub struct Module { raw: CUmodule }

impl Module {
    pub fn function(&self, name: &str) -> Result<Function, String> {
        let mut cname = [0u8; 256];
        if name.len() >= 256 {
            return Err("function name too long".into());
        }
        cname[..name.len()].copy_from_slice(name.as_bytes());
        let mut f: CUfunction = core::ptr::null_mut();
        // SAFETY: cname is NUL-terminated by the zeroed array.
        unsafe {
            check(cuModuleGetFunction(&mut f, self.raw, cname.as_ptr() as *const c_char),
                  &format!("cuModuleGetFunction({name})"))?;
        }
        Ok(Function { raw: f })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: module was loaded by us and unloaded once.
        unsafe { cuModuleUnload(self.raw) };
    }
}

pub struct Function { raw: CUfunction }

impl Function {
    /// Raise the dynamic shared-memory cap for this kernel.
    ///
    /// Blocks default to 48 KB of shared memory; A100 allows up to 164 KB
    /// but only after opting in per-function. Relevant because the Metal
    /// port's attention kernel was limited by exactly this resource.
    pub fn set_max_dynamic_shared(&self, bytes: i32) -> Result<(), String> {
        // SAFETY: raw is a valid function handle.
        unsafe {
            check(cuFuncSetAttribute(self.raw, FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes),
                  "cuFuncSetAttribute(max dynamic shared)")
        }
    }

    /// Launch. `args` holds pointers to each argument value.
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list in count, order and
    /// type, and every pointer must stay valid for the duration of the call.
    pub unsafe fn launch(
        &self, grid: (u32, u32, u32), block: (u32, u32, u32),
        shared: u32, args: &mut [*mut c_void],
    ) -> Result<(), String> {
        // SAFETY: caller guarantees args matches the kernel signature.
        unsafe { self.launch_on(core::ptr::null_mut(), grid, block, shared, args) }
    }

    /// Launch into a specific stream. Required for graph capture: launches
    /// on the null stream are not captured.
    ///
    /// # Safety
    /// As `launch`, and `stream` must be a valid stream handle.
    pub unsafe fn launch_on(
        &self, stream: CUstream, grid: (u32, u32, u32), block: (u32, u32, u32),
        shared: u32, args: &mut [*mut c_void],
    ) -> Result<(), String> {
        // SAFETY: caller guarantees args matches the kernel signature and
        // that stream is valid.
        unsafe {
            check(cuLaunchKernel(
                self.raw, grid.0, grid.1, grid.2, block.0, block.1, block.2,
                shared, stream, args.as_mut_ptr(), core::ptr::null_mut(),
            ), "cuLaunchKernel")
        }
    }
}

pub struct DeviceBuffer { pub ptr: CUdeviceptr, len: usize }

impl DeviceBuffer {
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Pointer-to-pointer, for passing as a kernel argument.
    pub fn as_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut CUdeviceptr as *mut c_void
    }

    /// As `as_arg` but through a shared reference.
    ///
    /// cuLaunchKernel reads the pointed-to value and does not write it, so
    /// a shared borrow is sound. This exists because the artifact's weights
    /// buffer is bound by nearly every launch and taking it mutably each
    /// time would conflict with reading the tensor table alongside it.
    pub fn ptr_arg(&self) -> *mut c_void {
        &self.ptr as *const CUdeviceptr as *mut c_void
    }

    pub fn download<T: Copy + Default>(&self, n: usize) -> Result<Vec<T>, String> {
        let want = n * core::mem::size_of::<T>();
        if want > self.len {
            return Err(format!("download of {want} bytes from a {} byte buffer", self.len));
        }
        let mut out = vec![T::default(); n];
        // SAFETY: out holds n T, the source range is within the allocation.
        unsafe {
            check(cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, self.ptr, want),
                  "cuMemcpyDtoH")?;
        }
        Ok(out)
    }

    pub fn zero(&self) -> Result<(), String> {
        // SAFETY: the range is exactly this allocation.
        unsafe { check(cuMemsetD8_v2(self.ptr, 0, self.len), "cuMemsetD8") }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: ptr came from cuMemAlloc and is freed once.
        unsafe { cuMemFree_v2(self.ptr) };
    }
}

/// GPU-side timing, the CUDA equivalent of MTLCommandBuffer::gpu_time.
pub struct Timer { start: *mut c_void, end: *mut c_void }

impl Timer {
    pub fn new() -> Result<Self, String> {
        let (mut s, mut e) = (core::ptr::null_mut(), core::ptr::null_mut());
        // SAFETY: both are valid out-params.
        unsafe {
            check(cuEventCreate(&mut s, 0), "cuEventCreate")?;
            check(cuEventCreate(&mut e, 0), "cuEventCreate")?;
        }
        Ok(Timer { start: s, end: e })
    }

    pub fn tic(&self) {
        // SAFETY: event is valid; null stream is the default stream.
        unsafe { cuEventRecord(self.start, core::ptr::null_mut()) };
    }

    /// Stop and return elapsed seconds.
    pub fn toc(&self) -> f64 {
        // SAFETY: events are valid and the start event was recorded.
        unsafe {
            cuEventRecord(self.end, core::ptr::null_mut());
            cuEventSynchronize(self.end);
            let mut ms = 0.0f32;
            cuEventElapsedTime(&mut ms, self.start, self.end);
            ms as f64 / 1000.0
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        // SAFETY: both events were created by us and destroyed once.
        unsafe {
            cuEventDestroy_v2(self.start);
            cuEventDestroy_v2(self.end);
        }
    }
}
