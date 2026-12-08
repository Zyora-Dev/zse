//! Typed CUDA wrappers. Mirrors `zeru_metal::device` so the two backends
//! can be compared directly and the shared code above them stays identical.

use crate::driver::*;
use core::ffi::{c_char, c_void};

pub struct Device {
    ctx: CUcontext,
    dev: CUdevice,
    /// The ordinal this device was opened with. IPC handles are
    /// device-local, so a client must ask the holder serving its GPU.
    ordinal: i32,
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

        Ok(Device { ctx, dev, ordinal })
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
        Ok(DeviceBuffer { ptr: p, len: bytes, ipc: false })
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

    /// Allocate page-locked host memory.
    ///
    /// Only a pinned buffer can be the source of a DMA that overlaps
    /// compute. From pageable memory the driver stages through its own
    /// internal pinned buffer and the copy serialises against the null
    /// stream -- which is the difference between streaming experts in the
    /// prefetch window and stalling the decode on every miss.
    ///
    /// Pinning is slow and constrains the OS's paging, so these are
    /// allocated once and reused rather than per transfer.
    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuffer, String> {
        if bytes == 0 {
            return Err("zero-length pinned allocation".into());
        }
        let mut p: *mut c_void = core::ptr::null_mut();
        // SAFETY: p is a valid out-param, bytes > 0. Flag 0 is a plain
        // page-locked allocation with no mapping or write-combining.
        unsafe { check(cuMemHostAlloc(&mut p, bytes, 0), "cuMemHostAlloc")? };
        Ok(PinnedBuffer { ptr: p, len: bytes })
    }

    /// Free and total device memory, in bytes.
    ///
    /// Free is what a plan must respect: another process may hold the
    /// card, and with a weight holder running the weights are already
    /// resident and must not be counted twice.
    pub fn memory_info(&self) -> (u64, u64) {
        let (mut f, mut t) = (0usize, 0usize);
        // SAFETY: both are valid out-params and a context is current.
        unsafe { cuMemGetInfo_v2(&mut f, &mut t) };
        (f as u64, t as u64)
    }

    /// How many CUDA devices are present.
    pub fn count() -> i32 {
        // SAFETY: cuInit is idempotent; count is a valid out-param.
        unsafe {
            if cuInit(0) != 0 {
                return 0;
            }
            let mut n = 0;
            if cuDeviceGetCount(&mut n) != 0 {
                return 0;
            }
            n
        }
    }

    /// Which device this context is on. IPC handles are device-local,
    /// so a client must ask the holder serving its own GPU.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// A shareable handle to this allocation.
    ///
    /// The receiving process maps it with [`Device::open_ipc`] in
    /// microseconds instead of re-uploading. The handle is only valid
    /// while this process keeps the allocation alive.
    pub fn ipc_handle(&self, b: &DeviceBuffer) -> Result<CUipcMemHandle, String> {
        let mut h = CUipcMemHandle::default();
        // SAFETY: h is a valid out-param and b.ptr is a live allocation
        // from cuMemAlloc, which is what IPC handles are defined over.
        unsafe { check(cuIpcGetMemHandle(&mut h, b.ptr), "cuIpcGetMemHandle")? };
        Ok(h)
    }

    /// Map an allocation shared by another process.
    ///
    /// Measured at 0.23 ms for 2.15 GB, against ~950 ms to upload
    /// Qwen3's 17.17 GB. The mapping is only valid while the holder
    /// keeps its allocation alive; `len` is what the holder reported and
    /// is recorded so bounds checks still work.
    ///
    /// # Safety
    /// `h` must come from a live holder on the same device, and the
    /// caller must not outlive it.
    pub unsafe fn open_ipc(&self, h: CUipcMemHandle, len: usize) -> Result<DeviceBuffer, String> {
        let mut p: CUdeviceptr = 0;
        // Flag 1 is CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS, the only
        // defined value.
        check(cuIpcOpenMemHandle_v2(&mut p, h, 1), "cuIpcOpenMemHandle")?;
        Ok(DeviceBuffer { ptr: p, len, ipc: true })
    }

    /// Page-lock an existing mapping and get its device address.
    ///
    /// The artifact is already mmapped; registering it makes every byte
    /// readable by a kernel over PCIe at 26.71 GB/s -- measured equal to
    /// the DMA rate, so a kernel-side read costs no bandwidth against a
    /// staged copy. What it saves is the host round trip: an absent
    /// expert is read where it is needed instead of being fetched, so
    /// there is nothing to ask the host and nothing to wait for.
    ///
    /// # Safety
    /// The mapping must stay valid and unmodified until
    /// [`Device::unregister_host`] is called or the process exits.
    pub unsafe fn register_host(&self, p: *const u8, bytes: usize) -> Result<CUdeviceptr, String> {
        // Flag 2 is CU_MEMHOSTREGISTER_DEVICEMAP.
        check(
            cuMemHostRegister_v2(p as *mut c_void, bytes, 2),
            "cuMemHostRegister",
        )?;
        let mut dp: CUdeviceptr = 0;
        check(
            cuMemHostGetDevicePointer_v2(&mut dp, p as *mut c_void, 0),
            "cuMemHostGetDevicePointer",
        )?;
        Ok(dp)
    }

    /// # Safety
    /// `p` must be an address previously passed to
    /// [`Device::register_host`].
    pub unsafe fn unregister_host(&self, p: *const u8) {
        let _ = cuMemHostUnregister(p as *mut c_void);
    }

    /// Copy into an existing buffer from ordinary pageable memory.
    ///
    /// Synchronous by nature: the driver must stage pageable memory
    /// through its own pinned buffer, so this cannot overlap compute.
    /// Used as the control that shows why [`Device::alloc_pinned`] is
    /// required.
    pub fn copy_in<T: Copy>(&self, dst: &DeviceBuffer, data: &[T]) -> Result<(), String> {
        let bytes = core::mem::size_of_val(data);
        if bytes > dst.len() {
            return Err(format!("copy of {bytes} exceeds buffer {}", dst.len()));
        }
        // SAFETY: dst holds at least `bytes`; data is valid for that many.
        unsafe {
            check(
                cuMemcpyHtoD_v2(dst.ptr, data.as_ptr() as *const c_void, bytes),
                "cuMemcpyHtoD",
            )
        }
    }

    /// Copy into a buffer at a byte offset.
    pub fn copy_in_at<T: Copy>(
        &self,
        dst: &DeviceBuffer,
        offset: usize,
        data: &[T],
    ) -> Result<(), String> {
        let bytes = core::mem::size_of_val(data);
        let p = dst.sub_ptr(offset, bytes)?;
        // SAFETY: sub_ptr bounds-checked the destination; data is valid
        // for `bytes`.
        unsafe { copy_h2d_raw(p, data.as_ptr() as *const c_void, bytes) }
    }

    /// Create a stream for transfers or compute.
    ///
    /// `NON_BLOCKING` keeps this stream from implicitly synchronising with
    /// the null stream, which is what lets a copy here overlap kernels
    /// there.
    pub fn stream_nonblocking(&self) -> Result<Stream, String> {
        let mut st: CUstream = core::ptr::null_mut();
        // SAFETY: st is a valid out-param. Flag 1 is CU_STREAM_NON_BLOCKING.
        unsafe { check(cuStreamCreate(&mut st, 1), "cuStreamCreate")? };
        Ok(Stream { raw: st })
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

thread_local! {
    /// The stream `launch` routes to while a graph is being captured.
    static CAPTURE: core::cell::Cell<CUstream> =
        const { core::cell::Cell::new(core::ptr::null_mut()) };
}

fn capture_stream() -> CUstream {
    CAPTURE.with(|c| c.get())
}

/// Route `Function::launch` to `stream` for the duration of `f`.
///
/// Built for graph capture, which `serve` does not use: measured on an
/// A100, replaying the decode stack as a graph was *slower* than
/// plain launches (b8: 750 tok/s against 1254). Plain launches are
/// asynchronous, so the host queues the whole step and moves on --
/// submission already overlaps execution, and there is no stall for a
/// graph to remove. A graph adds a sync per step instead, because the
/// uncaptured sampling stage has to read what it wrote.
///
/// Kept because the hook is the hard part and a future use -- a fully
/// captured step including sampling, or an event instead of a host
/// sync -- would need exactly this.
///
/// # Safety
/// `stream` must outlive the call.
pub unsafe fn with_capture_stream<R>(stream: CUstream, f: impl FnOnce() -> R) -> R {
    let prev = CAPTURE.with(|c| c.replace(stream));
    let r = f();
    CAPTURE.with(|c| c.set(prev));
    r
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
        // Honour a capture stream if one is active. A launch on the
        // null stream is not captured, so a graph built around code
        // that calls `launch` would come back empty -- and an empty
        // graph replays silently, producing a model that runs fast and
        // computes nothing. Routing here keeps every call site
        // capturable without each one having to know.
        let stream = capture_stream();
        // SAFETY: caller guarantees args matches the kernel signature.
        unsafe { self.launch_on(stream, grid, block, shared, args) }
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

pub struct DeviceBuffer {
    pub ptr: CUdeviceptr,
    len: usize,
    /// True when this is a mapping of another process's allocation, so
    /// Drop closes it rather than freeing memory it does not own.
    ipc: bool,
}

impl DeviceBuffer {
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Pointer-to-pointer, for passing as a kernel argument.
    pub fn as_arg(&mut self) -> *mut c_void {
        &mut self.ptr as *mut CUdeviceptr as *mut c_void
    }

    /// Read back `n` elements starting at a byte offset.
    ///
    /// For verification, not the hot path: this synchronises.
    pub fn download_at<T: Copy + Default>(
        &self,
        offset: usize,
        n: usize,
    ) -> Result<Vec<T>, String> {
        let bytes = n * core::mem::size_of::<T>();
        if offset + bytes > self.len {
            return Err(format!(
                "read [{offset}, {}) exceeds buffer {}",
                offset + bytes,
                self.len
            ));
        }
        let mut out = vec![T::default(); n];
        // SAFETY: the bounds check above keeps the source inside the
        // allocation, and out holds exactly `bytes`.
        unsafe {
            check(
                cuMemcpyDtoH_v2(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr + offset as u64,
                    bytes,
                ),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    /// The raw device address of this allocation.
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Device address of a sub-range, for a copy that targets part of a
    /// buffer.
    ///
    /// Deliberately not a `DeviceBuffer`: that type frees on drop, so a
    /// sub-range handle would free the whole allocation out from under
    /// its owner the moment it went out of scope.
    pub fn sub_ptr(&self, offset: usize, len: usize) -> Result<CUdeviceptr, String> {
        if offset + len > self.len {
            return Err(format!(
                "range [{offset}, {}) exceeds buffer {}",
                offset + len,
                self.len
            ));
        }
        Ok(self.ptr + offset as u64)
    }

    /// As `as_arg` but through a shared reference.
    ///
    /// cuLaunchKernel reads the pointed-to value and does not write it, so
    /// a shared borrow is sound. This exists because the artifact's weights
    /// buffer is bound by nearly every launch and taking it mutably each
    /// time would conflict with reading the tensor table alongside it.
    /// A kernel argument pointing `offset` bytes into this buffer.
    ///
    /// The returned pointer borrows a slot inside the buffer's own
    /// cell, so the value stays alive for the launch. Used where a
    /// kernel takes one sequence's slice of a batched allocation.
    pub fn sub_arg(&self, offset: usize) -> *mut c_void {
        // A thread-local scratch cell: cuLaunchKernel copies the value
        // during the call, so one slot per argument position is enough
        // as long as the launch happens before the next sub_arg call
        // for the same position. Callers pass at most a few per launch.
        thread_local! {
            static SLOTS: core::cell::RefCell<Vec<CUdeviceptr>> =
                const { core::cell::RefCell::new(Vec::new()) };
        }
        SLOTS.with(|s| {
            let mut v = s.borrow_mut();
            v.push(self.ptr + offset as u64);
            if v.len() > 64 {
                v.drain(..32);
            }
            v.last().unwrap() as *const CUdeviceptr as *mut c_void
        })
    }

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
        // An IPC mapping belongs to the holder process; freeing it here
        // would release memory this process does not own. It is closed
        // instead, which unmaps without freeing.
        if self.ipc {
            // SAFETY: ptr came from cuIpcOpenMemHandle and is closed
            // exactly once.
            unsafe { cuIpcCloseMemHandle(self.ptr) };
        } else {
            // SAFETY: ptr came from cuMemAlloc and is freed once.
            unsafe { cuMemFree_v2(self.ptr) };
        }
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


/// Page-locked host memory, freed on drop.
///
/// The source of every overlapping host-to-device copy. See
/// [`Device::alloc_pinned`] for why pageable memory will not do.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    len: usize,
}

impl PinnedBuffer {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes, for a reader to fill before the copy is issued.
    ///
    /// # Safety
    /// The caller must not hold this slice across a copy issued from this
    /// buffer: the DMA reads the same memory, so overwriting it before the
    /// copy completes sends whichever bytes won the race.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr is a valid page-locked allocation of exactly `len`
        // bytes, owned by self, and `u8` has no alignment requirement.
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }

    /// The staged bytes, for verification.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is a valid page-locked allocation of `len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: ptr came from cuMemHostAlloc and is freed exactly once.
        unsafe { cuMemFreeHost(self.ptr) };
    }
}

// SAFETY: a pinned allocation is just memory; the handle may move between
// threads. It is not Sync: concurrent writes would race like any buffer.
unsafe impl Send for PinnedBuffer {}

/// Synchronous host-to-device copy to a raw address.
///
/// For small control data -- a cache row, a counter -- where the cost is
/// the call rather than the bytes and the next kernel must see it.
///
/// # Safety
/// `dst` must name `bytes` of writable device memory and `src` must be
/// readable for `bytes`.
pub unsafe fn copy_h2d_raw(
    dst: CUdeviceptr,
    src: *const c_void,
    bytes: usize,
) -> Result<(), String> {
    check(cuMemcpyHtoD_v2(dst, src, bytes), "cuMemcpyHtoD")
}

/// Device-to-host copy on `stream`, without blocking the caller.
///
/// The streaming path must read the router's selection back to decide
/// what to fetch. A plain `download` is a full-context sync and cost
/// 13.07 ms/token at 32 slots -- more than the gather it was feeding.
/// Issued on its own stream and awaited with an event, the host waits
/// only for the router rather than for everything queued behind it.
///
/// # Safety
/// `dst` must be page-locked and stay untouched until the copy
/// completes, and `src` must name `bytes` of readable device memory.
pub unsafe fn copy_dtoh_async(
    dst: &PinnedBuffer,
    src: CUdeviceptr,
    bytes: usize,
    stream: &Stream,
) -> Result<(), String> {
    if bytes > dst.len() {
        return Err(format!("read of {bytes} exceeds dst {}", dst.len()));
    }
    check(
        cuMemcpyDtoHAsync_v2(dst.as_ptr() as *mut c_void, src, bytes, stream.raw()),
        "cuMemcpyDtoHAsync",
    )
}

/// As [`copy_async`] but to a raw device address, for a copy into part
/// of a larger allocation.
///
/// # Safety
/// `dst` must name `bytes` of writable device memory that outlives the
/// copy, and `src` must be pinned and untouched until it completes.
pub unsafe fn copy_async_to(
    dst: CUdeviceptr,
    src: &PinnedBuffer,
    bytes: usize,
    stream: &Stream,
    src_offset: usize,
) -> Result<(), String> {
    if src_offset + bytes > src.len() {
        return Err(format!(
            "copy of {bytes} at +{src_offset} exceeds src {}",
            src.len()
        ));
    }
    check(
        cuMemcpyHtoDAsync_v2(
            dst,
            // SAFETY: the bounds check above keeps this inside src.
            (src.as_ptr() as *const u8).add(src_offset) as *const c_void,
            bytes,
            stream.raw(),
        ),
        "cuMemcpyHtoDAsync",
    )
}

/// Issue a host-to-device copy on `stream` without blocking the caller.
///
/// # Safety
/// `src` must be page-locked and remain untouched until the copy
/// completes, and `dst` must have room for `bytes`. Completion is observed
/// with an event, not by assuming the call returning means it is done.
pub unsafe fn copy_async(
    dst: &DeviceBuffer,
    src: &PinnedBuffer,
    bytes: usize,
    stream: &Stream,
    src_offset: usize,
) -> Result<(), String> {
    if bytes > dst.len() {
        return Err(format!("copy of {bytes} exceeds dst {}", dst.len()));
    }
    if src_offset + bytes > src.len() {
        return Err(format!(
            "copy of {bytes} at +{src_offset} exceeds src {}",
            src.len()
        ));
    }
    check(
        cuMemcpyHtoDAsync_v2(
            dst.ptr,
            // SAFETY: the bounds check above keeps this inside src.
            (src.as_ptr() as *const u8).add(src_offset) as *const c_void,
            bytes,
            stream.raw(),
        ),
        "cuMemcpyHtoDAsync",
    )
}


/// A marker recorded in one stream that another can wait on.
///
/// The point of the whole streaming path: a kernel on the compute stream
/// waits for an expert's copy to land without the host blocking. Using
/// `cuCtxSynchronize` instead would stall every stream and remove the
/// overlap being bought.
pub struct Event {
    raw: *mut c_void,
}

impl Event {
    /// `DISABLE_TIMING` -- this event gates work, it does not measure it,
    /// and timing-capable events are more expensive to record.
    pub fn new() -> Result<Event, String> {
        let mut e: *mut c_void = core::ptr::null_mut();
        // SAFETY: e is a valid out-param. Flag 2 is
        // CU_EVENT_DISABLE_TIMING.
        unsafe { check(cuEventCreate(&mut e, 2), "cuEventCreate")? };
        Ok(Event { raw: e })
    }

    /// Record this event after everything so far queued on `stream`.
    pub fn record(&self, stream: &Stream) -> Result<(), String> {
        // SAFETY: both handles are valid and owned by the caller.
        unsafe { check(cuEventRecord(self.raw, stream.raw()), "cuEventRecord") }
    }

    /// Queue `stream` to wait for this event. Returns immediately: the
    /// wait happens on the device, not on this thread.
    pub fn wait(&self, stream: &Stream) -> Result<(), String> {
        // SAFETY: both handles are valid; flag 0 is the default.
        unsafe {
            check(
                cuStreamWaitEvent(stream.raw(), self.raw, 0),
                "cuStreamWaitEvent",
            )
        }
    }

    /// Record this event on the null stream, where the decode kernels
    /// run, so another stream can wait for them.
    pub fn record_null(&self) -> Result<(), String> {
        // SAFETY: raw is valid; a null handle names the default stream.
        unsafe {
            check(
                cuEventRecord(self.raw, core::ptr::null_mut()),
                "cuEventRecord(null)",
            )
        }
    }

    /// Queue the null stream to wait for this event.
    pub fn wait_null(&self) -> Result<(), String> {
        // SAFETY: raw is valid; a null stream handle names the default
        // stream, and flag 0 is the default.
        unsafe {
            check(
                cuStreamWaitEvent(core::ptr::null_mut(), self.raw, 0),
                "cuStreamWaitEvent(null)",
            )
        }
    }

    /// Block the calling thread until the event has been reached.
    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: raw is a valid event handle.
        unsafe { check(cuEventSynchronize(self.raw), "cuEventSynchronize") }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: raw came from cuEventCreate and is destroyed once.
        unsafe { cuEventDestroy_v2(self.raw) };
    }
}

// SAFETY: an event handle is an opaque driver object safe to move between
// threads; the driver serialises access to it internally.
unsafe impl Send for Event {}
