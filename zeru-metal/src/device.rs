//! Typed Metal wrappers over the raw Objective-C calls.
//!
//! Everything here owns its objects and releases them on Drop. The unsafe
//! surface is confined to `objc.rs`; this module is where the invariants
//! are actually established.

use crate::objc::*;
use core::ffi::c_void;

/// Measured on an M5, 2026-12-06. Metal caps a single buffer well below the
/// machine's RAM, so weights must be split across several buffers -- the
/// memory planner cannot assume one contiguous arena.
pub const M5_MAX_BUFFER_BYTES: u64 = 9_530_000_000;

/// Storage mode. On Apple Silicon the CPU and GPU share memory, so Shared
/// costs nothing and avoids an explicit copy. Private is still faster for
/// GPU-only data because it can be tiled/compressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// Visible to CPU and GPU, no copy on Apple Silicon. (MTLStorageModeShared)
    Shared,
    /// GPU-only. (MTLStorageModePrivate)
    Private,
}

impl Storage {
    fn options(self) -> usize {
        // MTLResourceStorageModeShift == 4.
        match self {
            Storage::Shared => 0 << 4,
            Storage::Private => 2 << 4,
        }
    }
}

pub struct Device {
    pub(crate) raw: Id,
    queue: Id,
}

impl Device {
    /// Open the system default GPU.
    pub fn new() -> Result<Self, String> {
        extern "C" {
            fn MTLCreateSystemDefaultDevice() -> Id;
        }
        // SAFETY: the symbol is provided by the Metal framework we link.
        let raw = unsafe { MTLCreateSystemDefaultDevice() };
        if raw.is_null() {
            return Err("no Metal device".into());
        }
        // SAFETY: raw is a valid MTLDevice; newCommandQueue returns owned.
        let queue = unsafe { send0(raw, sel(b"newCommandQueue\0")) };
        if queue.is_null() {
            // SAFETY: raw is owned by us at this point.
            unsafe { release(raw) };
            return Err("could not create command queue".into());
        }
        Ok(Device { raw, queue })
    }

    pub fn name(&self) -> String {
        // SAFETY: `name` returns an autoreleased NSString.
        unsafe { nsstring_to_string(send0(self.raw, sel(b"name\0"))) }
    }

    pub fn has_unified_memory(&self) -> bool {
        // SAFETY: hasUnifiedMemory returns BOOL.
        unsafe { send0_bool(self.raw, sel(b"hasUnifiedMemory\0")) }
    }

    /// Largest single buffer this device will allocate. Below RAM on M-series.
    pub fn max_buffer_len(&self) -> u64 {
        // SAFETY: maxBufferLength returns NSUInteger.
        unsafe { send0_usize(self.raw, sel(b"maxBufferLength\0")) as u64 }
    }

    /// Allocate an uninitialised buffer.
    pub fn new_buffer(&self, bytes: usize, mode: Storage) -> Result<Buffer, String> {
        if bytes == 0 {
            return Err("zero-length buffer".into());
        }
        let max = self.max_buffer_len();
        if bytes as u64 > max {
            return Err(format!("buffer of {bytes} bytes exceeds device max {max}"));
        }
        // SAFETY: newBufferWithLength:options: returns an owned MTLBuffer.
        let raw = unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, usize, usize) -> Id,
            >(objc_msgSend);
            f(
                self.raw,
                sel(b"newBufferWithLength:options:\0"),
                bytes,
                mode.options(),
            )
        };
        if raw.is_null() {
            return Err(format!("allocation of {bytes} bytes failed"));
        }
        Ok(Buffer {
            raw,
            len: bytes,
            mode,
        })
    }

    /// Wrap existing CPU memory as a GPU buffer, with no copy.
    ///
    /// This is the bridge from the expert cache to the kernels. On Apple
    /// Silicon the CPU and GPU share physical memory, so the cache's arena
    /// IS GPU-addressable -- Metal just needs a handle to it. On a discrete
    /// GPU this would require a real transfer, which is one reason the CUDA
    /// backend will need a different cache design.
    ///
    /// # Safety
    /// `ptr` must point to at least `bytes` readable bytes, stay valid and
    /// un-moved for the lifetime of the returned Buffer, and be aligned to
    /// a page boundary (Metal requires 16 KB alignment on Apple Silicon).
    /// The caller must not free the memory while the GPU may be reading it.
    pub unsafe fn buffer_no_copy(&self, ptr: *mut c_void, bytes: usize) -> Result<Buffer, String> {
        if bytes == 0 {
            return Err("zero-length buffer".into());
        }
        if !(ptr as usize).is_multiple_of(16384) {
            return Err(format!(
                "pointer {ptr:p} is not 16 KB aligned; \
newBufferWithBytesNoCopy requires page alignment"
            ));
        }
        // Round up to a page multiple, as Metal requires.
        let len = (bytes + 16383) & !16383;
        // SAFETY: caller guarantees ptr is valid for `bytes`; we pass a nil
        // deallocator so Metal never frees memory it does not own.
        let raw = unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, *mut c_void, usize, usize, Id) -> Id,
            >(objc_msgSend);
            f(
                self.raw,
                sel(b"newBufferWithBytesNoCopy:length:options:deallocator:\0"),
                ptr,
                len,
                Storage::Shared.options(),
                NIL,
            )
        };
        if raw.is_null() {
            return Err(format!("newBufferWithBytesNoCopy failed for {len} bytes"));
        }
        Ok(Buffer {
            raw,
            len: bytes,
            mode: Storage::Shared,
        })
    }

    /// Allocate and fill from a slice.
    pub fn buffer_from<T: Copy>(&self, data: &[T], mode: Storage) -> Result<Buffer, String> {
        let bytes = core::mem::size_of_val(data);
        let buf = self.new_buffer(bytes, mode)?;
        if mode == Storage::Private {
            return Err("cannot write directly to a Private buffer".into());
        }
        // SAFETY: buf is Shared, so contents() is CPU-visible and at least
        // `bytes` long; src and dst do not overlap (fresh allocation).
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buf.contents() as *mut u8,
                bytes,
            );
        }
        Ok(buf)
    }

    /// Compile Metal Shading Language at runtime.
    ///
    /// Ahead-of-time compilation to a .metallib needs full Xcode, which is
    /// the production path (cold start must not pay for compilation). This
    /// is the development path and the fallback.
    pub fn compile(&self, source: &str) -> Result<Library, String> {
        // SAFETY: newLibraryWithSource:options:error: with nil options.
        unsafe {
            let src = nsstring(source);
            let mut err: Id = NIL;
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id,
            >(objc_msgSend);
            let lib = f(
                self.raw,
                sel(b"newLibraryWithSource:options:error:\0"),
                src,
                NIL,
                &mut err,
            );
            release(src);
            if lib.is_null() {
                let msg = if err.is_null() {
                    "unknown compile error".to_string()
                } else {
                    nsstring_to_string(send0(err, sel(b"localizedDescription\0")))
                };
                return Err(msg);
            }
            Ok(Library { raw: lib })
        }
    }

    /// Build a compute pipeline for a named kernel.
    pub fn pipeline(&self, lib: &Library, fn_name: &str) -> Result<Pipeline, String> {
        // SAFETY: newFunctionWithName: returns owned or nil; the pipeline
        // call returns owned or nil with an error out-param.
        unsafe {
            let name = nsstring(fn_name);
            let func = send1(
                lib.raw,
                sel(b"newFunctionWithName:\0"),
                name as *const c_void,
            );
            release(name);
            if func.is_null() {
                return Err(format!("kernel '{fn_name}' not found in library"));
            }
            let mut err: Id = NIL;
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id,
            >(objc_msgSend);
            let ps = f(
                self.raw,
                sel(b"newComputePipelineStateWithFunction:error:\0"),
                func,
                &mut err,
            );
            release(func);
            if ps.is_null() {
                let msg = if err.is_null() {
                    "pipeline creation failed".to_string()
                } else {
                    nsstring_to_string(send0(err, sel(b"localizedDescription\0")))
                };
                return Err(msg);
            }
            Ok(Pipeline { raw: ps })
        }
    }

    /// Start recording work.
    pub fn command_buffer(&self) -> CommandBuffer {
        // SAFETY: commandBuffer returns an autoreleased MTLCommandBuffer.
        // We retain it so its lifetime is ours, not the pool's.
        unsafe {
            let cb = send0(self.queue, sel(b"commandBuffer\0"));
            let cb = send0(cb, sel(b"retain\0"));
            CommandBuffer { raw: cb }
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: both were returned owned (new*/retain) and are released once.
        unsafe {
            release(self.queue);
            release(self.raw);
        }
    }
}

#[derive(Debug)]
pub struct Library {
    raw: Id,
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: newLibraryWithSource gave us ownership.
        unsafe { release(self.raw) };
    }
}

#[derive(Debug)]
pub struct Pipeline {
    pub(crate) raw: Id,
}

impl Pipeline {
    /// Largest threadgroup this kernel supports, given its register use.
    pub fn max_threads_per_group(&self) -> usize {
        // SAFETY: returns NSUInteger.
        unsafe { send0_usize(self.raw, sel(b"maxTotalThreadsPerThreadgroup\0")) }
    }

    /// SIMD width. 32 on Apple Silicon -- the same as an NVIDIA warp, which
    /// is why tiling decisions here should carry over to the CUDA backend.
    pub fn thread_execution_width(&self) -> usize {
        // SAFETY: returns NSUInteger.
        unsafe { send0_usize(self.raw, sel(b"threadExecutionWidth\0")) }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: the pipeline state was returned owned.
        unsafe { release(self.raw) };
    }
}

pub struct Buffer {
    pub(crate) raw: Id,
    len: usize,
    mode: Storage,
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// CPU-visible pointer. Only meaningful for Shared buffers.
    pub fn contents(&self) -> *mut c_void {
        debug_assert_eq!(
            self.mode,
            Storage::Shared,
            "contents() on a Private buffer returns null"
        );
        // SAFETY: contents returns the mapping for Shared buffers.
        unsafe { send0(self.raw, sel(b"contents\0")) }
    }

    /// Read the buffer back as a typed slice.
    ///
    /// # Safety
    /// The buffer must be Shared, hold initialised `T` values, and no GPU
    /// work writing to it may be in flight.
    pub unsafe fn as_slice<T: Copy>(&self) -> &[T] {
        // SAFETY: caller guarantees initialisation and no concurrent writes.
        unsafe {
            core::slice::from_raw_parts(
                self.contents() as *const T,
                self.len / core::mem::size_of::<T>(),
            )
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: newBufferWithLength gave us ownership.
        unsafe { release(self.raw) };
    }
}

pub struct CommandBuffer {
    raw: Id,
}

impl CommandBuffer {
    pub fn encoder(&self) -> Encoder {
        // A plain computeCommandEncoder is MTLDispatchTypeSerial:
        // Metal inserts an implicit barrier between every dispatch and
        // drains the shader cores before the next one starts. Measured
        // on gemma2-2b that costs ~46us per dispatch, and a step issues
        // around 312 of them -- 14.3 ms against a 13.2 ms floor.
        //
        // MTLDispatchTypeConcurrent (1) removes the automatic barriers.
        // Correctness then depends on the caller inserting its own
        // where real dependencies exist, so it is opt-in until each
        // site has been checked.
        if std::env::var("ZERU_CONCURRENT").is_ok() {
            // SAFETY: computeCommandEncoderWithDispatchType: takes an
            // NSUInteger and returns an autoreleased encoder.
            unsafe {
                let e = send1(
                    self.raw,
                    sel(b"computeCommandEncoderWithDispatchType:\0"),
                    1usize as *const core::ffi::c_void,
                );
                if !e.is_null() {
                    let e = send0(e, sel(b"retain\0"));
                    return Encoder { raw: e };
                }
            }
        }
        // SAFETY: computeCommandEncoder returns autoreleased; retain it.
        unsafe {
            let e = send0(self.raw, sel(b"computeCommandEncoder\0"));
            let e = send0(e, sel(b"retain\0"));
            Encoder { raw: e }
        }
    }

    /// Submit and block until the GPU finishes.
    pub fn commit_and_wait(&self) {
        // SAFETY: both are void no-arg methods on a valid command buffer.
        unsafe {
            send0_void(self.raw, sel(b"commit\0"));
            send0_void(self.raw, sel(b"waitUntilCompleted\0"));
        }
    }

    /// GPU execution time in seconds, available after completion.
    pub fn gpu_time(&self) -> f64 {
        // SAFETY: these return CFTimeInterval (f64) after completion.
        unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel) -> f64,
            >(objc_msgSend);
            let start = f(self.raw, sel(b"GPUStartTime\0"));
            let end = f(self.raw, sel(b"GPUEndTime\0"));
            end - start
        }
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        // SAFETY: we retained it in Device::command_buffer.
        unsafe { release(self.raw) };
    }
}

pub struct Encoder {
    raw: Id,
}

impl Encoder {
    pub fn set_pipeline(&self, p: &Pipeline) {
        // SAFETY: setComputePipelineState: takes one object argument.
        unsafe {
            send1(
                self.raw,
                sel(b"setComputePipelineState:\0"),
                p.raw as *const c_void,
            );
        }
    }

    pub fn set_buffer(&self, index: usize, b: &Buffer) {
        // SAFETY: setBuffer:offset:atIndex: -- object, NSUInteger, NSUInteger.
        unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, Id, usize, usize),
            >(objc_msgSend);
            f(
                self.raw,
                sel(b"setBuffer:offset:atIndex:\0"),
                b.raw,
                0,
                index,
            );
        }
    }

    /// Small inline constants, avoiding a buffer allocation.
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        // SAFETY: setBytes:length:atIndex: copies immediately, so a stack
        // reference is fine.
        unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize),
            >(objc_msgSend);
            f(
                self.raw,
                sel(b"setBytes:length:atIndex:\0"),
                value as *const T as *const c_void,
                core::mem::size_of::<T>(),
                index,
            );
        }
    }

    /// Dispatch `groups` threadgroups of `per_group` threads each.
    /// Explicit buffer barrier, for use with a concurrent encoder.
    ///
    /// A serial encoder inserts one of these after every dispatch
    /// automatically, which is what makes it slow. A concurrent
    /// encoder inserts none, so the caller places them only where a
    /// later dispatch actually reads what an earlier one wrote.
    pub fn barrier(&self) {
        // SAFETY: memoryBarrierWithScope: takes an NSUInteger scope;
        // 1 is MTLBarrierScopeBuffers.
        unsafe {
            let _ = send1(
                self.raw,
                sel(b"memoryBarrierWithScope:\0"),
                1usize as *const core::ffi::c_void,
            );
        }
    }

    pub fn dispatch(&self, groups: (usize, usize, usize), per_group: (usize, usize, usize)) {
        #[repr(C)]
        struct Size {
            w: usize,
            h: usize,
            d: usize,
        }
        let g = Size {
            w: groups.0,
            h: groups.1,
            d: groups.2,
        };
        let t = Size {
            w: per_group.0,
            h: per_group.1,
            d: per_group.2,
        };
        // SAFETY: dispatchThreadgroups:threadsPerThreadgroup: takes two
        // MTLSize structs by value, which is three NSUIntegers each.
        unsafe {
            let f = core::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(Id, Sel, Size, Size),
            >(objc_msgSend);
            f(
                self.raw,
                sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                g,
                t,
            );
        }
    }

    pub fn end(self) {
        // SAFETY: endEncoding is a void no-arg method.
        unsafe { send0_void(self.raw, sel(b"endEncoding\0")) };
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: we retained it in CommandBuffer::encoder.
        unsafe { release(self.raw) };
    }
}
