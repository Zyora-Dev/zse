//! The memory plan: the compiler's precomputed answer to "what goes where".
//!
//! Conventional engines solve this at startup with an allocator and a
//! lifetime analysis. The compiler already knows every tensor's size and
//! when it dies, so it solves the packing once and writes down the result.
//! The runtime makes ONE allocation of `arena_bytes` and binds slices.

/// Where a buffer lives. Decides what the runtime does with it, and on
/// unified-memory targets (Metal) several of these collapse to the same
/// physical pages — which is exactly why Metal is the easy first target.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Must be resident in the accelerator arena for the whole run.
    Device = 0,
    /// Lives in the arena but may be evicted between ops (activations).
    Scratch = 1,
    /// Backed directly by the mmap'd weights section. Never copied, never
    /// allocated. The OS pages it in on first touch. This is the mechanism
    /// that makes a model larger than RAM runnable.
    Mapped = 2,
    /// Host-side staging (tokens in, logits out).
    Host = 3,
}

/// A buffer the tape can refer to. The tape uses `BufferId` indices, so ops
/// never carry raw pointers and the artifact stays position-independent.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BufferDesc {
    /// Offset within the arena, or within the weights section if `Mapped`.
    pub offset: u64,
    pub size: u64,
    pub residency: Residency,
    pub _pad: [u8; 7],

    /// Tape index where this buffer is first written, and last read.
    /// The compiler uses these to prove two buffers can share one range;
    /// the runtime keeps them only for debugging and validation.
    pub first_write: u32,
    pub last_read: u32,
}

/// Index into the buffer table. 32 bits is ample and keeps the tape compact.
pub type BufferId = u32;

/// Largest single GPU buffer the target allows.
///
/// Measured on M5: Metal reports maxBufferLength = 9.53 GB, which is BELOW
/// the machine's 16 GB of RAM. CUDA has its own limits. So the plan cannot
/// assume one contiguous arena: it must describe several, and every buffer
/// must fit inside one of them.
pub const DEFAULT_MAX_BUFFER_BYTES: u64 = 9_000_000_000;

/// One contiguous allocation. A plan has several; a buffer lives in exactly
/// one and never straddles a boundary, since a GPU binding cannot span two
/// allocations.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArenaDesc {
    pub bytes: u64,
    /// Index of the first BufferDesc assigned to this arena.
    pub first_buffer: u32,
    pub n_buffers: u32,
}

/// Head of the memory plan section.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryPlan {
    /// Total across all arenas. Kept for quick capacity checks; the runtime
    /// allocates per-arena, not this number in one go.
    pub arena_bytes: u64,

    /// Bytes of KV cache for the planned context. Reported separately
    /// because the runtime may shrink context to fit a smaller machine,
    /// and this is the term that scales.
    pub kv_bytes: u64,

    /// Sum of weight bytes. Not added to `arena_bytes`: weights are mapped,
    /// not allocated. Used for the "will it fit" estimate.
    pub mapped_weight_bytes: u64,

    /// Peak bytes that must be simultaneously resident for one token.
    /// For MoE this counts only active experts, which is why an MoE model
    /// far larger than RAM can still run.
    pub peak_resident_bytes: u64,

    pub n_buffers: u32,
    /// How many separate allocations the runtime must make. At least 1.
    pub n_arenas: u32,
    /// The per-buffer cap this plan was built against. The runtime refuses
    /// the artifact if its device reports a smaller limit.
    pub max_buffer_bytes: u64,
    // Followed by `n_arenas` ArenaDesc, then `n_buffers` BufferDesc.
}

impl MemoryPlan {
    /// Can this device honour the plan's buffer splitting?
    ///
    /// A device with a SMALLER cap than the plan assumed cannot bind the
    /// plan's largest buffer, so the artifact must be recompiled.
    pub const fn device_supports(&self, device_max_buffer: u64) -> bool {
        device_max_buffer >= self.max_buffer_bytes
    }

    /// Minimum arenas needed for `total` bytes at a given per-buffer cap.
    pub const fn arenas_needed(total: u64, max_buffer: u64) -> u32 {
        if max_buffer == 0 {
            return 0;
        }
        total.div_ceil(max_buffer) as u32
    }

    /// Does this plan fit a machine with `available` bytes usable?
    ///
    /// Deliberately compares against peak resident, not total size: the
    /// whole design premise is that total may exceed memory.
    pub const fn fits_in(&self, available: u64) -> bool {
        self.peak_resident_bytes <= available
    }

    /// Bytes that must be paged from disk per token in the steady state.
    /// Zero when everything fits; above zero this predicts the tokens/sec
    /// ceiling from disk bandwidth alone.
    pub const fn streaming_bytes_per_token(&self, available: u64) -> u64 {
        if self.mapped_weight_bytes + self.arena_bytes <= available {
            0
        } else {
            // Working set that cannot stay resident.
            let resident_budget = available.saturating_sub(self.arena_bytes);
            self.mapped_weight_bytes.saturating_sub(resident_budget)
        }
    }
}
