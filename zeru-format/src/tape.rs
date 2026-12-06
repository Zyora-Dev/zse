//! The execution tape: a flat, ordered list of ops.
//!
//! Not a graph. The compiler already fused, ordered and resolved everything,
//! so the runtime's inner loop is `for op in tape { dispatch(op) }`. There is
//! no traversal, no topological sort, no shape inference, no kernel
//! selection — those all happened at compile time. This is what removes the
//! graph-build and warmup cost from startup.

use crate::plan::BufferId;

/// Identifies a precompiled kernel in the kernel section. Resolved at
/// compile time against the target, so the runtime never selects or tunes.
pub type KernelId = u32;

/// Op kinds. Deliberately coarse: these are *fused* units, not primitive
/// tensor ops. `AttnQkv` is one op, not six.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Embed = 0,
    /// Fused RMSNorm + QKV projection + RoPE.
    AttnQkv = 1,
    /// Attention with paged KV. Reads/writes the KV buffers.
    AttnCore = 2,
    AttnOut = 3,
    /// Fused norm + gate/up projection + activation + down projection.
    FfnDense = 4,
    /// MoE router: produces expert ids into a small host-visible buffer.
    /// Runs BEFORE MoeExpert, which is what gives the prefetch window.
    MoeRoute = 5,
    /// Applies the selected experts. Reads `expert_index` to find pages.
    MoeExpert = 6,
    LmHead = 7,
    /// Explicit hint: begin faulting in pages for an upcoming op. Emitted
    /// by the compiler, a no-op where the OS handles it well.
    Prefetch = 8,
}

/// One tape entry. Fixed size so the runtime can index without parsing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub kind: OpKind,
    /// Which layer this belongs to. Diagnostics and prefetch scheduling.
    pub layer: u16,
    pub kernel: KernelId,

    /// Up to four in, two out. Fused ops keep arity low; `INVALID_BUFFER`
    /// marks unused slots.
    pub inputs: [BufferId; 4],
    pub outputs: [BufferId; 2],

    /// Op-specific immediate (e.g. scale factor bits, expert count).
    pub imm: u32,

    /// Dispatch geometry, resolved at compile time where shapes are static.
    /// A value of 0 means "derive from the runtime sequence length" — the
    /// one place the tape is shape-parameterized rather than fixed.
    pub grid: [u32; 3],
}

pub const INVALID_BUFFER: BufferId = u32::MAX;

/// Head of the tape section.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TapeHeader {
    pub n_ops: u32,
    /// Index of the first op of the decode loop. Prefill runs [0, n_ops);
    /// decode re-enters here, skipping embedding setup.
    pub decode_entry: u32,
    // Followed by `n_ops` Op.
}

impl Op {
    pub fn input_ids(&self) -> impl Iterator<Item = BufferId> + '_ {
        self.inputs.iter().copied().filter(|&b| b != INVALID_BUFFER)
    }

    pub fn output_ids(&self) -> impl Iterator<Item = BufferId> + '_ {
        self.outputs
            .iter()
            .copied()
            .filter(|&b| b != INVALID_BUFFER)
    }

    /// True if this op's dispatch depends on runtime sequence length.
    pub const fn is_shape_dynamic(&self) -> bool {
        self.grid[0] == 0 || self.grid[1] == 0 || self.grid[2] == 0
    }
}
