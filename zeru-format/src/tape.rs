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

    /// Weights this op reads, as tensor-table indices. `INVALID_TENSOR`
    /// marks unused slots.
    ///
    /// Three is enough for every op the engine runs: attention projections
    /// take one matrix, a MoE expert step takes gate/up/down, and norms
    /// take a single vector. Without this the tape could describe the
    /// order of operations but not what they operate on, which is why the
    /// first version of the format could not drive a real model.
    pub tensors: [TensorId; 3],

    /// Dispatch geometry, resolved at compile time where shapes are static.
    /// A value of 0 means "derive from the runtime sequence length" — the
    /// one place the tape is shape-parameterized rather than fixed.
    pub grid: [u32; 3],
}

pub const INVALID_BUFFER: BufferId = u32::MAX;

/// Index into the tensor table. Ops reference weights by this rather than
/// by name, so the runtime never does string lookups and the tape stays
/// position-independent.
pub type TensorId = u32;
pub const INVALID_TENSOR: TensorId = u32::MAX;

/// What a tensor is and how it is stored. The runtime needs this to bind a
/// weight correctly without knowing the model architecture.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorRole {
    /// Quantised matrix: words + scales + biases.
    QuantMatrix = 0,
    /// f16 vector, e.g. an RMSNorm weight.
    Norm = 1,
    /// Quantised embedding or LM head table.
    QuantTable = 2,
    /// All experts of one layer, stacked so expert e starts at row e*rows.
    ExpertStack = 3,
}

/// One entry in the tensor table.
///
/// `scales` and `biases` are separate because the MLX 4-bit format keeps
/// them as distinct tensors; a symmetric scheme leaves `biases` empty.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorDesc {
    /// Byte offset of the weight data within the weights section.
    pub data_offset: u64,
    pub data_len: u64,
    /// Scales, relative to the weights section. len 0 if unquantised.
    pub scales_offset: u64,
    pub scales_len: u64,
    /// Biases. len 0 for symmetric quantisation.
    pub biases_offset: u64,
    pub biases_len: u64,
    pub rows: u32,
    pub cols: u32,
    pub role: TensorRole,
    pub _pad: [u8; 3],
}

impl TensorDesc {
    pub const fn is_asymmetric(&self) -> bool {
        self.biases_len > 0
    }
    pub const fn end(&self) -> u64 {
        let a = self.data_offset + self.data_len;
        let b = self.scales_offset + self.scales_len;
        let c = self.biases_offset + self.biases_len;
        let m = if a > b { a } else { b };
        if m > c {
            m
        } else {
            c
        }
    }
}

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

/// Where one expert's bytes live, for streaming it in on demand.
///
/// An `ExpertStack` tensor holds every expert of one projection for one
/// layer, but weights, scales and biases are each a separate contiguous
/// region. So one expert of one projection is three disjoint slices, and
/// a full expert -- gate, up and down -- is nine.
///
/// Issuing nine copies per expert is not viable: at 8 cache slots a Qwen3
/// token misses ~210 experts, and at the measured 1.87 us of submission
/// per copy that is 3.52 ms of a 7.1 ms budget before a byte moves.
/// Gathered into one transfer it is 0.39 ms, and the transfer itself runs
/// at 25.20 GB/s instead of the 12.96 a lone scales slice manages.
///
/// This records the nine ranges so the host can gather them without
/// recomputing strides per fetch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertSlice {
    /// Offset within the weights section.
    pub offset: u64,
    pub len: u64,
}

/// One expert of one layer: three projections, three parts each.
///
/// Order is fixed: gate, up, down -- each as (weights, scales, biases).
/// A part with `len == 0` is absent, which is how symmetric quantisation
/// records a missing bias.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertEntry {
    pub slices: [ExpertSlice; 9],
}

impl ExpertEntry {
    /// Total bytes this expert occupies, which is what a gathered
    /// transfer moves and what one cache slot must hold.
    pub fn total_len(&self) -> u64 {
        self.slices.iter().map(|s| s.len).sum()
    }
}
