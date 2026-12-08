//! The fixed-size artifact header.
//!
//! This is the first 256 bytes of every `.zeru` file. The runtime reads it
//! with a single pread before mapping anything else. It must stay
//! byte-stable forever: old runtimes read `version` and refuse politely
//! rather than misinterpreting a newer layout.

/// "ZERU" in ASCII, little-endian u32.
pub const MAGIC: u32 = u32::from_le_bytes(*b"ZERU");

/// Bump on any layout change. Runtime refuses artifacts it does not know.
///
/// v2 added `Op::tensors`, so ops can name the weights they read. Without
/// it the tape described the order of operations but not what they
/// operated on, which made it impossible to drive a real model.
pub const FORMAT_VERSION: u16 = 3;

/// Header occupies a full page-friendly block so section 0 starts aligned.
pub const HEADER_SIZE: usize = 256;

/// Every section is aligned to this so weights can be mapped directly and
/// the GPU can bind subranges without a bounce buffer.
pub const SECTION_ALIGN: u64 = 16_384; // 16 KiB: valid page size on macOS arm64 and Linux

/// Where a section lives in the file. Offsets are absolute from file start.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionRef {
    pub offset: u64,
    pub len: u64,
}

impl SectionRef {
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// End offset, for bounds-checking against file length.
    pub const fn end(&self) -> u64 {
        self.offset + self.len
    }
}

/// What the weights were quantized to. Stored per-tensor too; this is the
/// dominant scheme, used for quick capability checks before mapping.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantScheme {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    /// 8-bit, per-channel scale.
    Q8 = 3,
    /// 4-bit, grouped scale (group size in ModelShape).
    Q4 = 4,
    /// 4-bit with a separate higher-precision outlier set.
    Q4Outlier = 5,
}

/// Attention variant. Decides KV cache sizing, which the memory plan needs.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Multi-head: kv_heads == heads.
    Mha = 0,
    /// Grouped-query: kv_heads < heads.
    Gqa = 1,
    /// Multi-head latent (DeepSeek-style compressed KV).
    Mla = 2,
    /// Sliding window; `window` in ModelShape is meaningful.
    SlidingWindow = 3,
}

/// Enough shape to size every buffer without opening another section.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ModelShape {
    pub n_layers: u32,
    pub d_model: u32,
    pub n_heads: u32,
    /// For GQA/MLA this is < n_heads. KV cache scales with this, not n_heads.
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub ffn_dim: u32,
    pub vocab_size: u32,
    /// Context the artifact was planned for. Runtime may ask for less.
    pub max_seq_len: u32,
    /// Sliding window size, 0 if not windowed.
    pub window: u32,
    /// Layers repeat with this period; the last of each period sees full
    /// context and the rest are windowed. 0 when unwindowed.
    pub sliding_period: u32,
    /// Softmax scale denominator. Equals head_dim except on the 27B
    /// Gemmas, where it is 144 and 168.
    pub attn_scalar: f32,
    /// tanh cap on attention logits, 0 when absent (Gemma 2).
    pub attn_softcap: f32,
    /// tanh cap on final logits, 0 when absent (Gemma 2).
    pub final_softcap: f32,
    /// Quantization group size (e.g. 64, 128). 0 for non-grouped schemes.
    pub quant_group: u32,
    /// MoE: total experts per layer. 0 for dense models.
    pub n_experts: u32,
    /// MoE: experts activated per token. 0 for dense models.
    pub n_experts_active: u32,
    /// RoPE base frequency. Qwen2.5 and Qwen3 use 1e6 where Llama and
    /// Gemma use 1e4, and running one model's value on another rotates
    /// every position by the wrong angle -- fluent output that loses
    /// track of order. Read from the checkpoint, never assumed.
    pub rope_theta: f32,
    /// RMSNorm epsilon. 1e-5 or 1e-6 depending on the model.
    pub rms_eps: f32,
}

impl ModelShape {
    /// Bytes of KV cache per token, across all layers, at the given dtype
    /// width. The single most important number for memory planning: at long
    /// context this exceeds the weights.
    pub const fn kv_bytes_per_token(&self, kv_elem_bytes: u64) -> u64 {
        // k and v, per layer, per kv head.
        2 * self.n_layers as u64 * self.n_kv_heads as u64 * self.head_dim as u64 * kv_elem_bytes
    }

    pub const fn is_moe(&self) -> bool {
        self.n_experts > 0
    }
}

/// Behavioural flags carried in [`Header::flags`].
///
/// Each one marks a difference that produces *plausible* output when got
/// wrong rather than an error -- the expensive kind. Gemma's norms and
/// embedding scaling are the motivating cases: read the Llama way, the
/// model emits fluent nonsense.
pub mod flags {
    /// RMSNorm uses `(1 + weight)` rather than `weight`.
    pub const NORM_OFFSET_ONE: u32 = 1 << 0;
    /// Token embeddings are multiplied by `sqrt(d_model)` after lookup.
    pub const SCALE_EMBEDDINGS: u32 = 1 << 1;
    /// No `lm_head` tensor: logits come from the embedding matrix.
    pub const TIED_EMBEDDINGS: u32 = 1 << 2;
    /// FFN activation is GeLU (tanh approximation), not SiLU.
    pub const GELU_ACTIVATION: u32 = 1 << 3;
    /// q/k/v carry an additive learned bias (Qwen2).
    pub const ATTN_BIAS: u32 = 1 << 4;
    /// `post_attention_layernorm` normalises the attention output, and
    /// two further norms bracket the MLP (Gemma 2/3). The same tensor
    /// name means the pre-MLP norm everywhere else, so this cannot be
    /// inferred from the tape.
    pub const SANDWICH_NORMS: u32 = 1 << 5;
}

/// Fixed-size head of the file. `#[repr(C)]` and explicit padding so the
/// layout is identical on every target.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub magic: u32,
    pub format_version: u16,
    pub attn: AttnKind,
    pub quant: QuantScheme,

    pub shape: ModelShape,

    // --- Sections ---
    /// Buffer table + arena size. Read before any allocation.
    pub memory_plan: SectionRef,
    /// Flat op list, executed in order.
    pub tape: SectionRef,
    /// Per-tensor descriptors (offset, shape, scales) into `weights`.
    pub tensor_table: SectionRef,
    /// Weight bytes. Mapped, never parsed.
    pub weights: SectionRef,
    /// MoE expert index: one entry per (layer, expert) -> page-aligned range.
    /// Empty for dense models.
    pub expert_index: SectionRef,
    /// Tokenizer vocab and merges. Self-contained so no Python at runtime.
    pub tokenizer: SectionRef,
    /// Free-form metadata (model name, provenance, compiler version).
    pub metadata: SectionRef,

    /// BLAKE3-style digest of everything after the header. Verified lazily,
    /// not on the cold-start path.
    pub content_digest: [u8; 32],

    /// Behavioural flags: see [`flags`]. These are facts about the model
    /// that change the arithmetic and cannot be derived from the shape,
    /// so they travel in the artifact instead of being inferred at run
    /// time from the model's name.
    pub flags: u32,

    /// Reserved, must be zero. Lets older readers reject files that
    /// reuse it. Taken from the former 24-byte reserve, so the header
    /// layout and size are unchanged.
    pub _reserved: [u8; 12],
}

/// Why an artifact was rejected. Every path returns a reason, never a panic:
/// the runtime is handed untrusted bytes from disk.
#[derive(Debug, PartialEq, Eq)]
pub enum HeaderError {
    TooSmall {
        got: usize,
    },
    BadMagic {
        got: u32,
    },
    UnsupportedVersion {
        got: u16,
    },
    /// A section runs past the end of the file.
    SectionOutOfBounds {
        name: &'static str,
        end: u64,
        file_len: u64,
    },
    /// A section is not aligned, so it cannot be mapped directly.
    SectionMisaligned {
        name: &'static str,
        offset: u64,
    },
    /// Two sections overlap.
    SectionOverlap {
        a: &'static str,
        b: &'static str,
    },
    ReservedNotZero,
    /// A float shape field that is zero, negative or not finite --
    /// rope_theta or rms_eps, either of which produces NaN rather than
    /// a wrong number.
    ImplausibleConstant {
        field: &'static str,
        /// The raw bits: f32 is not Eq, and a NaN is exactly what this
        /// variant exists to report.
        bits: u32,
    },
    /// Shape field that would cause an overflow or a zero-sized model.
    ImplausibleShape {
        field: &'static str,
        value: u32,
    },
}

impl Header {
    /// All sections, named, for validation and diagnostics.
    pub fn sections(&self) -> [(&'static str, SectionRef); 7] {
        [
            ("memory_plan", self.memory_plan),
            ("tape", self.tape),
            ("tensor_table", self.tensor_table),
            ("weights", self.weights),
            ("expert_index", self.expert_index),
            ("tokenizer", self.tokenizer),
            ("metadata", self.metadata),
        ]
    }

    /// Validate against the real file length before trusting any offset.
    ///
    /// This runs on the cold-start path, so it touches only the header: no
    /// hashing, no walking the tape. Deep verification is a separate opt-in.
    pub fn validate(&self, file_len: u64) -> Result<(), HeaderError> {
        if self.magic != MAGIC {
            return Err(HeaderError::BadMagic { got: self.magic });
        }
        if self.format_version != FORMAT_VERSION {
            return Err(HeaderError::UnsupportedVersion {
                got: self.format_version,
            });
        }
        // A zero here is not a valid model: rope_theta 0 divides by
        // zero in the angle, and eps 0 makes RMSNorm blow up on a
        // zero row. Catching it at load is better than a silent NaN.
        if self.shape.rope_theta <= 0.0 || !self.shape.rope_theta.is_finite() {
            return Err(HeaderError::ImplausibleConstant {
                field: "rope_theta",
                bits: self.shape.rope_theta.to_bits(),
            });
        }
        if self.shape.rms_eps <= 0.0 || !self.shape.rms_eps.is_finite() {
            return Err(HeaderError::ImplausibleConstant {
                field: "rms_eps",
                bits: self.shape.rms_eps.to_bits(),
            });
        }
        if self._reserved != [0u8; 12] {
            return Err(HeaderError::ReservedNotZero);
        }

        // Shape sanity. These guard the arithmetic in kv_bytes_per_token and
        // in the planner, which would otherwise overflow on hostile input.
        let s = &self.shape;
        for (name, v) in [
            ("n_layers", s.n_layers),
            ("d_model", s.d_model),
            ("n_heads", s.n_heads),
            ("n_kv_heads", s.n_kv_heads),
            ("head_dim", s.head_dim),
            ("vocab_size", s.vocab_size),
            ("max_seq_len", s.max_seq_len),
        ] {
            if v == 0 || v > (1 << 24) {
                return Err(HeaderError::ImplausibleShape {
                    field: name,
                    value: v,
                });
            }
        }
        if s.n_kv_heads > s.n_heads {
            return Err(HeaderError::ImplausibleShape {
                field: "n_kv_heads",
                value: s.n_kv_heads,
            });
        }
        if s.n_experts_active > s.n_experts {
            return Err(HeaderError::ImplausibleShape {
                field: "n_experts_active",
                value: s.n_experts_active,
            });
        }

        let secs = self.sections();

        for (name, sec) in secs {
            if sec.is_empty() {
                continue;
            }
            if sec.offset % SECTION_ALIGN != 0 {
                return Err(HeaderError::SectionMisaligned {
                    name,
                    offset: sec.offset,
                });
            }
            // Checked arithmetic: offset + len must not wrap.
            let end = sec
                .offset
                .checked_add(sec.len)
                .ok_or(HeaderError::SectionOutOfBounds {
                    name,
                    end: u64::MAX,
                    file_len,
                })?;
            if end > file_len {
                return Err(HeaderError::SectionOutOfBounds {
                    name,
                    end,
                    file_len,
                });
            }
        }

        // Overlap check. Seven sections, so the quadratic scan is free.
        for i in 0..secs.len() {
            for j in (i + 1)..secs.len() {
                let (na, a) = secs[i];
                let (nb, b) = secs[j];
                if a.is_empty() || b.is_empty() {
                    continue;
                }
                if a.offset < b.end() && b.offset < a.end() {
                    return Err(HeaderError::SectionOverlap { a: na, b: nb });
                }
            }
        }

        Ok(())
    }
}
