//! Binding an artifact's tape to GPU offsets.
//!
//! `run` and `serve` must bind a model identically. A field one path
//! reads and the other does not is exactly how Metal diverged from CUDA
//! three times already: the dense down_proj was never bound, the
//! attention biases were ignored, and the embedding table was read at
//! the wrong layout. This is that walk, written once, so the two paths
//! cannot drift apart.

use zeru_format::tape::{OpKind, TensorDesc};
use crate::artifact::Artifact;

/// Byte offsets of one quantised tensor within the weights buffer.
#[derive(Clone, Copy)]
pub struct Bound {
    /// Offset of the learned additive bias, or 0 when absent.
    pub bias: u64,
    pub w: u64,
    pub s: u64,
    pub b: u64,
    pub rows: u32,
    pub cols: u32,
}

pub fn bind(t: &TensorDesc) -> Bound {
    Bound {
        bias: 0,
        w: t.data_offset,
        s: t.scales_offset,
        b: t.biases_offset,
        rows: t.rows,
        cols: t.cols,
    }
}

pub struct LayerBind {
    pub norm1: u64,
    pub norm2: u64,
    // 0 when the family has no q/k norm. The compiler decides; the
    // runtime only applies what the artifact carries.
    pub q_norm: u64,
    pub k_norm: u64,
    pub q: Bound,
    pub k: Bound,
    pub v: Bound,
    pub o: Bound,
    pub router: Bound,
    pub gate: Bound,
    pub up: Bound,
    pub down: Bound,
    pub norm_topk: u32,
    // Gemma 2/3's sandwich norms. 0 on every other family, which is
    // what `sandwich` below keys off -- the runtime never asks what
    // model this is, only what the artifact carries.
    pub pre_ffn: u64,
    pub post_ffn: u64,
}

/// Everything the decode loop needs from the tape.
pub struct Binding {
    pub layers: Vec<LayerBind>,
    pub embed: Bound,
    pub embed_f16: bool,
    pub head: Bound,
    pub final_norm: u64,
    /// True when the FFN uses GeLU (Gemma) rather than SiLU.
    pub dense_gelu: bool,
}

/// Walk the tape once, collecting every layer's tensor offsets.
///
/// The tape is already in execution order, so this is a single pass
/// with no name lookups.
pub fn walk(art: &Artifact) -> Binding {
    let mut embed: Option<Bound> = None;
    let mut embed_f16 = false;
    // q/k/v additive biases, when the model has them.
    let mut pending_bias: (u64, u64, u64) = (0, 0, 0);
    let mut dense_gelu = false;
    let mut head: Option<Bound> = None;
    let mut final_norm = 0u64;
    let mut pending: Vec<(u64, Bound, Bound, Bound)> = Vec::new(); // norm1,q,k,o
    let mut pending_qk: (u64, u64) = (0, 0);
    // Gemma 2/3's pre- and post-feedforward norms, carried on a
    // Prefetch marked imm=3 because no op has three spare tensor slots.
    let mut pend_ffn_norms: (u64, u64) = (0, 0);
    let mut layers: Vec<LayerBind> = Vec::new();
    let mut cur_v: Option<Bound> = None;

    for op in art.ops() {
        let t = |i: usize| art.tensor(op.tensors[i]).expect("tensor id in range");
        match op.kind {
            OpKind::Embed => {
                // Zero scales means the table was left in full
                // precision -- the artifact says which, so the
                // runtime never has to guess the model family.
                embed_f16 = t(0).scales_len == 0;
                embed = Some(bind(t(0)));
            }
            OpKind::AttnQkv => {
                pending.push((
                    t(0).data_offset,
                    bind(t(1)),
                    bind(t(2)),
                    Bound {
                        bias: 0,
                        w: 0,
                        s: 0,
                        b: 0,
                        rows: 0,
                        cols: 0,
                    },
                ));
            }
            // `imm` says which Prefetch this is. Treating every one as
            // the q/k norms left a dense model's down_proj unbound --
            // offset zero, so the FFN read whatever is at the start of
            // the weights section. Attention matched CUDA exactly and
            // the residual did not, which is what pointed here.
            // imm=2: Qwen2's learned q/k/v biases. They do not fit in
            // AttnQkv's three tensor slots, so they ride here. Metal
            // ignored `imm` entirely and treated every Prefetch as the
            // q/k norms, so these were dropped -- finite output, wrong
            // activations, no complaint.
            // imm=3: Gemma 2/3's feedforward norms.
            OpKind::Prefetch if op.imm == 3 => {
                pend_ffn_norms = (t(0).data_offset, t(1).data_offset);
            }
            OpKind::Prefetch if op.imm == 2 => {
                pending_bias = (
                    art.tensor(op.tensors[0])
                        .map(|x| x.data_offset)
                        .unwrap_or(0),
                    art.tensor(op.tensors[1])
                        .map(|x| x.data_offset)
                        .unwrap_or(0),
                    art.tensor(op.tensors[2])
                        .map(|x| x.data_offset)
                        .unwrap_or(0),
                );
            }
            OpKind::Prefetch if op.imm == 1 => {
                let l = layers.last_mut().expect("FfnDense before its Prefetch");
                l.down = bind(t(0));
            }
            OpKind::Prefetch => {
                // Carries q/k norm offsets, or INVALID when absent.
                let qn = art
                    .tensor(op.tensors[0])
                    .map(|x| x.data_offset)
                    .unwrap_or(0);
                let kn = art
                    .tensor(op.tensors[1])
                    .map(|x| x.data_offset)
                    .unwrap_or(0);
                pending_qk = (qn, kn);
            }
            OpKind::AttnCore => cur_v = Some(bind(t(0))),
            OpKind::AttnOut => {
                if let Some(last) = pending.last_mut() {
                    last.3 = bind(t(0));
                }
            }
            OpKind::MoeRoute => {
                let (n1, q, k, o) = pending.pop().expect("AttnQkv before MoeRoute");
                layers.push(LayerBind {
                    norm1: n1,
                    norm2: t(0).data_offset,
                    q_norm: pending_qk.0,
                    k_norm: pending_qk.1,
                    // The biases arrive on a Prefetch AFTER AttnQkv,
                    // so they are attached here, where all three
                    // projections and all three offsets are known.
                    q: Bound {
                        bias: pending_bias.0,
                        ..q
                    },
                    k: Bound {
                        bias: pending_bias.1,
                        ..k
                    },
                    v: Bound {
                        bias: pending_bias.2,
                        ..cur_v.take().expect("AttnCore before MoeRoute")
                    },
                    o,
                    router: bind(t(1)),
                    gate: Bound {
                        bias: 0,
                        w: 0,
                        s: 0,
                        b: 0,
                        rows: 0,
                        cols: 0,
                    },
                    up: Bound {
                        bias: 0,
                        w: 0,
                        s: 0,
                        b: 0,
                        rows: 0,
                        cols: 0,
                    },
                    down: Bound {
                        bias: 0,
                        w: 0,
                        s: 0,
                        b: 0,
                        rows: 0,
                        cols: 0,
                    },
                    // The flag the artifact carries so the runtime does not
                    // have to know which model family this is.
                    norm_topk: op.imm,
                    pre_ffn: pend_ffn_norms.0,
                    post_ffn: pend_ffn_norms.1,
                });
            }
            // A dense layer: one FFN instead of a stack of experts, and
            // no router. The compiler emits this where a MoE model
            // emits MoeRoute, so a model without experts produced no
            // layers at all here and tripped the count assert below.
            //
            // `down` arrives in the Prefetch that follows, the same way
            // it does for MoE, so it is left zero for now.
            OpKind::FfnDense => {
                // GeLU vs SiLU, carried in the artifact. Gemma is
                // GeLU; running SiLU instead gives individually
                // plausible tokens and collectively degenerate text.
                dense_gelu = op.imm == 1;
                let (n1, q, k, o) = pending.pop().expect("AttnQkv before FfnDense");
                let zero = || Bound {
                    bias: 0,
                    w: 0,
                    s: 0,
                    b: 0,
                    rows: 0,
                    cols: 0,
                };
                layers.push(LayerBind {
                    norm1: n1,
                    norm2: t(0).data_offset,
                    q_norm: pending_qk.0,
                    k_norm: pending_qk.1,
                    // The biases arrive on a Prefetch AFTER AttnQkv,
                    // so they are attached here, where all three
                    // projections and all three offsets are known.
                    q: Bound {
                        bias: pending_bias.0,
                        ..q
                    },
                    k: Bound {
                        bias: pending_bias.1,
                        ..k
                    },
                    v: Bound {
                        bias: pending_bias.2,
                        ..cur_v.take().expect("AttnCore before FfnDense")
                    },
                    o,
                    // No routing: a dense layer has no router tensor.
                    router: zero(),
                    gate: bind(t(1)),
                    up: bind(t(2)),
                    down: zero(),
                    norm_topk: 0,
                    pre_ffn: pend_ffn_norms.0,
                    post_ffn: pend_ffn_norms.1,
                });
            }
            OpKind::MoeExpert => {
                let l = layers.last_mut().expect("MoeRoute before MoeExpert");
                l.gate = bind(t(0));
                l.up = bind(t(1));
                l.down = bind(t(2));
            }
            OpKind::LmHead => {
                final_norm = t(0).data_offset;
                head = Some(bind(t(1)));
            }
            // No catch-all: every OpKind is handled above, so a variant
            // added later becomes a compile error here rather than a
            // silently ignored op. Metal has diverged from CUDA three
            // times already by quietly skipping a tape op.
        }
    }

        Binding {
            layers,
            embed: embed.expect("tape has no Embed op"),
            embed_f16,
            head: head.expect("tape has no LmHead op"),
            final_norm,
            dense_gelu,
        }
    }
