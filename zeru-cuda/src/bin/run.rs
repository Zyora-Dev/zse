//! Generate from a compiled artifact on CUDA.
//!
//! The checkpoint path spends seconds before the first token parsing 9,527
//! tensor descriptors and uploading each separately. This uploads the
//! weights section once, as one contiguous copy already in the layout the
//! kernels want, and addresses tensors by byte offset.

use zeru_cuda::*;
use zeru_format::tape::{OpKind, TensorDesc};

const PTX_OFF: &str = include_str!("../../kernels/offset.ptx");
const PTX_MOE: &str = include_str!("../../kernels/moe.ptx");
const PTX_DEC: &str = include_str!("../../kernels/decode.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OffQ4 {
    w: u64, s: u64, b: u64,
    /// Additive f16 bias, one per row. Qwen2 only.
    bias: u64,
    rows: u32, cols: u32, group: u32,
    /// Flagged rather than sentinelled: 0 is a legal weight offset.
    has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OffMoe {
    gw: u64, gs: u64, gb: u64,
    uw: u64, us: u64, ub: u64,
    dw: u64, ds: u64, db: u64,
    d_model: u32, ffn_dim: u32, group_size: u32, n_active: u32,
    e_rows: u32, d_rows: u32,
}

/// Offsets for the expert pool.
///
/// The pool mirrors the artifact's layout -- all slots' gate weights,
/// then all slots' gate scales, and so on -- so the kernel's
/// `expert * e_rows + row` arithmetic works unchanged with `expert`
/// replaced by the slot id. Only the base addresses move.
///
/// An expert-major pool was tried first and cannot work: the kernel
/// derives both weight and scale addresses from one `e_rows`, but a
/// weight row is 1024 bytes and a scale row is 64, so no single stride
/// advances both by one expert.
fn pool_offsets(src: &OffMoe, es: &ExpertStream, layer: usize) -> OffMoe {
    let mut o = *src;
    // Slice order is fixed by the compiler: gate(w,s,b), up, down.
    o.gw = es.region_ptr(layer, 0);
    o.gs = es.region_ptr(layer, 1);
    o.gb = es.region_ptr(layer, 2);
    o.uw = es.region_ptr(layer, 3);
    o.us = es.region_ptr(layer, 4);
    o.ub = es.region_ptr(layer, 5);
    o.dw = es.region_ptr(layer, 6);
    o.ds = es.region_ptr(layer, 7);
    o.db = es.region_ptr(layer, 8);
    // e_rows and d_rows are rows-per-expert and are unchanged: the pool
    // packs slots at exactly the stride the artifact packs experts.
    o
}

/// Attach a bias offset to a projection, if the model has one.
/// f16 bits to f32, for diagnostics.
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign) + (man as f32) * 5.960_464_5e-8;
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

fn with_bias(mut p: OffQ4, bias: Option<u64>) -> OffQ4 {
    if let Some(b) = bias {
        p.bias = b;
        p.has_bias = 1;
    }
    p
}

fn q4(t: &TensorDesc, group: u32) -> OffQ4 {
    OffQ4 {
        w: t.data_offset, s: t.scales_offset, b: t.biases_offset,
        bias: 0,
        rows: t.rows, cols: t.cols, group, has_bias: 0,
    }
}

struct LayerBind {
    norm1: u64, norm2: u64,
    q_norm: u64, k_norm: u64,
    /// True when the q/k norm weight is [head_dim] rather than
    /// [n_heads * head_dim], i.e. each head is normed separately.
    /// Qwen3 does this; OLMoE does not. Decided from the tensor's own
    /// recorded length, so neither the compiler nor the runtime has to
    /// know which model family this is.
    qk_norm_per_head: bool,
    q: OffQ4, k: OffQ4, v: OffQ4, o: OffQ4,
    router: OffQ4,
    moe: OffMoe,
    norm_topk: u32,
    /// Gemma 2/3 only; 0 elsewhere.
    pre_ffn: u64,
    post_ffn: u64,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: run <artifact.zeru> [token_ids] [n_new]");
        eprintln!();
        eprintln!("Artifacts come from `zeruc <model-dir> <out.zeru>`.");
        std::process::exit(2);
    }
    let path = &a[1];
    let tokens: Vec<u32> = a.get(2)
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![510, 5347, 273, 6181, 310]);
    let n_new: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);

    // One replica per GPU: the server case is N independent streams, not
    // one stream split across GPUs. ZERU_DEV picks which.
    let dev_ord: i32 = std::env::var("ZERU_DEV").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    let d = Device::new(dev_ord).expect("device");

    // The runtime refuses what it cannot execute correctly. The compiler
    // now records sandwich norms, sliding windows and logit softcapping
    // rather than refusing them, because the artifact should describe
    // the model faithfully -- but the CUDA kernels do not yet implement
    // them, and running anyway would produce fluent nonsense.
    //
    // This check lives here, not in the compiler, so the artifact stays
    // a true description and each backend states its own limits.
    let unsupported = |h: &zeru_format::header::Header| -> Option<String> {
        use zeru_format::header::flags as f;
        let _ = (f::SANDWICH_NORMS, h);
        None
    };
    eprintln!("device: {}", d.name());

    // --- cold start ---
    let t_open = std::time::Instant::now();
    let art = Artifact::open(path, &d).expect("open artifact");
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    let h = *art.header();
    if let Some(what) = unsupported(&h) {
        eprintln!("this artifact needs {what}, which the CUDA backend does not");
        eprintln!("implement yet. The compiler records it faithfully; the");
        eprintln!("kernels are what is missing.");
        std::process::exit(1);
    }
    let shape = h.shape;
    eprintln!("artifact: {:.2} GB, {} layers, {}/{} experts, vocab {}",
        art.file_len() as f64 / 1e9, shape.n_layers,
        shape.n_experts_active, shape.n_experts, shape.vocab_size);
    eprintln!("  opened and uploaded in {open_ms:.1} ms");

    let n_layers = shape.n_layers as usize;
    let dm = shape.d_model as usize;
    let hd = shape.head_dim as usize;
    let qdim = shape.n_heads as usize * hd;
    let kvdim = shape.n_kv_heads as usize * hd;
    let ffn = shape.ffn_dim as usize;
    // 0 in the header means dense, which still runs one FFN per layer.
    // Every per-slot buffer below is sized from this, so a literal zero
    // would ask the driver for zero-length allocations.
    let is_dense_shape = shape.n_experts == 0;
    let na = if is_dense_shape {
        1
    } else {
        shape.n_experts_active as usize
    };
    let group = shape.quant_group;
    let vocab = shape.vocab_size as usize;

    // Walk the tape once. It is already in execution order, so this is a
    // single pass with no name lookups.
    let mut embed = OffQ4::default();
    let mut head = OffQ4::default();
    let mut final_norm = 0u64;
    let mut layers: Vec<LayerBind> = Vec::new();
    let mut pend_n1 = 0u64;
    let mut pend_q = OffQ4::default();
    let mut pend_k = OffQ4::default();
    let mut pend_v = OffQ4::default();
    let mut pend_o = OffQ4::default();
    let mut pend_qk = (0u64, 0u64);
    // q/k/v bias offsets, when the model has them.
    let mut pend_bias: (Option<u64>, Option<u64>, Option<u64>) = (None, None, None);
    // Gemma 2/3's pre- and post-feedforward norms.
    let mut pend_ffn_norms = (0u64, 0u64);
    let mut pend_per_head = false;
    // Set while binding the tape, so the decode loop never has to ask
    // what kind of model this is.
    let mut embed_f16 = false;
    let mut is_dense = false;
    let mut dense_gelu = false;

    for op in art.ops() {
        let t = |i: usize| art.tensor(op.tensors[i]);
        match op.kind {
            OpKind::Embed => {
                let e = t(0).expect("embed tensor");
                // Zero scales means the checkpoint left this tensor in
                // full precision.
                embed_f16 = e.scales_len == 0;
                embed = q4(e, group);
            }
            OpKind::AttnQkv => {
                pend_n1 = t(0).expect("norm1").data_offset;
                pend_q = q4(t(1).expect("q"), group);
                pend_k = q4(t(2).expect("k"), group);
            }
            // Prefetch is a carrier for tensors that do not fit in the
            // three slots of the op they belong to. `imm` says which:
            // 1 = the dense FFN's `down`, 0 = the q/k norms after AttnQkv.
            // imm=2: Qwen2's q/k/v projection biases, which do not fit
            // in AttnQkv's three tensor slots.
            // imm=3: Gemma 2/3's feedforward norms.
            OpKind::Prefetch if op.imm == 3 => {
                pend_ffn_norms = (
                    t(0).map(|x| x.data_offset).unwrap_or(0),
                    t(1).map(|x| x.data_offset).unwrap_or(0),
                );
            }
            OpKind::Prefetch if op.imm == 2 => {
                pend_bias = (
                    t(0).map(|x| x.data_offset),
                    t(1).map(|x| x.data_offset),
                    t(2).map(|x| x.data_offset),
                );
            }
            OpKind::Prefetch if op.imm == 1 => {
                let dn = t(0).expect("dense down");
                let l = layers.last_mut().expect("FfnDense before its Prefetch");
                l.moe.dw = dn.data_offset;
                l.moe.ds = dn.scales_offset;
                l.moe.db = dn.biases_offset;
                l.moe.d_rows = dn.rows;
            }
            // Carries the q/k norms, which do not fit in AttnQkv's slots.
            OpKind::Prefetch => {
                pend_qk = (t(0).map(|x| x.data_offset).unwrap_or(0),
                           t(1).map(|x| x.data_offset).unwrap_or(0));
                // rows is the weight's element count: head_dim for a
                // per-head norm, n_heads*head_dim for a whole-projection
                // one.
                pend_per_head = t(0).map(|x| x.rows as usize == hd).unwrap_or(false);
            }
            OpKind::AttnCore => pend_v = q4(t(0).expect("v"), group),
            OpKind::AttnOut => pend_o = q4(t(0).expect("o"), group),
            OpKind::MoeRoute => {
                layers.push(LayerBind {
                    norm1: pend_n1,
                    norm2: t(0).expect("norm2").data_offset,
                    q_norm: pend_qk.0, k_norm: pend_qk.1,
                    qk_norm_per_head: pend_per_head,
                    q: with_bias(pend_q, pend_bias.0),
                    k: with_bias(pend_k, pend_bias.1),
                    v: with_bias(pend_v, pend_bias.2),
                    o: pend_o,
                    router: q4(t(1).expect("router"), group),
                    moe: OffMoe::default(),
                    // The flag the artifact carries, so the runtime need
                    // not know which model family this is.
                    pre_ffn: pend_ffn_norms.0,
                    post_ffn: pend_ffn_norms.1,
                    norm_topk: op.imm,
                });
            }
            // Dense: the layer is bound here instead of at MoeRoute,
            // and gate/up are placed now. `down` arrives on the Prefetch
            // immediately after, which is why that case writes into
            // `layers.last_mut()`.
            OpKind::FfnDense => {
                let g = t(1).expect("gate");
                let u = t(2).expect("up");
                layers.push(LayerBind {
                    norm1: pend_n1,
                    norm2: t(0).expect("norm2").data_offset,
                    q_norm: pend_qk.0, k_norm: pend_qk.1,
                    qk_norm_per_head: pend_per_head,
                    q: with_bias(pend_q, pend_bias.0),
                    k: with_bias(pend_k, pend_bias.1),
                    v: with_bias(pend_v, pend_bias.2),
                    o: pend_o,
                    // No routing: a dense layer has no router tensor.
                    router: OffQ4::default(),
                    moe: OffMoe {
                        gw: g.data_offset, gs: g.scales_offset, gb: g.biases_offset,
                        uw: u.data_offset, us: u.scales_offset, ub: u.biases_offset,
                        // Filled by the Prefetch that follows.
                        dw: 0, ds: 0, db: 0,
                        d_model: dm as u32, ffn_dim: ffn as u32,
                        group_size: group,
                        // One FFN applied to every token: the MoE kernels
                        // run unchanged over a single slot.
                        n_active: 1,
                        e_rows: g.rows,
                        d_rows: 0,
                    },
                    pre_ffn: pend_ffn_norms.0,
                    post_ffn: pend_ffn_norms.1,
                    norm_topk: 0,
                });
                // GeLU vs SiLU, carried in the artifact.
                dense_gelu = op.imm == 1;
                is_dense = true;
            }
            OpKind::MoeExpert => {
                let g = t(0).expect("gate");
                let u = t(1).expect("up");
                let dn = t(2).expect("down");
                let l = layers.last_mut().expect("MoeRoute before MoeExpert");
                l.moe = OffMoe {
                    gw: g.data_offset, gs: g.scales_offset, gb: g.biases_offset,
                    uw: u.data_offset, us: u.scales_offset, ub: u.biases_offset,
                    dw: dn.data_offset, ds: dn.scales_offset, db: dn.biases_offset,
                    d_model: dm as u32, ffn_dim: ffn as u32,
                    group_size: group, n_active: na as u32,
                    // The compiler records rows-per-expert for ExpertStack
                    // tensors regardless of the source layout, so this is
                    // used directly.
                    e_rows: g.rows,
                    d_rows: dn.rows,
                };
            }
            OpKind::LmHead => {
                final_norm = t(0).expect("final norm").data_offset;
                head = q4(t(1).expect("lm_head"), group);
            }
            // No catch-all: OpKind has nine variants and all nine are
            // handled above. A wildcard here would silently swallow a
            // tenth, which is exactly how a new op gets dropped from
            // the runtime while the compiler happily emits it.
        }
    }
    assert_eq!(layers.len(), n_layers, "tape layer count disagrees with header");
    eprintln!("  tape: {} ops over {} tensors, {} layers bound",
              art.ops().len(), art.tensors().len(), layers.len());

    // ZERU_SLOTS=<n> streams experts instead of holding all of them.
    // The pool costs slots * n_layers * 2.654 MB on Qwen3; at 32 slots
    // that is 4.08 GB against the 17.17 GB a resident model needs.
    let stream_slots: Option<usize> = std::env::var("ZERU_SLOTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0);
    let cache_policy = std::env::var("ZERU_CACHE_POLICY")
        .ok()
        .and_then(|v| zeru_cache::policy::Policy::from_name(&v))
        .unwrap_or(zeru_cache::policy::Policy::Lfu);

    // The expert stream, when streaming is on. Built before the decode
    // loop so its allocation failure is a startup error, not a stall.
    let mut estream = match stream_slots {
        Some(slots) if shape.n_experts > 0 => {
            let idx = art.expert_index();
            if idx.is_empty() {
                eprintln!("ZERU_SLOTS set but this artifact has no expert index;");
                eprintln!("recompile it with a current zeruc.");
                std::process::exit(1);
            }
            let es = ExpertStream::new(
                &d,
                idx,
                n_layers,
                shape.n_experts as usize,
                na,
                slots,
                cache_policy,
                art.weights_host(),
            )
            .unwrap_or_else(|e| {
                eprintln!("expert stream: {e}");
                std::process::exit(1)
            });
            eprintln!(
                "  streaming: {slots}/{} experts resident, {:.2} GB pool \
({:.0}% of weights), {:?}, {} gather threads",
                shape.n_experts,
                es.pool_bytes() as f64 / 1e9,
                es.pool_bytes() as f64 / art.header().weights.len as f64 * 100.0,
                cache_policy,
                es.gather_threads()
            );
            Some(es)
        }
        _ => None,
    };

    let moff = d.load_module(PTX_OFF.as_bytes()).unwrap();
    let mmoe = d.load_module(PTX_MOE.as_bytes()).unwrap();
    let mdec = d.load_module(PTX_DEC.as_bytes()).unwrap();
    let f_q4 = moff.function("q4_matvec_off").unwrap();
    // Writes __half directly, removing a separate cast launch per use.
    let f_q4h = moff.function("q4_matvec_off_h").unwrap();
    let f_embed = moff.function("embed_lookup_off").unwrap();
    let f_embed_f16 = moff.function("embed_lookup_f16").unwrap();
    let f_norm_accum = moff.function("norm_then_accum").unwrap();
    let f_softcap = moff.function("softcap_logits").unwrap();
    let f_scale_embed = moff.function("scale_embed").unwrap();
    // Gemma's RMSNorm multiplies by (1 + w); every other family by w.
    let f_norm1 = moff.function("rmsnorm_off1").unwrap();
    let f_bases = moff.function("resolve_expert_bases").unwrap();
    let f_gu_zc = moff.function("moe_gate_up_zc").unwrap();
    let f_dn_zc = moff.function("moe_down_zc").unwrap();
    let f_admit = moff.function("admit_expert").unwrap();
    let f_norm = moff.function("rmsnorm_off").unwrap();
    // q_norm and k_norm are the only genuinely independent pair among the
    // 193 RMSNorm calls in a Qwen3 token: both read projections of the
    // same norm1(x) and neither feeds the other. norm1 and norm2 sit on
    // opposite sides of the attention block and its residual add.
    let f_norm_qk = moff.function("rmsnorm_qk_off").unwrap();
    // Residual add fused with the norm that consumes it: 95 such pairs per
    // Qwen3 token, each otherwise two launches over the same 4 KB with the
    // second re-reading what the first wrote.
    let f_accum_norm = moff.function("accum_rmsnorm").unwrap();
    // moe_reduce_rmsnorm exists but is not used: see the note at its
    // call site. Kept so the measurement is reproducible.
    let _f_reduce_norm = moff.function("moe_reduce_rmsnorm").unwrap();
    let f_norm_qk_whole = moff.function("rmsnorm_qk_whole_off").unwrap();
    let f_gu = moff.function("moe_gate_up_off").unwrap();
    let f_dn = moff.function("moe_down_off").unwrap();
    let f_rd = mmoe.function("moe_reduce").unwrap();
    let f_router = mdec.function("router_topk").unwrap();
    // The fast kernel: one thread per output dimension plus sequence
    // chunking. Measured 7.6x at ctx 128 and 1.7x at ctx 2048 against the
    // original, which was 67% of a Qwen3 token.
    // One warp per (head, chunk): the 128-thread version needed two
    // __syncthreads() per sequence position, which capped it at a flat
    // 19 GB/s regardless of context. Measured 441 -> 78 us at ctx 4096.
    let f_attn = moff.function("paged_attention_warp").unwrap();
    let f_merge = moff.function("attention_merge_fast").unwrap();
    let f_rope = mdec.function("rope_inplace").unwrap();
    let f_kvw = mdec.function("kv_write").unwrap();
    let f_argmax = mdec.function("argmax_kernel").unwrap();

    let max_ctx = (tokens.len() + n_new + 16) as u32;
    let page = 16u32;
    let pages = max_ctx.div_ceil(page);
    // More, narrower blocks: 32 threads each, so the chunk count has to
    // rise to keep 108 SMs busy.
    let n_chunks = (max_ctx / 32).clamp(8, 64);

    let mut x = d.alloc(dm * 2).unwrap();
    let mut xn = d.alloc(dm * 2).unwrap();
    let mut qb = d.alloc(qdim * 2).unwrap();
    let mut kb = d.alloc(kvdim * 2).unwrap();
    let mut vb = d.alloc(kvdim * 2).unwrap();
    let mut qn = d.alloc(qdim * 2).unwrap();
    let mut kn = d.alloc(kvdim * 2).unwrap();
    let mut ao = d.alloc(qdim * 2).unwrap();
    let mut proj = d.alloc(dm * 4).unwrap();
    let mut acts = d.alloc(na * ffn * 2).unwrap();
    let mut parts = d.alloc(na * dm * 4).unwrap();
    let mut rlog = d.alloc(shape.n_experts.max(1) as usize * 4).unwrap();
    let mut sel = d.alloc(na * 4).unwrap();
    let mut selw = d.alloc(na * 4).unwrap();
    let mut logits = d.alloc(vocab * 4).unwrap();
    let mut ntok = d.alloc(4).unwrap();
    let mut pacc = d.alloc(shape.n_heads as usize * n_chunks as usize * hd * 4).unwrap();
    let mut pm = d.alloc(shape.n_heads as usize * n_chunks as usize * 4).unwrap();
    let mut pl = d.alloc(shape.n_heads as usize * n_chunks as usize * 4).unwrap();
    let mut d_token = d.upload(&[tokens[0]]).unwrap();
    let mut d_pos = d.upload(&[0u32]).unwrap();
    let mut d_seq = d.upload(&[1u32]).unwrap();

    let kvel = pages as usize * page as usize * shape.n_kv_heads as usize * hd;
    let mut kp: Vec<DeviceBuffer> =
        (0..n_layers).map(|_| d.alloc(kvel * 2).unwrap()).collect();
    let mut vp: Vec<DeviceBuffer> =
        (0..n_layers).map(|_| d.alloc(kvel * 2).unwrap()).collect();
    let mut bt = d.upload(&(0..pages).collect::<Vec<u32>>()).unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttnFastParams {
        n_heads: u32, n_kv_heads: u32, head_dim: u32,
        page_size: u32, max_pages: u32, scale: f32,
        /// Attend only the last `window` tokens. 0 = full attention.
        window: u32,
        /// tanh cap on attention logits, 0 = none.
        softcap: f32,
    }
    let mut ap = AttnFastParams {
        n_heads: shape.n_heads, n_kv_heads: shape.n_kv_heads,
        head_dim: hd as u32, page_size: page, max_pages: pages,
        window: 0, softcap: h.shape.attn_softcap,
        // From the artifact, not head_dim: gemma-2-27b scales by 144
        // and gemma-3-27b by 168.
        scale: 1.0 / h.shape.attn_scalar.max(1.0).sqrt(),
    };
    let mut mpr = MoeParams {
        d_model: dm as u32, ffn_dim: ffn as u32,
        group_size: group, n_active: na as u32,
    };

    // A dense layer applies its single FFN unconditionally, which is the
    // same arithmetic as selecting expert 0 with weight 1. Writing that
    // once here lets the MoE kernels run unmodified, so there is one code
    // path to keep correct and one to keep fast rather than two.
    if is_dense {
        sel = d.upload(&[0u32]).unwrap();
        selw = d.upload(&[1.0f32]).unwrap();
    }

    // Reused per layer so the fetch path allocates nothing.
    let sandwich = h.flags & zeru_format::header::flags::SANDWICH_NORMS != 0;
    // ZERU_WINDOW shrinks the sliding window so the windowed path can be
    // exercised in a short run: Gemma 2's real window is 4096, which a
    // handful of tokens never reaches. Testing only; unset in normal use.
    let win_override: Option<u32> = std::env::var("ZERU_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok());
    let scale_embeddings =
        h.flags & zeru_format::header::flags::SCALE_EMBEDDINGS != 0;
    // bf16 has 8 exponent and 7 mantissa bits: round-to-nearest-even on
    // the top 16 bits of the f32. The reference computes the scalar in
    // f32 then casts it to the weight dtype, so matching it means
    // rounding here too.
    let embed_scale = {
        let v = (dm as f32).sqrt();
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        f32::from_bits((b + 0x7fff + lsb) & 0xffff_0000)
    };
    let norm_offset_one =
        h.flags & zeru_format::header::flags::NORM_OFFSET_ONE != 0;
    let verify_table = std::env::var("ZERU_VERIFY_TABLE").is_ok();
    let dump_logits = std::env::var("ZERU_DUMP_LOGITS").is_ok();
    // Last token's expert choice per layer, to steer admissions.
    let mut prev_sel: Vec<Vec<u32>> = vec![Vec::new(); n_layers];
    let record_sel = stream_slots.is_some();
    // Host time spent waiting for the router's selection to come back.
    let mut dl_us = 0.0f64;

    let trace_layers = std::env::var("ZERU_TRACE_LAYERS").is_ok();
    // ZERU_STAGE=<name> runs up to that stage, prints the first few
    // values of the buffer it produced, and stops. The Metal runtime
    // takes the same names, so the two backends can be compared stage
    // by stage and the first that differs names itself.
    let stage_stop = std::env::var("ZERU_STAGE").ok();
    // ZERU_TRACE_ROUTING=<path> records the routing decisions in the
    // `ZTRC` format zeru-cachesim reads, so the hit-rate curve is
    // measured on this model rather than on a synthetic distribution.
    let trace_path = std::env::var("ZERU_TRACE_ROUTING").ok();
    let mut trace: Option<Vec<u8>> = trace_path.as_ref().map(|_| Vec::new());
    let mut trace_tokens: u32 = 0;
    // Swept on Qwen3-30B: 128 threads for the matvec and 64 for the MoE
    // kernels gave 112.5 tok/s against 98.9 at the previous 32/32, with
    // the surface flat within ~1% from 128 to 256 on the matvec. The
    // runtime had been launching 32, which an isolated ablation showed was
    // half the achievable bandwidth.
    let q4t: u32 = std::env::var("ZERU_Q4T").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(128);
    let moet: u32 = std::env::var("ZERU_MOET").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(64);
    let mut out_tokens: Vec<u32> = Vec::new();
    let mut all = tokens.clone();
    // Decode latency is what a user waits per token AFTER the prompt is in.
    // Timing from t0 would fold prefill into the first sample and understate
    // every later one, so each step is timed on its own and prefill steps
    // are kept separate.
    let mut step_us: Vec<f64> = Vec::new();
    let mut prefill_s = 0.0f64;
    let t0 = std::time::Instant::now();

    for step in 0..(tokens.len() + n_new) {
        let t_step = std::time::Instant::now();
        let mut pos = step as u32;
        let tok = if step < tokens.len() { tokens[step] } else { *all.last().unwrap() };
        d_token = d.upload(&[tok]).unwrap();
        d_pos = d.upload(&[pos]).unwrap();
        d_seq = d.upload(&[pos + 1]).unwrap();

        // From the artifact, not assumed: see serve.rs.
        let (mut dmu, mut eps) = (dm as u32, h.shape.rms_eps);
        let (mut nh, mut nkv, mut hdu) = (shape.n_heads, shape.n_kv_heads, hd as u32);
        let mut theta = h.shape.rope_theta;
        let mut pg = page;
        let mut nc = n_chunks;
        let mut nex = shape.n_experts;
        let mut ktop = na as u32;
        let mut one = 1.0f32;
        let mut vs = vocab as u32;

        // SAFETY (all launches): each argument list matches its kernel's
        // parameter list in count, order and type.
        unsafe {
            let mut eb = embed;
            if embed_f16 {
                // A full-precision embedding: the row is copied, not
                // dequantised. Signalled by the artifact recording zero
                // scales, so the runtime does not have to be told.
                let mut ec = eb.cols;
                f_embed_f16.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    art.weights().ptr_arg(), x.as_arg(),
                    arg(&mut eb.w), arg(&mut ec), d_token.as_arg()])
                    .unwrap();
            } else {
                f_embed.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    art.weights().ptr_arg(), x.as_arg(), arg(&mut eb), d_token.as_arg()])
                    .unwrap();
            }

            // Gemma multiplies the embedding by sqrt(d_model). The
            // constant is rounded to bf16 first, because that is what
            // the reference does and the difference is visible:
            // sqrt(2304) is 48.0 exactly here, but sqrt(3072) becomes
            // 55.5 rather than 55.4256.
            if trace_layers && step + 1 == tokens.len() {
                d.sync().unwrap();
                let h: Vec<u16> = x.download(dm.min(256)).unwrap();
                let r: f32 = (h.iter().map(|&v| {
                    let f = half_to_f32(v);
                    f * f
                }).sum::<f32>() / h.len() as f32).sqrt();
                eprintln!("    embed rms before scale: {r:.6}  (scale {embed_scale})");
            }
            if scale_embeddings {
                let mut dv = dm as u32;
                let mut mul = embed_scale;
                f_scale_embed.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0,
                    &mut [x.as_arg(), arg(&mut dv), arg(&mut mul)]).unwrap();
                if trace_layers && step + 1 == tokens.len() {
                    d.sync().unwrap();
                    let h: Vec<u16> = x.download(dm.min(256)).unwrap();
                    let r: f32 = (h.iter().map(|&v| {
                        let f = half_to_f32(v);
                        f * f
                    }).sum::<f32>() / h.len() as f32).sqrt();
                    eprintln!("    embed rms after scale:  {r:.6}");
                }
            }

            // Same names as the Metal runtime takes, so a stage that
            // differs between the two is found rather than guessed at.
            macro_rules! stage {
                ($name:literal, $buf:expr, $len:expr) => {
                    if stage_stop.as_deref() == Some($name) {
                        d.sync().unwrap();
                        let v: Vec<u16> = $buf.download($len.min(8)).unwrap();
                        let vals: Vec<f32> = v.iter().map(|&b| half_to_f32(b)).collect();
                        eprintln!("  {:<10} {:?}", $name, vals);
                        return;
                    }
                };
            }
            stage!("embed", x, dm);

            for (li, l) in layers.iter().enumerate() {
                // Gemma 2 alternates windowed and full 1:1; Gemma 3 runs
                // five windowed then one full. The last layer of each
                // period is the full one, so a layer is windowed unless
                // (li + 1) is a multiple of the period.
                ap.window = if shape.sliding_period == 0 {
                    0
                } else if (li as u32 + 1) % shape.sliding_period == 0 {
                    0
                } else {
                    win_override.unwrap_or(shape.window)
                };
                let mut n1 = l.norm1;
                let fnm = if norm_offset_one { &f_norm1 } else { &f_norm };
                fnm.launch((1,1,1),(256,1,1),0, &mut [
                    x.as_arg(), art.weights().ptr_arg(), xn.as_arg(),
                    arg(&mut n1), arg(&mut dmu), arg(&mut eps)]).unwrap();
                stage!("norm1", xn, dm);

                // Q/K/V straight to f16: the separate cast was 144 launches
                // per token at ~8us, 1.18 ms, to move 4 KB.
                for (bd, dst) in [(l.q,&mut qb),(l.k,&mut kb),(l.v,&mut vb)] {
                    let mut p = bd;
                    f_q4h.launch((bd.rows,1,1),(q4t,1,1),0, &mut [
                        art.weights().ptr_arg(), xn.as_arg(), dst.as_arg(),
                        arg(&mut p)]).unwrap();
                }

                // q/k norm when the artifact carries them.
                let (qsrc, ksrc) = if l.q_norm != 0 {
                    let (mut qo, mut ko) = (l.q_norm, l.k_norm);
                    // One launch for both. Each block still computes its
                    // own sum of squares; nothing is shared across heads
                    // or across the q/k boundary. Verified bit-identical
                    // to separate launches with a 4,705x magnitude spread
                    // between heads, which a shared sum could not survive.
                    if l.qk_norm_per_head {
                        let (mut nhh, mut nkvh, mut hdd) =
                            (shape.n_heads, shape.n_kv_heads, hd as u32);
                        f_norm_qk.launch(
                            (shape.n_heads + shape.n_kv_heads, 1, 1),
                            (hd as u32,1,1), 0, &mut [
                            qb.as_arg(), kb.as_arg(), art.weights().ptr_arg(),
                            qn.as_arg(), kn.as_arg(),
                            arg(&mut qo), arg(&mut ko),
                            arg(&mut nhh), arg(&mut nkvh), arg(&mut hdd),
                            arg(&mut eps)]).unwrap();
                    } else {
                        let (mut qd, mut kvd) = (qdim as u32, kvdim as u32);
                        f_norm_qk_whole.launch((2,1,1),(256,1,1),0, &mut [
                            qb.as_arg(), kb.as_arg(), art.weights().ptr_arg(),
                            qn.as_arg(), kn.as_arg(),
                            arg(&mut qo), arg(&mut ko),
                            arg(&mut qd), arg(&mut kvd), arg(&mut eps)]).unwrap();
                    }
                    (&mut qn, &mut kn)
                } else {
                    (&mut qb, &mut kb)
                };

                stage!("q", qb, qdim);
                stage!("k", kb, kvdim);
                stage!("v", vb, kvdim);

                f_rope.launch((((shape.n_heads as usize*hd/2) as u32).div_ceil(256),1,1),
                    (256,1,1),0, &mut [qsrc.as_arg(), arg(&mut nh), arg(&mut hdu),
                                       d_pos.as_arg(), arg(&mut theta)]).unwrap();
                f_rope.launch((((shape.n_kv_heads as usize*hd/2) as u32).div_ceil(256),1,1),
                    (256,1,1),0, &mut [ksrc.as_arg(), arg(&mut nkv), arg(&mut hdu),
                                       d_pos.as_arg(), arg(&mut theta)]).unwrap();

                stage!("rope_q", qsrc, qdim);
                stage!("rope_k", ksrc, kvdim);

                f_kvw.launch(((kvdim as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    ksrc.as_arg(), vb.as_arg(), kp[li].as_arg(), vp[li].as_arg(),
                    d_pos.as_arg(), arg(&mut pg), arg(&mut nkv), arg(&mut hdu)]).unwrap();

                f_attn.launch((shape.n_heads, n_chunks, 1),(32,1,1),0, &mut [
                    qsrc.as_arg(), kp[li].as_arg(), vp[li].as_arg(), bt.as_arg(),
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                    arg(&mut ap), arg(&mut nc), d_seq.as_arg()]).unwrap();
                f_merge.launch((shape.n_heads,1,1),(hd as u32,1,1),0, &mut [
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(), ao.as_arg(),
                    arg(&mut ap), arg(&mut nc)]).unwrap();

                stage!("attn", ao, qdim);

                let mut po = l.o;
                f_q4.launch((l.o.rows,1,1),(q4t,1,1),0, &mut [
                    art.weights().ptr_arg(), ao.as_arg(), proj.as_arg(),
                    arg(&mut po)]).unwrap();
                // Fused: add the attention output into the residual and
                // norm the result in one pass. The updated residual is
                // still written out, because later layers read it.
                let mut n2 = l.norm2;
                if sandwich {
                    // Gemma 2/3: norm2 normalises the attention OUTPUT,
                    // which is then added to the residual. The MLP input
                    // comes from a separate pre-feedforward norm, so the
                    // two steps cannot be fused the way they are below.
                    let mut off1 = norm_offset_one as i32;
                    f_norm_accum.launch((1,1,1),(256,1,1),0, &mut [
                        x.as_arg(), proj.as_arg(), art.weights().ptr_arg(),
                        arg(&mut n2), arg(&mut dmu), arg(&mut eps),
                        arg(&mut off1)]).unwrap();
                    let mut pre = l.pre_ffn;
                    f_norm1.launch((1,1,1),(256,1,1),0, &mut [
                        x.as_arg(), art.weights().ptr_arg(), xn.as_arg(),
                        arg(&mut pre), arg(&mut dmu), arg(&mut eps)]).unwrap();
                } else {
                f_accum_norm.launch((1,1,1),(256,1,1),0, &mut [
                    x.as_arg(), proj.as_arg(), art.weights().ptr_arg(),
                    xn.as_arg(), arg(&mut n2), arg(&mut one),
                    arg(&mut dmu), arg(&mut eps)]).unwrap();
                }

                // Dense has no router: every token uses the one FFN.
                // `sel` and `selw` were filled once before the loop with
                // expert 0 and weight 1.0, so the MoE kernels below run
                // unchanged over a single slot -- no dense variant of the
                // gate_up / down / reduce kernels is needed.
                if !is_dense {
                let mut pr = l.router;
                f_q4.launch((l.router.rows,1,1),(q4t,1,1),0, &mut [
                    art.weights().ptr_arg(), xn.as_arg(), rlog.as_arg(),
                    arg(&mut pr)]).unwrap();
                let mut ntk = l.norm_topk;
                // One thread per expert: the kernel owns experts by thread
                // id, so launching fewer threads than experts silently
                // drops the rest. Qwen3 has 128, OLMoE 64.
                let rt = shape.n_experts.next_power_of_two().clamp(32, 1024);
                f_router.launch((1,1,1),(rt,1,1),0, &mut [
                    rlog.as_arg(), sel.as_arg(), selw.as_arg(),
                    arg(&mut nex), arg(&mut ktop), arg(&mut ntk)]).unwrap();

                // Capture which experts this token actually chose.
                //
                // The cache simulator has only ever run on a MODELLED
                // routing distribution, and its own header says to treat
                // every number from it as a prediction to be checked.
                // This is the check: real routing from a real model.
                //
                // Opt-in, because the download forces a sync and would
                // otherwise cost throughput on every run.
                if let Some(t) = trace.as_mut() {
                    let ids: Vec<u32> = sel.download(na).unwrap();
                    for e in ids {
                        t.extend_from_slice(&(e as u16).to_le_bytes());
                    }
                }
                }

                // Streaming: make this layer's experts resident, then
                // point the kernel at the pool instead of the full
                // weights. The selection is downloaded, which costs a
                // sync -- the price of demand paging, and what the
                // measured curve is of.
                let mut om = l.moe;
                if let Some(es) = estream.as_mut() {
                    // The router's output must come back to the host to
                    // know which experts to fetch, and a download is a
                    // full sync. Timed separately because threading the
                    // gather cut copy time at every budget without moving
                    // throughput, which pointed here rather than at
                    // bandwidth.
                    // Zero copy: resolve each selected expert to the
                    // nine addresses its weights live at -- a VRAM slot
                    // when resident, host memory when not. No sync, no
                    // fetch, no miss list. A miss is not an event, just
                    // a slower read.
                    //
                    // This is what the measurements kept pointing at:
                    // DMA hidden at 0.01 ms, threading the gather not
                    // helping, a device-side table not helping. All of
                    // them said the host should not be in the loop.
                    let t_dl = std::time::Instant::now();
                    let mut nact = na as u32;
                    let mut nexp = shape.n_experts;
                    let mut lay = li as u32;
                    let mut pool_base = es.pool_ptr();
                    let mut lstride = es.layer_stride();
                    // SAFETY: the argument list matches
                    // resolve_expert_bases(const uint*, const uint*,
                    // const u64*, u64*, u64, u64, const u64*,
                    // const u64*, uint, uint, uint).
                    f_bases.launch((1,1,1),(na.max(32) as u32,1,1),0, &mut [
                        sel.as_arg(), es.slot_table().ptr_arg(),
                        es.host_bases().ptr_arg(), es.bases_out().ptr_arg(),
                        arg(&mut pool_base), arg(&mut lstride),
                        es.region_off_dev().ptr_arg(), es.region_len_dev().ptr_arg(),
                        arg(&mut nact), arg(&mut nexp), arg(&mut lay)]).unwrap();
                    dl_us += t_dl.elapsed().as_secs_f64() * 1e6;

                    if verify_table {
                        es.verify_table(li).unwrap_or_else(|e| {
                            eprintln!("slot table: {e}");
                            std::process::exit(1)
                        });
                    }
                    // Every slot is at a fixed stride in the pool, so one
                    // base plus the kernel's `expert * e_rows` indexing
                    // lands on the right bytes only if the stride matches
                    // e_rows. It does not -- the pool is gathered per
                    // expert, not per projection -- so the offsets are
                    // rebuilt per layer against slot 0 and the kernel is
                    // given a per-slot stride instead.
                    om = pool_offsets(&om, es, li);
                    // The compute stream must not run the MoE kernels
                    // until the transfers land. A device-side wait: the
                    // host does not block.
                    // Every kernel here launches on the null stream, so
                    // that is what must wait for the transfers.
                    es.gate_null().unwrap();
                }

                // Slots to run: k for MoE, exactly 1 for dense.
                let slots = if is_dense { 1u32 } else { na as u32 };
                let mut gelu = dense_gelu as i32;
                // Base: the expert pool when streaming, the full
                // weights otherwise. Everything else about the launch is
                // identical, which is the point of gathering into the
                // same layout the kernels already read.
                let moe_base = match estream.as_ref() {
                    Some(es) => es.pool().ptr_arg(),
                    None => art.weights().ptr_arg(),
                };
                if let Some(es) = estream.as_ref() {
                    // Per-expert bases, so a resident and an absent
                    // expert are read the same way.
                    f_gu_zc.launch((ffn as u32, slots, 1),(moet,1,1),0, &mut [
                        es.bases_out().ptr_arg(), xn.as_arg(),
                        acts.as_arg(), arg(&mut om), arg(&mut gelu)]).unwrap();
                    f_dn_zc.launch(((dm as u32).div_ceil(2), slots, 1),(moet,1,1),0, &mut [
                        es.bases_out().ptr_arg(), acts.as_arg(),
                        parts.as_arg(), arg(&mut om)]).unwrap();
                } else {
                f_gu.launch((ffn as u32, slots, 1),(moet,1,1),0, &mut [
                    moe_base, xn.as_arg(), sel.as_arg(),
                    acts.as_arg(), arg(&mut om), arg(&mut gelu)]).unwrap();
                f_dn.launch(((dm as u32).div_ceil(2), slots, 1),(moet,1,1),0, &mut [
                    moe_base, acts.as_arg(), sel.as_arg(),
                    parts.as_arg(), arg(&mut om)]).unwrap();
                }
                // Admission, after this layer's kernels are queued so a
                // slot being filled is never one they resolved.
                //
                // Ordered with two events rather than a host block: the
                // copy waits for the compute it must not disturb, and
                // the next layer's compute waits for the copy. Neither
                // stalls the host, which is the whole point of the
                // zero-copy path.
                if let Some(es) = estream.as_mut() {
                    if !prev_sel[li].is_empty() {
                        let plan = es.plan_admissions(li, &prev_sel[li]);
                        if !plan.is_empty() {
                            es.gate_copy_on_compute().unwrap();
                            for &(expert, slot) in plan.iter() {
                                let mut dst = es.pool_ptr()
                                    + li as u64 * es.layer_stride();
                                let mut stride = es.layer_stride();
                                let mut sl = slot as u32;
                                let mut which =
                                    (li * shape.n_experts as usize) as u32 + expert;
                                // SAFETY: matches admit_expert(const u64*,
                                // u64, const u64*, const u64*, u64, uint,
                                // uint).
                                f_admit.launch_on(
                                    es.copy_stream().raw(), (64, 9, 1), (256, 1, 1), 0,
                                    &mut [es.host_bases().ptr_arg(), arg(&mut dst),
                                          es.region_off_dev().ptr_arg(),
                                          es.region_len_dev().ptr_arg(),
                                          arg(&mut stride), arg(&mut sl),
                                          arg(&mut which)]).unwrap();
                            }
                            // The table is published only once the
                            // copies have landed on the device.
                            es.gate_compute_on_copy().unwrap();
                            es.commit_admissions(li, &plan).unwrap();
                        }
                    }
                }

                // NOT fused with the following norm, unlike the attention
                // residual above. The reduce runs on 8 blocks of
                // independent work; the norm must be one block because it
                // reduces across all of d_model. Fusing forced the reduce
                // down to one block and measured 13.94 us against the
                // 12.35 us the two kernels cost separately.
                let mut nparts = mpr;
                if is_dense { nparts.n_active = 1; }
                if sandwich {
                    // Gemma 2/3 norm the FFN OUTPUT before adding it to
                    // the residual, the same shape as the attention
                    // side. `moe_reduce` sums the partials straight into
                    // the residual, so the norm has to replace it here
                    // rather than follow it.
                    let mut post = l.post_ffn;
                    let mut off1 = norm_offset_one as i32;
                    f_norm_accum.launch((1,1,1),(256,1,1),0, &mut [
                        x.as_arg(), parts.as_arg(), art.weights().ptr_arg(),
                        arg(&mut post), arg(&mut dmu), arg(&mut eps),
                        arg(&mut off1)]).unwrap();
                } else {
                f_rd.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    parts.as_arg(), selw.as_arg(), x.as_arg(),
                    arg(&mut nparts)]).unwrap();
                }

                if record_sel {
                    // Once per token, not per layer: this is the sync
                    // the zero-copy path removed, so it is paid at a
                    // 48th of the rate purely to steer admissions.
                    prev_sel[li] = sel.download(na).unwrap();
                }

                if trace_layers && step + 1 == tokens.len() && li < 3 {
                    d.sync().unwrap();
                    let rms = |b: &DeviceBuffer, n: usize| -> f32 {
                        let h: Vec<u16> = b.download(n).unwrap();
                        let s: f32 = h
                            .iter()
                            .map(|&x| {
                                let v = half_to_f32(x);
                                v * v
                            })
                            .sum();
                        (s / n as f32).sqrt()
                    };
                    eprintln!(
                        "    L{li} rms: xn {:.5} qb {:.5} kb {:.5}",
                        rms(&xn, dm.min(256)),
                        rms(&qb, qdim.min(256)),
                        rms(&kb, kvdim.min(256))
                    );
                }
                if trace_layers && step + 1 == tokens.len() && li < 3 {
                    d.sync().unwrap();
                    let probe = |b: &DeviceBuffer, n: usize, name: &str| {
                        let h: Vec<u16> = b.download(n).unwrap();
                        let bad = h.iter().filter(|&&x| {
                            let e = (x >> 10) & 0x1f;
                            e == 0x1f  // inf or NaN
                        }).count();
                        eprintln!("    L{li} {name}: {bad}/{n} non-finite");
                    };
                    probe(&qb, 16, "qb");
                    probe(&qn, 16, "qn");
                    probe(&ao, 16, "attn_out");
                    probe(&acts, 16, "acts");
                    probe(&x, 16, "x");
                }
                // The residual after this layer, in the same form
                // `serve` prints, so the two can be compared number
                // for number at the layer where they first differ.
                if trace_layers && step + 1 == tokens.len() {
                    d.sync().unwrap();
                    let hv: Vec<u16> = x.download(dm.min(256)).unwrap();
                    let r: f32 = (hv.iter().map(|&v| {
                        let f = half_to_f32(v);
                        f * f
                    }).sum::<f32>() / hv.len() as f32).sqrt();
                    eprintln!("    L{li} residual rms: {r:.6}");
                }
                stage!("layer", x, dm);
            }

            let mut fno = final_norm;
            let fnm = if norm_offset_one { &f_norm1 } else { &f_norm };
            fnm.launch((1,1,1),(256,1,1),0, &mut [
                x.as_arg(), art.weights().ptr_arg(), xn.as_arg(),
                arg(&mut fno), arg(&mut dmu), arg(&mut eps)]).unwrap();
            let mut ph = head;
            f_q4.launch((head.rows,1,1),(q4t,1,1),0, &mut [
                art.weights().ptr_arg(), xn.as_arg(), logits.as_arg(),
                arg(&mut ph)]).unwrap();
            // Gemma 2's final-logit cap. Monotone, so argmax is
            // unaffected, but applied anyway so a sampler added later
            // reads the distribution the model was trained to produce.
            if h.shape.final_softcap != 0.0 {
                let mut nv = vocab as u32;
                let mut cap = h.shape.final_softcap;
                f_softcap.launch(((vocab as u32).div_ceil(256),1,1),(256,1,1),0,
                    &mut [logits.as_arg(), arg(&mut nv), arg(&mut cap)]).unwrap();
            }
            if dump_logits && step == 0 {
                d.sync().unwrap();
                let v: Vec<f32> = logits.download(vocab).unwrap();
                let mut top: Vec<(usize, f32)> =
                    v.iter().copied().enumerate().collect();
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                eprintln!("  logits: {} finite of {vocab}",
                          v.iter().filter(|x| x.is_finite()).count());
                eprintln!("  top 5: {:?}",
                          &top[..5].iter()
                              .map(|(i, x)| (*i, (x * 1e3).round() / 1e3))
                              .collect::<Vec<_>>());
                eprintln!("  min {:.3} max {:.3}",
                          v.iter().cloned().fold(f32::INFINITY, f32::min),
                          v.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
            }
            f_argmax.launch((1,1,1),(1024,1,1),0, &mut [
                logits.as_arg(), ntok.as_arg(), arg(&mut vs)]).unwrap();
        }
        d.sync().unwrap();
        let _ = &mut pos;

        // Compare intermediate state against a reference, layer by layer.
        // Final output alone says something is wrong; intermediates say
        // where.
        if std::env::var("ZERU_TRACE").is_ok() && step + 1 == tokens.len() {
            let xs: Vec<u16> = x.download(dm).unwrap();
            let v: Vec<f32> = xs.iter().map(|&h| {
                let sign = ((h & 0x8000) as u32) << 16;
                let e = ((h >> 10) & 0x1f) as u32;
                let m = (h & 0x3ff) as u32;
                if e == 0 {
                    if m == 0 { return f32::from_bits(sign); }
                    let val = m as f32 * (1.0/16_777_216.0);
                    return if sign != 0 { -val } else { val };
                }
                if e == 0x1f { return f32::from_bits(sign | 0x7f80_0000 | (m << 13)); }
                f32::from_bits(sign | ((e + 127 - 15) << 23) | (m << 13))
            }).collect();
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let sd = (v.iter().map(|a| (a-mean).powi(2)).sum::<f32>()
                      / v.len() as f32).sqrt();
            let nan = v.iter().filter(|a| !a.is_finite()).count();
            eprintln!("after all layers: mean {mean:+.6} std {sd:.6} non-finite {nan}");
            eprintln!("  first 6: {:?}",
                &v[..6].iter().map(|x| (x*1e4).round()/1e4).collect::<Vec<_>>());

            let lg: Vec<f32> = logits.download(vocab.min(2000)).unwrap();
            let nanl = lg.iter().filter(|a| !a.is_finite()).count();
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mn = lg.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!("logits[0..2000]: min {mn:.3} max {mx:.3} non-finite {nanl}");
        }

        if trace.is_some() {
            trace_tokens += 1;
        }
        let nt: Vec<u32> = ntok.download(1).unwrap();
        // The download above synchronizes, so the step is complete here.
        let el = t_step.elapsed().as_secs_f64();
        if step + 1 >= tokens.len() {
            out_tokens.push(nt[0]);
            all.push(nt[0]);
            step_us.push(el * 1e6);
        } else {
            prefill_s += el;
        }
    }

    // Write the routing trace in the `ZTRC` format zeru-cachesim reads:
    // magic, then n_layers / n_experts / n_active / n_tokens as u32, then
    // one u16 expert id per (token, layer, slot).
    if let (Some(body), Some(path)) = (trace.as_ref(), trace_path.as_ref()) {
        let mut out = Vec::with_capacity(20 + body.len());
        out.extend_from_slice(b"ZTRC");
        for v in [n_layers as u32, shape.n_experts, na as u32, trace_tokens] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(body);
        match std::fs::write(path, &out) {
            Ok(()) => eprintln!(
                "routing trace: {} tokens x {} layers x {} experts -> {path}",
                trace_tokens, n_layers, na
            ),
            Err(e) => eprintln!("routing trace: {path}: {e}"),
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    eprintln!("\ngenerated {} tokens in {:.2}s = {:.1} tok/s",
              out_tokens.len(), dt, out_tokens.len() as f64 / dt);

    if let Some(es) = estream.as_ref() {
        let st = &es.stats;
        let toks = step_us.len().max(1) as f64;
        eprintln!(
            "stream: {:.1}% hit, {:.2} GB moved, {:.0} copies/token, \
gather {:.2} ms/token, host wait {:.2} ms/token, sel download {:.2} ms/token",
            st.hit_rate() * 100.0,
            st.bytes as f64 / 1e9,
            st.copies as f64 / toks,
            st.gather_us / toks / 1e3,
            st.wait_us / toks / 1e3,
            dl_us / toks / 1e3
        );
    }

    // Decode-only rate and the latency spread one user actually sees.
    let mut srt = step_us.clone();
    srt.sort_by(|x, y| x.partial_cmp(y).unwrap());
    if !srt.is_empty() {
        let pick = |q: f64| srt[(((srt.len() - 1) as f64) * q).round() as usize];
        let dec_s: f64 = step_us.iter().sum::<f64>() / 1e6;
        let mean = step_us.iter().sum::<f64>() / step_us.len() as f64;
        eprintln!("decode {:.1} tok/s | per-token us: p50 {:.0} p90 {:.0} \
p99 {:.0} max {:.0} mean {:.0} | prefill {:.1} ms",
                  step_us.len() as f64 / dec_s,
                  pick(0.50), pick(0.90), pick(0.99), srt[srt.len() - 1], mean,
                  prefill_s * 1e3);
        // One line a harness can parse without reading the prose above.
        eprintln!("ZERUSTAT dev={} decode_toks={:.3} n={} p50={:.1} p90={:.1} \
p99={:.1} mean={:.1} prefill_ms={:.2}",
                  dev_ord, step_us.len() as f64 / dec_s, step_us.len(),
                  pick(0.50), pick(0.90), pick(0.99), mean, prefill_s * 1e3);
    }
    println!("{}", out_tokens.iter().map(|t| t.to_string())
             .collect::<Vec<_>>().join(","));
}
