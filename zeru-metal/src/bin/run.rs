//! Generate from a compiled artifact.
//!
//! The checkpoint path spends 8.4 s before the first token: 0.84 s parsing
//! 9,527 tensor descriptors and 7.55 s uploading them one at a time. None
//! of that depends on the prompt.
//!
//! This maps the artifact and binds its whole weights section as one GPU
//! buffer. Tensors become offsets. Startup is an mmap.

use zeru_format::tape::{OpKind, TensorDesc};
use zeru_metal::artifact::Artifact;
use zeru_metal::attention::BEST_THREADS_PER_GROUP as ATTN_T;
use zeru_metal::matmul::BEST_THREADS_PER_GROUP as Q4_T;
use zeru_metal::*;

/// f16 bits to f32, for the trace only. Same arithmetic as the CUDA
/// runtime's, so the two numbers are comparable.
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

/// Byte offsets of one quantised tensor within the weights buffer.
struct Bound {
    /// Offset of the learned additive bias, or 0 when absent.
    bias: u64,
    w: u64,
    s: u64,
    b: u64,
    rows: u32,
    cols: u32,
}

fn bind(t: &TensorDesc) -> Bound {
    Bound {
        bias: 0,
        w: t.data_offset,
        s: t.scales_offset,
        b: t.biases_offset,
        rows: t.rows,
        cols: t.cols,
    }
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
    let tokens: Vec<u32> = a
        .get(2)
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![510, 5347, 273, 6181, 310]);
    let n_new: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);

    let d = Device::new().expect("device");

    // --- cold start ---
    let t_open = std::time::Instant::now();
    let art = Artifact::open(path, &d).expect("open artifact");
    let open_us = t_open.elapsed().as_secs_f64() * 1e6;

    let h = *art.header();
    let shape = h.shape;
    eprintln!(
        "artifact: {:.2} GB, {} layers, {}/{} experts, vocab {}",
        art.file_len() as f64 / 1e9,
        shape.n_layers,
        shape.n_experts_active,
        shape.n_experts,
        shape.vocab_size
    );
    eprintln!("  opened and bound in {open_us:.0} us");
    eprintln!("  (checkpoint path: 840000 us parse + 7550000 us upload)");

    let cfg_layers = shape.n_layers as usize;
    let dm = shape.d_model as usize;
    let hd = shape.head_dim as usize;
    let qdim = shape.n_heads as usize * hd;
    let kvdim = shape.n_kv_heads as usize * hd;
    let ffn = shape.ffn_dim as usize;
    // A dense model has no experts. Treating it as ONE expert selected
    // with weight 1 is the same arithmetic, and lets the MoE kernels
    // run unmodified -- one code path to keep correct rather than two.
    // CUDA does the same.
    let is_dense = shape.n_experts == 0;
    let na = if is_dense {
        1
    } else {
        shape.n_experts_active as usize
    };
    let n_experts = shape.n_experts.max(1) as usize;
    let group = shape.quant_group;
    let vocab = shape.vocab_size as usize;

    // Walk the tape once to collect each layer's tensor bindings. The tape
    // is already in execution order, so this is a single pass with no
    // name lookups.
    struct LayerBind {
        norm1: u64,
        norm2: u64,
        // 0 when the family has no q/k norm. The compiler decides; the
        // runtime only applies what the artifact carries.
        q_norm: u64,
        k_norm: u64,
        q: Bound,
        k: Bound,
        v: Bound,
        o: Bound,
        router: Bound,
        gate: Bound,
        up: Bound,
        down: Bound,
        norm_topk: u32,
        // Gemma 2/3's sandwich norms. 0 on every other family, which is
        // what `sandwich` below keys off -- the runtime never asks what
        // model this is, only what the artifact carries.
        pre_ffn: u64,
        post_ffn: u64,
    }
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
    let embed = embed.expect("tape has no Embed op");
    let head = head.expect("tape has no LmHead op");
    assert_eq!(
        layers.len(),
        cfg_layers,
        "tape layer count disagrees with header"
    );

    eprintln!(
        "  tape: {} ops over {} tensors, {} layers bound",
        art.ops().len(),
        art.tensors().len(),
        layers.len()
    );

    // Everything below is the same decode path as `generate`, but reading
    // weights as offsets into one buffer instead of per-tensor buffers.
    let lq = d.compile(Q4_OFFSET_SRC).unwrap();
    let ld = d.compile(DECODE_SRC).unwrap();
    let la = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let lm = d.compile(MODEL_SRC).unwrap();
    let lmoe = d.compile(MOE_OFFSET_SRC).unwrap();
    let lmoe2 = d.compile(MOE_FUSED_SRC).unwrap();
    let p_q4 = d.pipeline(&lq, "q4_mlx_matvec_off").unwrap();
    let p_norm = d.pipeline(&ld, "rmsnorm_off").unwrap();
    let p_router = d.pipeline(&ld, "router_topk").unwrap();
    let p_cast = d.pipeline(&ld, "cast_f32_f16").unwrap();
    let p_accum = d.pipeline(&ld, "accum_scaled").unwrap();
    let p_attn = d.pipeline(&la, "paged_attention").unwrap();
    let p_rope = d.pipeline(&lm, "rope_inplace").unwrap();
    let p_kvw = d.pipeline(&lm, "kv_write").unwrap();
    let p_embed = d.pipeline(&lm, "embed_lookup_off").unwrap();
    let p_embed_f16 = d.pipeline(&lm, "embed_lookup_f16").unwrap();
    let p_argmax = d.pipeline(&lm, "argmax").unwrap();
    // Gemma 2/3: offset-one norm weights, sandwich norms, the sqrt(d_model)
    // embedding scale and the final logit cap. Compiled for every model --
    // the cost is compile time only -- and dispatched only where the
    // artifact's flags say the model needs them.
    let p_norm1 = d.pipeline(&ld, "rmsnorm_off1").unwrap();
    let p_norm_accum = d.pipeline(&ld, "norm_then_accum").unwrap();
    let p_scale_embed = d.pipeline(&ld, "scale_embed").unwrap();
    let p_softcap = d.pipeline(&ld, "softcap_logits").unwrap();
    let p_gu = d.pipeline(&lmoe, "moe_gate_up_off").unwrap();
    let p_dn = d.pipeline(&lmoe, "moe_down_off").unwrap();
    let p_rd = d.pipeline(&lmoe2, "moe_reduce").unwrap();

    let max_ctx = (tokens.len() + n_new + 16) as u32;
    let page = 16u32;
    let pages = max_ctx.div_ceil(page);
    let w = art.weights();

    let x = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let xn = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let tmp = d
        .new_buffer(qdim.max(dm).max(vocab) * 4, Storage::Shared)
        .unwrap();
    let qb = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let kb = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let vb = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let qn = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let kn = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let ao = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let proj = d.new_buffer(dm * 4, Storage::Shared).unwrap();
    let acts = d.new_buffer(na * ffn * 2, Storage::Shared).unwrap();
    let parts = d.new_buffer(na * dm * 4, Storage::Shared).unwrap();
    let rlog = d.new_buffer(n_experts * 4, Storage::Shared).unwrap();
    // Dense: expert 0, weight 1. Written once here rather than by a
    // router that does not exist, so the MoE kernels below run
    // unchanged. Without it both buffers stay zero and every FFN
    // output is scaled by zero -- which is why this path produced a
    // string of zero tokens rather than a crash.
    let (sel, selw) = if is_dense {
        (
            d.buffer_from(&[0u32], Storage::Shared).unwrap(),
            d.buffer_from(&[1.0f32], Storage::Shared).unwrap(),
        )
    } else {
        (
            d.new_buffer(na * 4, Storage::Shared).unwrap(),
            d.new_buffer(na * 4, Storage::Shared).unwrap(),
        )
    };
    let logits = d.new_buffer(vocab * 4, Storage::Shared).unwrap();
    let ntok = d.new_buffer(4, Storage::Shared).unwrap();

    let kvel = pages as usize * page as usize * shape.n_kv_heads as usize * hd;
    let kp: Vec<Buffer> = (0..cfg_layers)
        .map(|_| d.new_buffer(kvel * 2, Storage::Shared).unwrap())
        .collect();
    let vp: Vec<Buffer> = (0..cfg_layers)
        .map(|_| d.new_buffer(kvel * 2, Storage::Shared).unwrap())
        .collect();
    let bt = d
        .buffer_from(&(0..pages).collect::<Vec<u32>>(), Storage::Shared)
        .unwrap();
    let bl = d.new_buffer(4, Storage::Shared).unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OffQ4 {
        w: u64,
        s: u64,
        b: u64,
        /// A learned additive bias on the projection, which Qwen2
        /// carries on q/k/v. A different tensor from `b`, which is the
        /// quantisation bias every matrix has.
        bias: u64,
        rows: u32,
        cols: u32,
        group: u32,
        has_bias: u32,
    }
    let q4 = |bd: &Bound| OffQ4 {
        w: bd.w,
        s: bd.s,
        b: bd.b,
        bias: bd.bias,
        rows: bd.rows,
        cols: bd.cols,
        group,
        has_bias: u32::from(bd.bias != 0),
    };
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OffMoe {
        gw: u64,
        gs: u64,
        gb: u64,
        uw: u64,
        us: u64,
        ub: u64,
        dw: u64,
        ds: u64,
        db: u64,
        d_model: u32,
        ffn_dim: u32,
        group_size: u32,
        n_active: u32,
        e_rows: u32,
        d_rows: u32,
        /// 1 for GeLU, 0 for SiLU. Must match `OffMoe` in the shader
        /// field for field: the host sends one struct, and a field
        /// here and not there shifts everything after it.
        gelu: u32,
    }

    // From the artifact, not assumed. The CUDA side carried the same
    // two literals until today: Qwen2.5 and Qwen3 want a RoPE base of
    // 1e6 where Llama wants 1e4, and three of five models want an
    // epsilon of 1e-6 rather than 1e-5. A wrong constant here keeps
    // the output fluent while getting the arithmetic wrong.
    let stage_stop = std::env::var("ZERU_STAGE").ok();
    let eps = h.shape.rms_eps;
    let theta = h.shape.rope_theta;
    // Behavioural flags ride in the artifact so the runtime never infers
    // the family from a model name.
    use zeru_format::header::flags as hf;
    let sandwich = h.flags & hf::SANDWICH_NORMS != 0;
    // ZERU_WINDOW shrinks the sliding window so the windowed path can be
    // exercised in a short run. Gemma 2's real window is 4096, which a
    // handful of tokens never reaches, leaving the one path the other
    // stages cannot cover untested. Testing only; unset in normal use.
    let win_override: Option<u32> = std::env::var("ZERU_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok());
    let norm_offset_one = h.flags & hf::NORM_OFFSET_ONE != 0;
    let scale_embeddings = h.flags & hf::SCALE_EMBEDDINGS != 0;
    // The norm kernel to use everywhere a plain pre-norm is wanted.
    let p_nrm = if norm_offset_one { &p_norm1 } else { &p_norm };
    // bf16 has 8 exponent and 7 mantissa bits: round-to-nearest-even on
    // the top 16 bits of the f32. The reference computes this scalar in
    // f32 then casts it to the weight dtype, so matching it means
    // rounding here too.
    let embed_scale = {
        let v = (dm as f32).sqrt();
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        f32::from_bits((b + 0x7fff + lsb) & 0xffff_0000)
    };
    let mut out_tokens: Vec<u32> = Vec::new();
    let mut all = tokens.clone();
    let t0 = std::time::Instant::now();

    for step in 0..(tokens.len() + n_new) {
        let pos = step as u32;
        let tok = if step < tokens.len() {
            tokens[step]
        } else {
            *all.last().unwrap()
        };
        // SAFETY: Shared buffer, no GPU work in flight.
        unsafe { *(bl.contents() as *mut u32) = pos + 1 };
        let mut ap =
            AttnParams::new(1, shape.n_heads, shape.n_kv_heads, hd as u32, page, pages)
                .unwrap_or_else(|e| panic!("attention params rejected: {e}"));
        // Constant across layers; the window is not, and is set below.
        ap.softcap = shape.attn_softcap;
        // The softmax denominator is head_dim on every family except the
        // 27B Gemmas, where it is 144 and 168. The artifact carries the
        // value, so the runtime never assumes it equals head_dim.
        ap.scale = 1.0 / shape.attn_scalar.max(1.0).sqrt();

        let cb = d.command_buffer();
        let e = cb.encoder();

        let eb = q4(&embed);
        // A table with no scales was left in full precision, which is
        // what untied embeddings compile to. The artifact says so by
        // recording zero scales, so the runtime does not have to be
        // told which family this is.
        e.set_pipeline(if embed_f16 { &p_embed_f16 } else { &p_embed });
        e.set_buffer(0, w);
        e.set_buffer(1, &x);
        e.set_bytes(2, &eb);
        e.set_bytes(3, &tok);
        e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

        // ZERU_STAGE=<name> runs the forward pass up to that stage,
        // prints the first few values of the buffer it produced, and
        // stops. The same names exist on the CUDA side, so the two
        // can be compared stage by stage: the first that differs is
        // the one at fault, rather than the one guessed at.
        //
        // A whole token is one command buffer here, so a mid-pass
        // read has to end and commit it. That is why this stops
        // rather than continuing -- the alternative is restructuring
        // the encoder for a diagnostic.
        macro_rules! stage {
            ($name:literal, $buf:expr, $len:expr) => {
                if stage_stop.as_deref() == Some($name) {
                    e.end();
                    cb.commit_and_wait();
                    // SAFETY: the buffer is Shared and holds $len f16
                    // values, written by the command buffer that has
                    // just completed.
                    let v: &[u16] =
                        unsafe { core::slice::from_raw_parts($buf.contents() as *const u16, $len) };
                    let n = $len.min(8);
                    let vals: Vec<f32> = v[..n].iter().map(|&b| half_to_f32(b)).collect();
                    eprintln!("  {:<10} {:?}", $name, vals);
                    return;
                }
            };
        }
        // Gemma multiplies the embedding by sqrt(d_model) before the
        // first layer. The flag comes from the artifact.
        if scale_embeddings {
            e.set_pipeline(&p_scale_embed);
            e.set_buffer(0, &x);
            e.set_bytes(1, &(dm as u32));
            e.set_bytes(2, &embed_scale);
            e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
        }
        stage!("embed", x, dm);

        for (li, l) in layers.iter().enumerate() {
            // Gemma 2 alternates windowed and full layers 1:1; Gemma 3
            // runs five windowed then one full. The last layer of each
            // period is the full one, so a layer is windowed unless
            // (li + 1) is a multiple of the period. period 0 -- every
            // other family -- means full attention everywhere.
            ap.window = if shape.sliding_period == 0
                || (li as u32 + 1).is_multiple_of(shape.sliding_period)
            {
                0
            } else {
                win_override.unwrap_or(shape.window)
            };

            e.set_pipeline(p_nrm);
            e.set_buffer(0, &x);
            e.set_buffer(1, w);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &l.norm1);
            e.set_bytes(4, &(dm as u32));
            e.set_bytes(5, &eps);
            e.dispatch((1, 1, 1), (256, 1, 1));
            stage!("norm1", xn, dm);

            for (bd, dst, n) in [(&l.q, &qb, qdim), (&l.k, &kb, kvdim), (&l.v, &vb, kvdim)] {
                let p = q4(bd);
                e.set_pipeline(&p_q4);
                e.set_buffer(0, w);
                e.set_buffer(1, &xn);
                e.set_buffer(2, &tmp);
                e.set_bytes(3, &p);
                e.dispatch((bd.rows as usize, 1, 1), (Q4_T, 1, 1));
                e.set_pipeline(&p_cast);
                e.set_buffer(0, &tmp);
                e.set_buffer(1, dst);
                e.set_bytes(2, &(n as u32));
                e.dispatch((n.div_ceil(256), 1, 1), (256, 1, 1));
            }
            stage!("q", qb, qdim);
            stage!("k", kb, kvdim);
            stage!("v", vb, kvdim);

            // q/k norm, if the artifact carries them. RMSNorm over the FULL
            // projection before the head reshape, matching mlx_lm.
            if l.q_norm != 0 {
                e.set_pipeline(&p_norm);
                e.set_buffer(0, &qb);
                e.set_buffer(1, w);
                e.set_buffer(2, &qn);
                e.set_bytes(3, &l.q_norm);
                e.set_bytes(4, &(qdim as u32));
                e.set_bytes(5, &eps);
                e.dispatch((1, 1, 1), (256, 1, 1));
                e.set_buffer(0, &kb);
                e.set_buffer(2, &kn);
                e.set_bytes(3, &l.k_norm);
                e.set_bytes(4, &(kvdim as u32));
                e.dispatch((1, 1, 1), (256, 1, 1));
            }
            let (qsrc, ksrc) = if l.q_norm != 0 {
                (&qn, &kn)
            } else {
                (&qb, &kb)
            };

            e.set_pipeline(&p_rope);
            e.set_buffer(0, qsrc);
            e.set_bytes(1, &shape.n_heads);
            e.set_bytes(2, &(hd as u32));
            e.set_bytes(3, &pos);
            e.set_bytes(4, &theta);
            e.dispatch(
                ((shape.n_heads as usize * hd / 2).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            e.set_buffer(0, ksrc);
            e.set_bytes(1, &shape.n_kv_heads);
            e.dispatch(
                ((shape.n_kv_heads as usize * hd / 2).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            stage!("rope_q", qsrc, qdim);
            stage!("rope_k", ksrc, kvdim);

            e.set_pipeline(&p_kvw);
            e.set_buffer(0, ksrc);
            e.set_buffer(1, &vb);
            e.set_buffer(2, &kp[li]);
            e.set_buffer(3, &vp[li]);
            e.set_bytes(4, &pos);
            e.set_bytes(5, &page);
            e.set_bytes(6, &shape.n_kv_heads);
            e.set_bytes(7, &(hd as u32));
            e.dispatch((kvdim.div_ceil(256), 1, 1), (256, 1, 1));

            e.set_pipeline(&p_attn);
            e.set_buffer(0, qsrc);
            e.set_buffer(1, &kp[li]);
            e.set_buffer(2, &vp[li]);
            e.set_buffer(3, &bt);
            e.set_buffer(4, &bl);
            e.set_buffer(5, &ao);
            e.set_bytes(6, &ap);
            e.dispatch((1, shape.n_heads as usize, 1), (ATTN_T, 1, 1));
            stage!("attn", ao, qdim);

            let po = q4(&l.o);
            e.set_pipeline(&p_q4);
            e.set_buffer(0, w);
            e.set_buffer(1, &ao);
            e.set_buffer(2, &proj);
            e.set_bytes(3, &po);
            e.dispatch((dm, 1, 1), (Q4_T, 1, 1));

            let one = 1.0f32;
            if sandwich {
                // Gemma 2/3: norm2 normalises the attention OUTPUT, which
                // is then added to the residual -- not the residual on the
                // way in. The MLP input comes from a separate
                // pre-feedforward norm, so these are two distinct norms
                // where every other family has one.
                let off1 = u32::from(norm_offset_one);
                e.set_pipeline(&p_norm_accum);
                e.set_buffer(0, &x);
                e.set_buffer(1, &proj);
                e.set_buffer(2, w);
                e.set_bytes(3, &l.norm2);
                e.set_bytes(4, &(dm as u32));
                e.set_bytes(5, &eps);
                e.set_bytes(6, &off1);
                e.dispatch((1, 1, 1), (256, 1, 1));

                e.set_pipeline(p_nrm);
                e.set_buffer(0, &x);
                e.set_buffer(1, w);
                e.set_buffer(2, &xn);
                e.set_bytes(3, &l.pre_ffn);
                e.set_bytes(4, &(dm as u32));
                e.set_bytes(5, &eps);
                e.dispatch((1, 1, 1), (256, 1, 1));
            } else {
                e.set_pipeline(&p_accum);
                e.set_buffer(0, &x);
                e.set_buffer(1, &proj);
                e.set_bytes(2, &one);
                e.set_bytes(3, &(dm as u32));
                e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

                e.set_pipeline(p_nrm);
                e.set_buffer(0, &x);
                e.set_buffer(1, w);
                e.set_buffer(2, &xn);
                e.set_bytes(3, &l.norm2);
                e.set_bytes(4, &(dm as u32));
                e.set_bytes(5, &eps);
                e.dispatch((1, 1, 1), (256, 1, 1));
            }

            // Routing only where there are experts to route to. A
            // dense model has sel = [0] and selw = [1.0] written once
            // at startup; running the router anyway dispatched over
            // zero experts and overwrote both with whatever the
            // kernel left behind -- a weight of zero, which scaled
            // every FFN output to nothing and produced a string of
            // zero tokens.
            if !is_dense {
                let pr = q4(&l.router);
                e.set_pipeline(&p_q4);
                e.set_buffer(0, w);
                e.set_buffer(1, &xn);
                e.set_buffer(2, &rlog);
                e.set_bytes(3, &pr);
                e.dispatch((shape.n_experts as usize, 1, 1), (Q4_T, 1, 1));

                e.set_pipeline(&p_router);
                e.set_buffer(0, &rlog);
                e.set_buffer(1, &sel);
                e.set_buffer(2, &selw);
                e.set_bytes(3, &shape.n_experts);
                e.set_bytes(4, &(na as u32));
                e.set_bytes(5, &l.norm_topk);
                e.dispatch((1, 1, 1), (64, 1, 1));
            }

            let om = OffMoe {
                gw: l.gate.w,
                gs: l.gate.s,
                gb: l.gate.b,
                uw: l.up.w,
                us: l.up.s,
                ub: l.up.b,
                dw: l.down.w,
                ds: l.down.s,
                db: l.down.b,
                d_model: dm as u32,
                ffn_dim: ffn as u32,
                group_size: group,
                n_active: na as u32,
                e_rows: l.gate.rows,
                d_rows: l.down.rows,
                gelu: u32::from(dense_gelu),
            };
            e.set_pipeline(&p_gu);
            e.set_buffer(0, w);
            e.set_buffer(1, &xn);
            e.set_buffer(2, &sel);
            e.set_buffer(3, &acts);
            e.set_bytes(4, &om);
            e.dispatch((ffn, na, 1), (64, 1, 1));

            e.set_pipeline(&p_dn);
            e.set_buffer(0, w);
            e.set_buffer(1, &acts);
            e.set_buffer(2, &sel);
            e.set_buffer(3, &parts);
            e.set_bytes(4, &om);
            e.dispatch((dm.div_ceil(2), na, 1), (32, 1, 1));

            if sandwich {
                // Gemma 2/3 norm the FFN OUTPUT before adding it to the
                // residual, the same shape as the attention side.
                // `moe_reduce` sums the partials straight into the
                // residual, so the norm replaces it here rather than
                // following it. Reading `parts` without the router
                // weights is correct because every sandwich-norm family
                // is dense: one expert, weight 1.0.
                let off1 = u32::from(norm_offset_one);
                e.set_pipeline(&p_norm_accum);
                e.set_buffer(0, &x);
                e.set_buffer(1, &parts);
                e.set_buffer(2, w);
                e.set_bytes(3, &l.post_ffn);
                e.set_bytes(4, &(dm as u32));
                e.set_bytes(5, &eps);
                e.set_bytes(6, &off1);
                e.dispatch((1, 1, 1), (256, 1, 1));
            } else {
                e.set_pipeline(&p_rd);
                let mpr = MoeParams {
                    d_model: dm as u32,
                    ffn_dim: ffn as u32,
                    group_size: group,
                    n_active: na as u32,
                };
                e.set_buffer(0, &parts);
                e.set_buffer(1, &selw);
                e.set_buffer(2, &x);
                e.set_bytes(3, &mpr);
                e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
            }
            stage!("layer", x, dm);
        }

        e.set_pipeline(p_nrm);
        e.set_buffer(0, &x);
        e.set_buffer(1, w);
        e.set_buffer(2, &xn);
        e.set_bytes(3, &final_norm);
        e.set_bytes(4, &(dm as u32));
        e.set_bytes(5, &eps);
        e.dispatch((1, 1, 1), (256, 1, 1));

        let ph = q4(&head);
        e.set_pipeline(&p_q4);
        e.set_buffer(0, w);
        e.set_buffer(1, &xn);
        e.set_buffer(2, &logits);
        e.set_bytes(3, &ph);
        e.dispatch((vocab, 1, 1), (Q4_T, 1, 1));

        // Gemma 2's final-logit cap. Monotone, so argmax is unaffected,
        // but applied anyway so a sampler added later reads the
        // distribution the model was trained to produce.
        if shape.final_softcap != 0.0 {
            e.set_pipeline(&p_softcap);
            e.set_buffer(0, &logits);
            e.set_bytes(1, &(vocab as u32));
            e.set_bytes(2, &shape.final_softcap);
            e.dispatch((vocab.div_ceil(256), 1, 1), (256, 1, 1));
        }

        e.set_pipeline(&p_argmax);
        e.set_buffer(0, &logits);
        e.set_buffer(1, &ntok);
        e.set_bytes(2, &(vocab as u32));
        e.dispatch((1, 1, 1), (256, 1, 1));
        e.end();
        cb.commit_and_wait();

        // ZERU_TRACE_LAYERS prints the residual's RMS after the whole
        // stack, in the same form the CUDA runtime prints it. One
        // number per token, comparable across backends: if they agree
        // the stack agrees and the difference is in the head, and if
        // they do not the search is inside the layers.
        if std::env::var("ZERU_TRACE_LAYERS").is_ok() {
            // SAFETY: x is Shared and holds dm f16 values, written by
            // the command buffer that has just completed.
            let v: &[u16] = unsafe { core::slice::from_raw_parts(x.contents() as *const u16, dm) };
            let n = dm.min(256);
            let r: f32 = (v[..n]
                .iter()
                .map(|&b| {
                    let f = half_to_f32(b);
                    f * f
                })
                .sum::<f32>()
                / n as f32)
                .sqrt();
            eprintln!("    step {step} residual rms: {r:.6}");
        }

        // SAFETY: Shared buffer, GPU work complete.
        let nt: &[u32] = unsafe { ntok.as_slice() };
        if step + 1 >= tokens.len() {
            out_tokens.push(nt[0]);
            all.push(nt[0]);
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "\ngenerated {} tokens in {:.2}s = {:.1} tok/s",
        out_tokens.len(),
        dt,
        out_tokens.len() as f64 / dt
    );
    println!(
        "{}",
        out_tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
}
