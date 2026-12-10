//! Many sequences at once, on one GPU.
//!
//! Separate from `run` on purpose. `run` is the single-sequence engine
//! that produces correct output on five models, and rewriting its loop
//! in place would put that at risk for a measured 1.35x. This shares the
//! same artifact, bindings and kernels, and drives the batched variants
//! instead.
//!
//! What batching buys here is not throughput but **concurrency**: one
//! GPU serving B users at once, each finishing independently, with a
//! finished sequence's slot reusable on the very next step rather than
//! the batch waiting for its slowest member.
//!
//! ```text
//! serve <artifact.zeru> [--batch N] [--tokens N] [--device N]
//! ```

use zeru_cuda::batch::Batch;
use zeru_cuda::http::{self, Request, Serving};
use zeru_format::tokenizer::Tokenizer;
use zeru_cuda::*;
use zeru_format::tape::{OpKind, TensorDesc};

const PTX_OFF: &str = include_str!("../../kernels/offset.ptx");
const PTX_DEC: &str = include_str!("../../kernels/decode.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OffQ4 {
    w: u64,
    s: u64,
    b: u64,
    bias: u64,
    rows: u32,
    cols: u32,
    group: u32,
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

fn q4(t: &TensorDesc, group: u32) -> OffQ4 {
    OffQ4 {
        w: t.data_offset,
        s: t.scales_offset,
        b: t.biases_offset,
        bias: 0,
        rows: t.rows,
        cols: t.cols,
        group,
        has_bias: 0,
    }
}

fn with_bias(mut p: OffQ4, bias: Option<u64>) -> OffQ4 {
    if let Some(b) = bias {
        p.bias = b;
        p.has_bias = 1;
    }
    p
}

struct Layer {
    norm1: u64,
    norm2: u64,
    q_norm: u64,
    /// True when the q/k norm weight is [head_dim] rather than the
    /// whole projection. Qwen3 norms each head separately; OLMoE does
    /// not. Read from the tensor's recorded length.
    qk_per_head: bool,
    k_norm: u64,
    q: OffQ4,
    k: OffQ4,
    v: OffQ4,
    o: OffQ4,
    router: OffQ4,
    moe: OffMoe,
    norm_topk: u32,
    /// Gemma 2/3's pre- and post-feedforward norms. Zero elsewhere.
    pre_ffn: u64,
    post_ffn: u64,
}

/// How many sequences one GEMM block accumulates. Matches
/// GEMM_MAXN in the kernel.
const GEMM_MAXN: u32 = 16;

/// Do every sequence in the batch want the same sampling settings?
///
/// The usual answer is yes -- one client, or several using the
/// defaults -- and that case gets a single launch. A mixed batch falls
/// back to one launch per sequence rather than applying one request's
/// temperature to another's logits.
fn all_same(v: &[zeru_cuda::http::Sampling]) -> bool {
    v.windows(2).all(|w| w[0] == w[1])
}

/// f16 bits to f32, for the trace only.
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

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    page_size: u32,
    max_pages: u32,
    scale: f32,
    window: u32,
    softcap: f32,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = a[1..].iter().filter(|x| !x.starts_with("--")).collect();
    let Some(path) = pos.first() else {
        eprintln!("usage: serve <artifact.zeru> [--batch N] [--tokens N] [--device N]");
        eprintln!();
        eprintln!("  --batch   sequences in flight at once (default 8)");
        eprintln!("  --tokens  tokens each sequence generates (default 64)");
        std::process::exit(2);
    };
    let flag = |n: &str, d: usize| -> usize {
        a.iter()
            .position(|x| x == n)
            .and_then(|i| a.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let width = flag("--batch", 8).max(1);
    let per_seq = flag("--tokens", 64).max(1);
    let dev = flag("--device", 0) as i32;
    // With --port the process serves HTTP until killed; without it, it
    // runs a fixed benchmark and exits. The engine loop is the same.
    let port = a
        .iter()
        .position(|x| x == "--port")
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse::<u16>().ok());
    let serve_forever = port.is_some();
    let prompt_text: Option<String> = a
        .iter()
        .position(|x| x == "--prompt")
        .and_then(|i| a.get(i + 1))
        .cloned();

    let d = Device::new(dev).expect("device");
    eprintln!("device: {}", d.name());

    let art = Artifact::open(path, &d).expect("open artifact");
    let h = *art.header();
    let shape = h.shape;
    let sandwich = h.flags & zeru_format::header::flags::SANDWICH_NORMS != 0;
    let norm_offset_one = h.flags & zeru_format::header::flags::NORM_OFFSET_ONE != 0;
    let scale_embeddings = h.flags & zeru_format::header::flags::SCALE_EMBEDDINGS != 0;
    // bf16 has 8 exponent and 7 mantissa bits: round-to-nearest-even on
    // the top 16 bits of the f32, because the reference computes the
    // scalar in f32 and casts it to the weight dtype.
    let embed_scale = {
        let v = (h.shape.d_model as f32).sqrt();
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        f32::from_bits((b + 0x7fff + lsb) & 0xffff_0000)
    };

    let n_layers = shape.n_layers as usize;
    let dm = shape.d_model as usize;
    let hd = shape.head_dim as usize;
    let ffn = shape.ffn_dim as usize;
    let vocab = shape.vocab_size as usize;
    let group = shape.quant_group.max(1);
    let na = if shape.n_experts == 0 {
        1
    } else {
        shape.n_experts_active as usize
    };
    let qdim = shape.n_heads as usize * hd;
    let kvdim = shape.n_kv_heads as usize * hd;
    let is_dense = shape.n_experts == 0;

    // --- bind the tape -------------------------------------------------
    let mut layers: Vec<Layer> = Vec::with_capacity(n_layers);
    let (mut pn1, mut pq, mut pk, mut pv, mut po) =
        (0u64, OffQ4::default(), OffQ4::default(), OffQ4::default(), OffQ4::default());
    let mut pbias: (Option<u64>, Option<u64>, Option<u64>) = (None, None, None);
    // Prefetch imm=0 carries the q/k norms; AttnQkv.imm says whether
    // they apply; `pqk_head` says whether the weight is per-head
    // (Qwen3) or across the whole projection (OLMoE).
    //
    // These were declared twice -- a tuple here and two singles on the
    // next line -- so the tuple's `pqk` and `pqk_on` were shadowed
    // before first use and only its `pqk_head` survived. Reading the
    // code it looked like one declaration; it was two, with half of
    // one silently dead.
    let mut pqk: (u64, u64) = (0, 0);
    let mut pqk_on = false;
    let mut pqk_head = false;
    let (mut embed, mut final_norm, mut head) = (OffQ4::default(), 0u64, OffQ4::default());
    let mut embed_f16 = false;
    // Gemma 2/3's pre- and post-feedforward norms.
    let mut pffn = (0u64, 0u64);
    let mut dense_gelu = false;
    // ZERU_TRACE_LAYERS prints the residual's RMS after each layer, so
    // a divergence from `run` can be located at the layer that causes
    // it rather than inferred from the tokens that come out.
    let trace_layers = std::env::var("ZERU_TRACE_LAYERS").is_ok();

    for op in art.ops() {
        let t = |i: usize| art.tensor(op.tensors[i]);
        match op.kind {
            OpKind::Embed => {
                let e = t(0).expect("embed");
                embed_f16 = e.scales_len == 0;
                embed = q4(e, group);
            }
            OpKind::AttnQkv => {
                pn1 = t(0).expect("norm1").data_offset;
                pq = q4(t(1).expect("q"), group);
                pk = q4(t(2).expect("k"), group);
                pqk_on = op.imm != 0;
                pqk = (0, 0);
            }
            // imm=0 carries the q/k norms. run.rs applies these; dropping
            // them silently is what made serve disagree at batch 1.
            OpKind::Prefetch if op.imm == 0 => {
                // q/k norms ride here. `rows` is the weight's element
                // count, so head_dim means each head is normed
                // separately -- Qwen3 does, OLMoE does not.
                pqk = (
                    t(0).map(|x| x.data_offset).unwrap_or(0),
                    t(1).map(|x| x.data_offset).unwrap_or(0),
                );
                pqk_on = t(0).is_some();
                pqk_head = t(0).map(|x| x.rows as usize == hd).unwrap_or(false);
            }
            // imm=3: Gemma 2/3's feedforward norms.
            OpKind::Prefetch if op.imm == 3 => {
                pffn = (
                    t(0).map(|x| x.data_offset).unwrap_or(0),
                    t(1).map(|x| x.data_offset).unwrap_or(0),
                );
            }
            OpKind::Prefetch if op.imm == 2 => {
                pbias = (
                    t(0).map(|x| x.data_offset),
                    t(1).map(|x| x.data_offset),
                    t(2).map(|x| x.data_offset),
                );
            }
            OpKind::AttnCore => pv = q4(t(0).expect("v"), group),
            OpKind::AttnOut => po = q4(t(0).expect("o"), group),
            OpKind::MoeRoute | OpKind::FfnDense => {
                let (norm2, router) = if op.kind == OpKind::MoeRoute {
                    (
                        t(0).expect("norm2").data_offset,
                        q4(t(1).expect("router"), group),
                    )
                } else {
                    (t(0).expect("norm2").data_offset, OffQ4::default())
                };
                let moe = if op.kind == OpKind::FfnDense {
                    let g = t(1).expect("gate");
                    let u = t(2).expect("up");
                    OffMoe {
                        gw: g.data_offset, gs: g.scales_offset, gb: g.biases_offset,
                        uw: u.data_offset, us: u.scales_offset, ub: u.biases_offset,
                        dw: 0, ds: 0, db: 0,
                        d_model: dm as u32, ffn_dim: ffn as u32,
                        group_size: group, n_active: 1,
                        e_rows: g.rows, d_rows: 0,
                    }
                } else {
                    OffMoe::default()
                };
                layers.push(Layer {
                    norm1: pn1,
                    norm2,
                    q_norm: if pqk_on { pqk.0 } else { 0 },
                    qk_per_head: pqk_head,
                    k_norm: if pqk_on { pqk.1 } else { 0 },
                    q: with_bias(pq, pbias.0),
                    k: with_bias(pk, pbias.1),
                    v: with_bias(pv, pbias.2),
                    o: po,
                    router,
                    moe,
                    norm_topk: if op.kind == OpKind::MoeRoute { op.imm } else { 0 },
                    pre_ffn: pffn.0,
                    post_ffn: pffn.1,
                });
                // GeLU vs SiLU, carried in the artifact. Gemma is
                // GeLU; running SiLU instead gives tokens that are
                // individually plausible and collectively degenerate.
                if op.kind == OpKind::FfnDense {
                    dense_gelu = op.imm == 1;
                }
            }
            OpKind::Prefetch if op.imm == 1 => {
                let dn = t(0).expect("dense down");
                let l = layers.last_mut().expect("FfnDense before its Prefetch");
                l.moe.dw = dn.data_offset;
                l.moe.ds = dn.scales_offset;
                l.moe.db = dn.biases_offset;
                l.moe.d_rows = dn.rows;
            }
            OpKind::MoeExpert => {
                let (g, u, dn) = (t(0).unwrap(), t(1).unwrap(), t(2).unwrap());
                let l = layers.last_mut().expect("MoeRoute before MoeExpert");
                l.moe = OffMoe {
                    gw: g.data_offset, gs: g.scales_offset, gb: g.biases_offset,
                    uw: u.data_offset, us: u.scales_offset, ub: u.biases_offset,
                    dw: dn.data_offset, ds: dn.scales_offset, db: dn.biases_offset,
                    d_model: dm as u32, ffn_dim: ffn as u32,
                    group_size: group, n_active: na as u32,
                    e_rows: g.rows, d_rows: dn.rows,
                };
            }
            OpKind::LmHead => {
                final_norm = t(0).expect("final norm").data_offset;
                head = q4(t(1).expect("lm_head"), group);
            }
            _ => {}
        }
    }
    assert_eq!(layers.len(), n_layers, "tape layer count disagrees with header");


    // --- kernels --------------------------------------------------------
    let moff = d.load_module(PTX_OFF.as_bytes()).unwrap();
    let mdec = d.load_module(PTX_DEC.as_bytes()).unwrap();
    let f_embed = moff.function("embed_lookup_batch").unwrap();
    let f_embed_f16 = moff.function("embed_lookup_f16_batch").unwrap();
    let f_norm = moff.function("rmsnorm_batch").unwrap();
    let f_norm_heads = moff.function("rmsnorm_heads_batch").unwrap();
    let f_accum = moff.function("accum_rmsnorm_batch").unwrap();
    // The narrow kernel issues a 4-byte weight load per thread and
    // measured ~150 GB/s against a 1607 GB/s roofline. The wide one is
    // the same arithmetic over uint4 loads. Selected by flag until it
    // is measured on the real path.
    let f_qkv = moff.function("q4_qkv_fused").unwrap();
    let f_restride = moff.function("restride_logits").unwrap();
    // Several rows per warp, so each lane has independent loads in
    // flight. The one-row-per-block kernel is latency-bound: 16 bytes
    // per thread in four dependent iterations, measured at 562 GB/s
    // against a 1935 roofline.
    let f_mvrows = moff.function("q4_matvec_rows").unwrap();
    // half2 unpack: same math, half the instructions on the path the
    // SMs are actually saturated by.
    let f_mvh2 = moff.function("q4_matvec_h2").unwrap();
    let use_mvh2 = std::env::var("ZERU_MV_H2").is_ok();
    let mv_rows_per_warp: u32 = 4;
    let use_mvrows = std::env::var("ZERU_MV_ROWS").is_ok();
    let f_mv = if std::env::var("ZERU_WIDE_MV").is_ok() {
        moff.function("q4_matvec_batch_wide").unwrap()
    } else {
        moff.function("q4_matvec_batch_h").unwrap()
    };
    // Same arithmetic, one weight row against many sequences. Decode
    // has one position per sequence and gains nothing; a prefill pass
    // has many positions of one sequence, and there the matvec reads
    // the whole weight row once per position.
    // One block per weight row leaves each block with 2 KB of weights
    // and too little work to saturate memory, which is why the reuse
    // it was written for never showed up. The tiled version covers
    // GEMM_ROWS rows per block and stages activations in shared
    // memory. Behind a flag until measured on the real path.
    let gemm_tiled = std::env::var("ZERU_TILED_GEMM").is_ok();
    let f_gemm = if std::env::var("ZERU_WARPROW_GEMM").is_ok() {
        moff.function("q4_gemm_batch_warprow").unwrap()
    } else if gemm_tiled {
        moff.function("q4_gemm_batch_tiled").unwrap()
    } else {
        moff.function("q4_gemm_batch_h").unwrap()
    };
    // Matches GEMM_ROWS / GEMM_KCHUNK / GEMM_MAXN in the kernel.
    const GEMM_ROWS: u32 = 8;
    const GEMM_KCHUNK: u32 = 512;
    let gemm_warprow = std::env::var("ZERU_WARPROW_GEMM").is_ok();
    let gemm_tiled = gemm_tiled || gemm_warprow;
    // warprow gives each row its own warp, so the block needs exactly
    // GEMM_ROWS warps. The other two kernels divide the row across all
    // threads and keep the original 128.
    let gemm_threads = if gemm_warprow { GEMM_ROWS * 32 } else { 128 };
    let gemm_shmem = if gemm_tiled {
        GEMM_MAXN * GEMM_KCHUNK * 2
    } else {
        0
    };
    let f_attn = moff.function("paged_attention_batch").unwrap();
    let f_merge = moff.function("attention_merge_batch").unwrap();
    let f_gu = moff.function("moe_gate_up_batch").unwrap();
    let f_dn = moff.function("moe_down_batch").unwrap();
    // Tiled FFN: one weight load serves FFN_TILE sequences instead of
    // one. Only valid when every sequence in a tile picked the same
    // expert, which a dense model always satisfies (n_active == 1,
    // expert 0). An MoE batch takes the per-sequence kernels above.
    let f_gu_tile = moff.function("moe_gate_up_tile").unwrap();
    let f_dn_tile = moff.function("moe_down_tile").unwrap();
    // The cuBLAS FFN path: unpack each weight matrix once per layer per
    // step instead of once per sequence, then let NVIDIA's tensor-core
    // GEMM do the matmul. Measured on a dense Mistral-7B FFN: 4.02x at
    // batch 32 and 7.71x at batch 64, and flat in batch where ours is
    // linear. 1.12x at batch 8, which is why it switches on at 16.
    let f_deq = moff.function("q4_dequantise").unwrap();
    let f_actmul = moff.function("ffn_act_mul").unwrap();
    let f_widen = moff.function("widen_f16_f32").unwrap();
    // Matches FFN_TILE in the kernel, measured at 4 -- see the table
    // there. Keep the two in step.
    const FFN_TILE: u32 = 4;
    let f_rd = moff.function("moe_reduce_batch").unwrap();
    let f_norm_accum = moff.function("norm_then_accum_batch").unwrap();
    let f_scale_embed = moff.function("scale_embed_batch").unwrap();
    let f_softcap = moff.function("softcap_logits").unwrap();
    let f_rope = mdec.function("rope_batch").unwrap();
    let f_router = mdec.function("router_topk_batch").unwrap();
    let f_argmax = mdec.function("argmax_batch").unwrap();
    let f_sample_dev = mdec.function("sample_batch_dev").unwrap();

    // --- buffers, all width-strided -------------------------------------
    let b = width;
    // dlopen, not a link: libcublas is a toolkit package where libcuda
    // ships with the driver, so absence means the existing kernels
    // rather than a binary that will not start.
    let cublas = zeru_cuda::cublas::Cublas::new();
    // Three f16 scratch matrices, reused every layer. 235 MB on a 7B.
    // Only allocated when the path can actually run.
    // Where the cuBLAS path starts paying. The dequantise is per layer
    // per step and flat in batch, so it is amortised over more rows as
    // the batch grows; below the crossover the old kernel wins. The
    // crossover is measured, not assumed. Mistral-7B on an A100, this
    // path against the FMA kernel, 64 tokens per sequence:
    //
    //   batch    old   cuBLAS   gain
    //       1  121.9     42.6   0.34x
    //       2  157.2     82.3   0.52x
    //       4  204.2    161.3   0.78x
    //       8  230.9    308.5   1.33x
    //      12  242.2    448.5   1.85x
    //      16  245.8    582.1   2.36x
    //
    // Re-measured after the lm_head moved to cuBLAS, which changed the
    // arithmetic this crossover depends on:
    //
    //   batch    old   cuBLAS   gain
    //       1  119.5     41.1   0.34x
    //       2  155.5     79.6   0.51x
    //       4  204.9    157.8   0.77x
    //       6  225.4    232.8   1.03x
    //       8  235.9    309.2   1.31x
    //
    // Then FFN_TILE moved from 16 to 1 and it moved again:
    //
    //   batch  no_cuBLAS  cuBLAS   gain
    //       2      136.7    79.1   0.57x
    //       4      149.0   156.7   1.05x
    //       5      149.7   194.3   1.29x
    //       6      151.8   231.1   1.52x
    //       8      154.6   307.4   1.98x
    //
    // Then FFN_TILE was re-measured on the FMA path alone and moved
    // 1 -> 4, which made that path much stronger at low batch and
    // moved this again:
    //
    //   batch    FMA   cuBLAS   better
    //       3  212.2    118.8   FMA
    //       4  232.1    157.8   FMA
    //       5  214.8    195.1   FMA
    //       6  230.3    231.7   cuBLAS
    //       8  249.4    307.1   cuBLAS
    //
    // So 6. It was 16, then 8, then 6, then 4, now 6 again -- every
    // move came from a change elsewhere in the step, not from a
    // better guess. Re-measure it after any change to the step.
    // Below the crossover the per-layer unpack is not amortised over
    // enough rows and the old kernel wins; the gate keeps it. This
    // number moves whenever the work per step changes, so it is worth
    // re-measuring after any change of that kind rather than trusting
    // the comment above it.
    let cublas_min: u32 = std::env::var("ZERU_CUBLAS_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let use_cublas = cublas.is_some()
        && is_dense
        && b >= cublas_min as usize
        && std::env::var("ZERU_NO_CUBLAS").is_err();
    // One more scratch for the attention projections. q, k, v and o
    // are all per layer like the FFN, so the same unpack-once argument
    // applies; the lm_head is not -- it runs once per step against a
    // 262 MB matrix, so unpacking it would cost more than it saves.
    // One scratch PER projection, not one shared by all four. The FFN
    // path gives each matrix its own and is correct; this one shared a
    // buffer across q, k, v and o and diverged at batch >= 16.
    //
    // Each is sized for ITS OWN matrix, not for the largest of the
    // four. k and v are n_kv_heads wide -- 1024 against q's 4096 on a
    // Mistral -- so a uniform proj_max charged every grouped-query
    // model four times its widest projection. Serving in less memory
    // is the point of this engine, and 96 MB of that was padding.
    let (sc_p, sc_pk, sc_pv, sc_po) = if use_cublas {
        (
            Some(d.alloc(qdim * dm * 2).unwrap()),
            Some(d.alloc(kvdim * dm * 2).unwrap()),
            Some(d.alloc(kvdim * dm * 2).unwrap()),
            Some(d.alloc(dm * qdim * 2).unwrap()),
        )
    } else {
        (None, None, None, None)
    };
    // The lm_head through cuBLAS too. It was excluded on the
    // reasoning that it runs once per step against a large matrix so
    // unpacking would cost more than it saves -- an estimate, never
    // measured, and wrong for a big vocabulary. Qwen3's head is 297 MB
    // against Mistral's 64, and its measured per-sequence cost is 3.6x
    // Mistral's with otherwise identical head geometry.
    let sc_h = if use_cublas {
        Some(d.alloc(vocab * dm * 2).unwrap())
    } else {
        None
    };
    // No sc_d: `down` is unpacked into sc_g after gate is spent.
    let (sc_g, sc_u, ffn_g, ffn_u, ffn_h) = if use_cublas {
        (
            Some(d.alloc(ffn * dm * 2).unwrap()),
            Some(d.alloc(ffn * dm * 2).unwrap()),
            Some(d.alloc(b * ffn * 2).unwrap()),
            Some(d.alloc(b * ffn * 2).unwrap()),
            Some(d.alloc(b * ffn * 2).unwrap()),
        )
    } else {
        (None, None, None, None, None)
    };
    if use_cublas {
        // Name every site that is actually on. A bisect that cannot
        // see which switches took effect produces contradictions --
        // "qkv alone fails, o alone fails, qkv+o passes" -- that look
        // like an engine fault and are a harness fault.
        eprintln!(
            "  cuBLAS active (batch {b} >= {cublas_min}): ffn={} qkv={} o={}",
            std::env::var("ZERU_NO_CUBLAS_FFN").is_err(),
            std::env::var("ZERU_NO_CUBLAS_QKV").is_err(),
            std::env::var("ZERU_NO_CUBLAS_O").is_err(),
        );
    }

    let page = 16u32;
    // Context per sequence: prompt plus generation, not the --tokens
    // flag alone. Sizing this from --tokens gave every sequence an
    // 80-token budget whatever the prompt, so a long prompt overran
    // its pages, retired as OutOfPages, and the client got a short
    // reply to a truncated prompt with no error at all.
    //
    // The artifact records what the model can attend to; the pool is
    // sized for that, bounded by what the KV cache can afford, so a
    // request is refused with a reason rather than quietly cut.
    let max_ctx = {
        let model_ctx = h.shape.max_seq_len.max(per_seq as u32 + 16);
        let want = std::env::var("ZERU_MAX_CTX")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(model_ctx);
        // One token of KV costs 2 (K and V) x n_kv_heads x head_dim x
        // 2 bytes, per layer. Hold the cache under a budget rather
        // than allocating whatever the model's maximum implies: a
        // 32k-context model at batch 8 would ask for far more than the
        // weights.
        let per_token = 2 * shape.n_kv_heads as usize * hd * 2 * n_layers;
        let budget = std::env::var("ZERU_KV_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(8.0);
        let affordable = ((budget * 1e9) as usize / (per_token * b)).max(256) as u32;
        want.min(affordable).max(per_seq as u32 + 16)
    };
    let pages_per_seq = max_ctx.div_ceil(page);
    let total_pages = pages_per_seq * b as u32;

    let x = d.alloc(b * dm * 2).unwrap();
    let xn = d.alloc(b * dm * 2).unwrap();
    let qb = d.alloc(b * qdim * 2).unwrap();
    let kb = d.alloc(b * kvdim * 2).unwrap();
    let vb = d.alloc(b * kvdim * 2).unwrap();
    let qn = d.alloc(b * qdim * 2).unwrap();
    let kn = d.alloc(b * kvdim * 2).unwrap();
    let ao = d.alloc(b * qdim * 2).unwrap();
    // The attention output projection's f16 result, before widening.
    let oh = d.alloc(b * dm * 2).unwrap();
    let proj = d.alloc(b * dm * 4).unwrap();
    let acts = d.alloc(b * na * ffn * 2).unwrap();
    let parts = d.alloc(b * na * dm * 4).unwrap();
    // Two buffers: the matvec writes __half, router_topk_batch reads
    // const float*. Reading f16 bits as f32 gave logits in
    // [-0.014, 0.000] -- small enough to look plausible, which is why
    // the selections looked sane while being arbitrary.
    let rlog_h = d.alloc(b * shape.n_experts.max(1) as usize * 2).unwrap();
    let rlog = d.alloc(b * shape.n_experts.max(1) as usize * 4).unwrap();
    let sel = d.alloc(b * na * 4).unwrap();
    let selw = d.alloc(b * na * 4).unwrap();
    // Two buffers: the matvec writes f16, the sampler reads f32, and
    // widening in place would overwrite the source -- an f32 write at
    // index i lands on f16 elements 2i and 2i+1.
    let logits_h = d.alloc(b * vocab * 2).unwrap();
    // The lm_head GEMM writes [n][rows] packed; when rows < vocab
    // (a padded vocabulary) it lands here and is re-strided into
    // logits_h, which everything downstream reads at stride vocab.
    let logits_p = d.alloc(b * vocab * 2).unwrap();
    let logits = d.alloc(b * vocab * 4).unwrap();
    let out_tok = d.alloc(b * 4).unwrap();
    // One uniform draw per sequence per step. Generated on the host so
    // a seed reproduces exactly, which a device-side RNG keyed by
    // launch order would not.
    let d_uniform = d.alloc(b * 4).unwrap();
    // Per-slot sampling settings, read by the captured sampler:
    // [temperature, top_k, top_p] x batch.
    let d_params = d.alloc(b * 3 * 4).unwrap();
    let d_tokens = d.alloc(b * 4).unwrap();
    let d_pos = d.alloc(b * 4).unwrap();
    let d_lens = d.alloc(b * 4).unwrap();
    let d_tables = d.alloc(b * pages_per_seq as usize * 4).unwrap();

    let n_chunks = (max_ctx / 32).clamp(4, 32);
    let pacc = d
        .alloc(b * shape.n_heads as usize * n_chunks as usize * hd * 4)
        .unwrap();
    let pm = d.alloc(b * shape.n_heads as usize * n_chunks as usize * 4).unwrap();
    let pl = d.alloc(b * shape.n_heads as usize * n_chunks as usize * 4).unwrap();

    let kvel = total_pages as usize * page as usize * shape.n_kv_heads as usize * hd;
    // Zeroed, because cuMemAlloc does not. Attention reads every
    // position up to a sequence's length, so any position it has not
    // written itself contributes whatever the allocation held -- and a
    // page recycled from a retired sequence holds that sequence's KV.
    // Softmax over a garbage logit is not a small error: it can
    // dominate the row.
    let kp: Vec<DeviceBuffer> = (0..n_layers)
        .map(|_| {
            let b = d.alloc(kvel * 2).unwrap();
            b.zero().unwrap();
            b
        })
        .collect();
    let vp: Vec<DeviceBuffer> = (0..n_layers)
        .map(|_| {
            let b = d.alloc(kvel * 2).unwrap();
            b.zero().unwrap();
            b
        })
        .collect();

    let mut ap = AttnParams {
        n_heads: shape.n_heads,
        n_kv_heads: shape.n_kv_heads,
        head_dim: hd as u32,
        page_size: page,
        max_pages: pages_per_seq,
        scale: 1.0 / h.shape.attn_scalar.max(1.0).sqrt(),
        window: 0,
        softcap: h.shape.attn_softcap,
    };

    eprintln!(
        "  batch {b}, {per_seq} tokens each, {total_pages} pages of {page}, \
{:.2} GB KV",
        (kvel * 2 * n_layers * 2) as f64 / 1e9
    );

    // Requests reach the engine on this channel, from the HTTP
    // listener or from the command line.
    let (tx, rx) = std::sync::mpsc::channel::<Request>();

    // The tokenizer travels in the artifact, so text in and text out
    // need no Python and no checkpoint beside it.
    let tok_sec = h.tokenizer;
    let tokenizer = if tok_sec.len > 0 {
        // Report why a present section would not parse. Discarding the
        // error here reads as "no tokenizer", which sends you looking
        // at the compiler instead of at the version mismatch.
        match Tokenizer::from_bytes(art.section(tok_sec)) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("artifact has a tokenizer section but it did not parse: {e}");
                None
            }
        }
    } else {
        None
    };
    if serve_forever && tokenizer.is_none() {
        eprintln!("serving HTTP needs a tokenizer in the artifact;");
        eprintln!("recompile with a current zeruc.");
        std::process::exit(1);
    }

    if let Some(p) = port {
        let model = std::path::Path::new(path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "zeru".into());
        // The tokenizer is read-only once parsed, so the listener gets
        // its own copy of the section and parses it independently
        // rather than sharing one across threads.
        let sec_bytes = art.section(tok_sec).to_vec();
        let stop = stop_ids(&sec_bytes);
        let style = chat_style(&sec_bytes);
        let txc = tx.clone();
        std::thread::spawn(move || {
            let t = Tokenizer::from_bytes(&sec_bytes).expect("tokenizer");
            let t2 = Tokenizer::from_bytes(&sec_bytes).expect("tokenizer");
            let t3 = Tokenizer::from_bytes(&sec_bytes).expect("tokenizer");
            let s = Serving {
                model,
                tx: txc,
                encode: Box::new(move |x: &str| t.encode(x)),
                decode: Box::new(move |x: &[u32]| t2.decode(x)),
                decode_bytes: Box::new(move |x: &[u32]| t3.decode_bytes(x)),
                stop,
                chat: style,
            };
            if let Err(e) = http::listen(&format!("0.0.0.0:{p}"), s) {
                eprintln!("http: {e}");
            }
        });
    }

    // Without --port the engine runs a fixed workload, so queue it.
    if !serve_forever {
        let ids: Vec<u32> = match (&prompt_text, &tokenizer) {
            // All digits and commas: raw token ids, the same form
            // `run` takes. Comparing the two paths needs byte-identical
            // input, and two tokenisers of the same text are one more
            // thing that can differ.
            (Some(t), _) if t.chars().all(|c| c.is_ascii_digit() || c == ',') => {
                t.split(',').filter_map(|x| x.trim().parse().ok()).collect()
            }
            (Some(t), Some(tk)) => tk.encode(t),
            // No tokenizer or no prompt: the original benchmark input.
            _ => vec![1, 2, 3, 4],
        };
        for _ in 0..(width * 2) {
            let _ = tx.send(Request {
                prompt: ids.clone(),
                max_tokens: per_seq,
                stop: Vec::new(),
                reply: None,
                // The benchmark path stays greedy, so its numbers stay
                // comparable with every measurement taken before
                // sampling existed.
                sampling: zeru_cuda::http::Sampling::default(),
            });
        }
    }

    // Dense routes to a single "expert" 0 with weight 1.0.
    if is_dense {
        d.copy_in(&sel, &vec![0u32; b * na]).unwrap();
        d.copy_in(&selw, &vec![1.0f32; b * na]).unwrap();
    }

    // --- the serving loop ------------------------------------------------
    //
    // Requests arrive on a queue rather than being hardcoded, so the
    // same loop serves a command line and an HTTP listener. The loop
    // owns the GPU and never blocks on a client: it drains what is
    // queued, admits what fits, and completed sequences go back on
    // their own channel.
    let mut sched = Batch::new(total_pages, page, b);
    let mut produced: Vec<(u64, Vec<u32>)> = Vec::new();
    // Keyed by sequence id, not by batch slot: a slot is reused the
    // moment its sequence retires, so indexing by slot would append one
    // sequence's tokens onto another's.
    let mut live: std::collections::HashMap<u64, Vec<u32>> =
        std::collections::HashMap::new();
    let mut lat: Vec<f64> = Vec::new();
    let mut pending: std::collections::VecDeque<Request> =
        std::collections::VecDeque::new();
    let mut reply: std::collections::HashMap<u64, std::sync::mpsc::Sender<zeru_cuda::http::Event>> =
        std::collections::HashMap::new();
    // Sampling is per request, and a batch mixes requests. Keyed by
    // sequence id like every other per-sequence map, because a slot is
    // reused the moment its sequence retires.
    let mut sampling: std::collections::HashMap<u64, zeru_cuda::http::Sampling> =
        std::collections::HashMap::new();
    // One u64 of state per sequence, advanced per token.
    let mut rng_state: std::collections::HashMap<u64, u64> =
        std::collections::HashMap::new();
    let mut stop_at: std::collections::HashMap<u64, Vec<u32>> =
        std::collections::HashMap::new();

    // One graph per batch width.
    //
    // The device buffers are fixed allocations made once, so a graph
    // may bake in their ADDRESSES: only the contents change per step,
    // and the host writes those with an ordinary copy before the
    // replay. Earlier attempts put the copies inside the captured
    // span, where a synchronous cuMemcpyHtoD is illegal -- which is
    // why replays saw stale state.
    let capture = d.stream_nonblocking().expect("capture stream");
    let mut graphs: std::collections::HashMap<u32, zeru_cuda::device::Graph> =
        std::collections::HashMap::new();
    let use_graphs = std::env::var("ZERU_NO_GRAPHS").is_err();

    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    let mut dl_us = 0.0f64;
    let total_seqs = b * 2; // admit twice the width, so slots recycle
    drop(tx); // the loop ends when every sender is gone

    while serve_forever || produced.len() < total_seqs {
        while let Ok(r) = rx.try_recv() {
            pending.push_back(r);
        }
        // Admit whatever fits. This is the continuous part: it happens
        // every step, not once at the start.
        while sched.len() < b && !pending.is_empty() {
            // Admitted EMPTY. Telling the scheduler the prompt is
            // already resident would be a lie: nothing has written its
            // KV, and attention would read uninitialised pages. The
            // prompt is walked through the same batched step as decode
            // -- slower than a dedicated prefill, but correct, and one
            // code path instead of two.
            let want = {
                let r = pending.front().expect("non-empty");
                (r.prompt.len() + r.max_tokens) as u32
            };
            // A request that cannot fit is refused, with the reason
            // reaching the client. Admitting it would truncate the
            // prompt and answer a question nobody asked.
            if want > max_ctx {
                let r = pending.pop_front().expect("non-empty");
                eprintln!(
                    "refused: {} prompt + {} new = {want} tokens, over the {max_ctx}-token context",
                    r.prompt.len(),
                    r.max_tokens
                );
                if let Some(tx) = r.reply {
                    let _ = tx.send(zeru_cuda::http::Event::Refused(format!(
                        "{} prompt + {} new tokens exceeds the {max_ctx}-token context",
                        r.prompt.len(),
                        r.max_tokens
                    )));
                }
                continue;
            }
            let prompt = pending.front().expect("non-empty").prompt.clone();
            match sched.admit_prompt(&prompt, 0, want) {
                Some(id) => {
                    let r = pending.pop_front().expect("non-empty");
                    live.insert(id, Vec::new());
                    if let Some(tx) = r.reply {
                        reply.insert(id, tx);
                    }
                    stop_at.insert(id, r.stop);
                    // A seeded request reproduces; an unseeded one is
                    // mixed with the id and the clock so two
                    // concurrent requests never share a stream.
                    let seed = r.sampling.seed.unwrap_or_else(|| {
                        let t = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos() as u64)
                            .unwrap_or(0);
                        t ^ id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    });
                    rng_state.insert(id, seed | 1);
                    sampling.insert(id, r.sampling);
                }
                // Out of pages: leave it queued for the next step.
                // That is back-pressure, not an error.
                None => break,
            }
        }
        if sched.is_empty() {
            if serve_forever {
                // Idle: wait for a request rather than spinning.
                match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                    Ok(r) => pending.push_back(r),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(_) => {}
                }
                continue;
            }
            break;
        }

        let n = sched.len();

        // Every live sequence contributes one position per pass:
        // the next prompt token while it is still prefilling, its own
        // prediction once the prompt is resident. The scheduler holds
        // which of those a sequence is on, so the loop does not have
        // to track prompts beside it.
        // A prompt's tokens are all known in advance, so they need not
        // take one forward pass each. While a sequence is still
        // writing its prompt the pass belongs to it alone: every slot
        // takes one of its consecutive positions, sharing its page
        // table row so the KV lands in its own pages.
        //
        // This works because `append_kv` runs immediately before
        // attention within each layer, so a slot DOES see the K/V that
        // earlier slots of the same pass just wrote. Each slot's
        // `lengths` entry is one past its own position, which is what
        // makes the mask causal: slot k attends to 0..=base+k and no
        // further.
        // Prefill only the sequence in slot 0.
        //
        // A prefill pass writes its positions into device slots
        // 0..n, which is where the KV write and the sampler read
        // them. A sequence sitting at slot i > 0 would have its
        // prompt written through slot 0's state, so restrict the
        // chunked path to slot 0 and let anything else advance one
        // token per pass through the ordinary decode path. With one
        // request in flight -- the case that matters for
        // time-to-first-token -- slot 0 is where it is.
        // Every sequence with prompt left shares the pass, packed end
        // to end.
        //
        // One sequence per pass -- what take_prefill alone gives -- is
        // the fastest path to first token with a single request, and
        // badly wrong at width: admitting 32 costs 32 passes with 31 of
        // 32 slots idle. Measured on a 7B at batch 32 as a ~184 ms
        // stall and about 63% of throughput, against a tail ratio of
        // 1.01 at batch 8 where the waste is small.
        //
        // ZERU_SOLO_PREFILL restores the old behaviour for comparison.
        // Default: one sequence per pass. Packing several MEASURED
        // WORSE -- 212 -> 84 tok/s at batch 32 on a 7B -- because the
        // median step rose to meet the tail (92 ms -> 419 ms) rather
        // than the tail falling. The ~184 ms was never idle slots; it
        // is what a pass costs when it spans many KV pages, and
        // packing made every pass pay it. ZERU_BATCH_PREFILL=1 opts
        // back in so the number can be re-measured, not re-argued.
        let solo = std::env::var("ZERU_BATCH_PREFILL").is_err();
        // Cap per sequence so one long prompt cannot take the pass
        // while the others wait behind it.
        let per_seq = if solo { b } else { b.div_ceil(2).max(1) };
        let chunks: Vec<(u64, Vec<u32>, u32, usize)> = if solo {
            sched
                .seqs()
                .first()
                .filter(|q| q.prefilling() && q.finished.is_none())
                .map(|_| ())
                .and_then(|_| sched.take_prefill(b))
                .map(|(id, toks, base)| vec![(id, toks, base, 0usize)])
                .unwrap_or_default()
        } else {
            sched.take_prefill_batch(b, per_seq)
        };
        let prefill = if chunks.is_empty() { None } else { Some(()) };
        let nb_run = if prefill.is_some() {
            let pps = pages_per_seq as usize;
            let all = sched.block_tables(pps);

            let mut t = vec![0u32; b];
            let mut ln = vec![1u32; b];
            let mut ps = vec![0u32; b];
            let mut tb = vec![0u32; b * pps];
            let mut used = 0usize;
            for (id, toks, base, off) in chunks.iter() {
                // Each chunk carries its OWN sequence's page table: the
                // slots in one pass no longer belong to one sequence,
                // so a shared row would write every sequence's KV into
                // the first one's pages.
                let i = sched.seqs().iter().position(|q| q.id == *id).expect("live");
                let row = &all[i * pps..][..pps];
                for (k, tok) in toks.iter().enumerate() {
                    let slot = off + k;
                    t[slot] = *tok;
                    ps[slot] = base + k as u32;
                    ln[slot] = base + 1 + k as u32;
                    tb[slot * pps..][..pps].copy_from_slice(row);
                }
                used = used.max(off + toks.len());
            }
            d.copy_in(&d_tokens, &t).unwrap();
            d.copy_in(&d_lens, &ln).unwrap();
            d.copy_in(&d_pos, &ps).unwrap();
            d.copy_in(&d_tables, &tb).unwrap();
            if trace_layers {
                eprintln!(
                    "    PREFILL {} seqs, {} slots: {:?}",
                    chunks.len(),
                    used,
                    chunks.iter().map(|(i, t, b, o)| (i, t.len(), b, o)).collect::<Vec<_>>()
                );
            }
            used as u32
        } else {
            d.copy_in(&d_tokens, &sched.tokens()).unwrap();
            // +1: the token written this step is part of its own context.
            let lens: Vec<u32> = sched.lengths().iter().map(|l| l + 1).collect();
            d.copy_in(&d_lens, &lens).unwrap();
            d.copy_in(&d_tables, &sched.block_tables(pages_per_seq as usize))
                .unwrap();
            // This step writes slot `len`, the first free one. Using
            // `len - 1` would overwrite the previous token's KV.
            let positions: Vec<u32> = sched.seqs().iter().map(|s| s.len).collect();
            d.copy_in(&d_pos, &positions).unwrap();
            n as u32
        };

        let t_step = std::time::Instant::now();
        // Both from the artifact. Qwen wants rope 1e6 and eps 1e-6
        // where Llama wants 1e4 and 1e-5; a wrong constant here keeps
        // the output fluent while getting the arithmetic wrong, which
        // is the hardest kind of bug to see.
        let (mut dmu, mut eps) = (dm as u32, h.shape.rms_eps);
        // One position per sequence per pass.
        let (mut nb, mut zero_i32) = (nb_run, 0i32);
        let (mut nh, mut hdu) = (shape.n_heads, hd as u32);
        let mut theta = h.shape.rope_theta;
        // Chunks only need to cover the longest live sequence, not the
        // whole reserved context. nc was pinned at n_chunks (32 for any
        // large max_ctx), so a 6-token sequence still launched 32
        // chunks per head per sequence and every empty one still cost a
        // block. Scale it to the real length.
        let longest = sched.lengths().iter().copied().max().unwrap_or(1) + 1;
        let mut nc = if std::env::var("ZERU_FIXED_NC").is_ok() {
            n_chunks
        } else {
            (longest.div_ceil(32)).clamp(1, n_chunks)
        };
        let mut nex = shape.n_experts;
        let mut ktop = na as u32;
        let mut vs = vocab as u32;
        let mut tbl_stride = pages_per_seq;

        // Sampling inputs, written before the span for the same
        // reason as the rest: a copy issued inside a captured region
        // does not run on replay, so the sampler would read the
        // capture step's draws on every later token -- which looks
        // exactly like sampling being ignored.
        {
            let mut pv = vec![0.0f32; b * 3];
            let mut draws = vec![0.0f32; b];
            for (i, q) in sched.seqs().iter().enumerate() {
                let c = sampling.get(&q.id).copied().unwrap_or_default();
                pv[i * 3] = c.temperature;
                pv[i * 3 + 1] = c.top_k as f32;
                pv[i * 3 + 2] = c.top_p;
                // xorshift64*: tiny, long period, reproducible.
                let st = rng_state.entry(q.id).or_insert(0x2545_f491_4f6c_dd1d);
                let mut z = *st;
                z ^= z >> 12;
                z ^= z << 25;
                z ^= z >> 27;
                *st = z;
                let bits = z.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
                draws[i] = bits as f32 / 16_777_216.0;
            }
            d.copy_in(&d_params, &pv).unwrap();
            d.copy_in(&d_uniform, &draws).unwrap();
        }

        // Everything above this point is host work writing fixed
        // device buffers. Everything below is the same sequence of
        // launches every step at a given width -- so that span, and
        // only that span, is what a graph captures.
        // Keyed on width AND sampling mode. The span contains a
        // branch -- argmax for an all-greedy batch, the sampler
        // otherwise -- and a graph captures the branch that was taken,
        // not the branch itself. One key per width alone replayed the
        // first step's choice forever, which made every temperature
        // produce identical output.
        let any_sampled = sched
            .seqs()
            .iter()
            .any(|q| sampling.get(&q.id).map(|c| c.temperature > 0.0).unwrap_or(false));
        // nc is in the key too. It is baked into the captured launch
        // dimensions, so a graph captured at nc=1 would keep scanning
        // one chunk as the context grew past 32 tokens and attention
        // would silently read a prefix. Width and sampling alone are
        // not enough once nc varies.
        let graph_key = (nb_run * 2 + any_sampled as u32) * 64 + nc;
        let capturing = use_graphs && !graphs.contains_key(&graph_key);
        let replaying = use_graphs && !capturing;
        if capturing {
            capture.begin_capture().expect("begin capture");
        }
        let cap_raw = if capturing {
            capture.raw()
        } else {
            core::ptr::null_mut()
        };

        // The GEMM reads a weight row once for up to GEMM_MAXN
        // sequences; the matvec reads it once per sequence. That only
        // pays when a pass is wide, which means a prefill pass -- a
        // decode step has one position per sequence and the row has to
        // be read regardless.
        // Every width, not just four and up.
        //
        // The two kernels disagree on Qwen3-30B: parity holds at batch
        // 4 and 8, where the GEMM runs, and fails at batch 1, where
        // the matvec does. Dense models agree on both paths, so the
        // fault is in the matvec and is MoE-specific. Using one kernel
        // everywhere removes the disagreement rather than leaving a
        // width that takes the wrong path.
        let wide = std::env::var("ZERU_NO_GEMM").is_err();

        // SAFETY (all launches): each argument list matches its kernel's
        // parameter list in count, order and type, and every buffer is
        // sized for `width` sequences.
        unsafe {
          zeru_cuda::device::with_capture_stream(cap_raw, || {
          if !replaying {
            let mut eb = embed;
            if embed_f16 {
                // A full-precision table, which is what untied
                // embeddings compile to: the lookup is a row copy, so
                // quantising it would cost accuracy on every token and
                // save nothing at the head.
                let (mut ew, mut ec) = (embed.w, embed.cols);
                f_embed_f16
                    .launch((ec.div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                        art.weights().ptr_arg(),
                        x.ptr_arg(),
                        arg(&mut ew),
                        arg(&mut ec),
                        d_tokens.ptr_arg(),
                        arg(&mut nb),
                    ])
                    .unwrap();
            } else {
                f_embed
                    .launch(((dm as u32).div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                        art.weights().ptr_arg(),
                        x.ptr_arg(),
                        arg(&mut eb),
                        d_tokens.ptr_arg(),
                        arg(&mut nb),
                    ])
                    .unwrap();
            }

            

            // Gemma multiplies the embedding by sqrt(d_model), with
            // the constant rounded to bf16 first because that is what
            // the reference does: sqrt(2304) is 48.0 exactly, but
            // sqrt(3072) becomes 55.5 rather than 55.4256.
            if scale_embeddings {
                let (mut dv, mut mul) = (dm as u32, embed_scale);
                f_scale_embed
                    .launch((dv.div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                        x.ptr_arg(), arg(&mut dv), arg(&mut mul), arg(&mut nb),
                    ])
                    .unwrap();
            }

            for (li, l) in layers.iter().enumerate() {
                

                let mut n1 = l.norm1;
                // Gemma stores norm weights as (w - 1), so the kernel
                // must use (1 + w). Passing zero here normalises every
                // layer by the wrong weight, which is garbage from the
                // first token rather than a slow drift.
                let mut off1 = norm_offset_one as i32;
                f_norm
                    .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                        x.ptr_arg(), art.weights().ptr_arg(), xn.ptr_arg(),
                        arg(&mut n1), arg(&mut dmu), arg(&mut eps),
                        arg(&mut nb), arg(&mut off1),
                    ])
                    .unwrap();

                // One fused launch for q, k and v when cuBLAS is not
                // carrying them. They read the same activation and
                // differ only in which weight matrix and which output
                // buffer, so three launches of 4096/1024/1024 blocks
                // became one of 6144 -- two fewer launches per layer,
                // 64 per step, and enough blocks to fill the machine
                // at batch 1 where each alone could not.
                // Dense only. On qwen3_moe this kernel produces fluent
                // but wrong tokens from the third token on, and two
                // hypotheses for why -- output stride, and a row count
                // that disagrees with the projection width -- were both
                // measured and both wrong. Until the cause is known the
                // fusion runs where it is verified rather than where it
                // is merely believed to be safe. Parity caught this;
                // nothing crashed.
                let qkv_fused = is_dense
                    && !use_cublas
                    && l.q.has_bias == 0 && l.k.has_bias == 0 && l.v.has_bias == 0
                    && std::env::var("ZERU_NO_QKV_FUSE").is_err();
                if qkv_fused {
                    let (mut pq, mut pk, mut pv) = (l.q, l.k, l.v);
                    let mut xst = dm as u32;
                    let (mut osq, mut osk, mut osv) =
                        (qdim as u32, kvdim as u32, kvdim as u32);
                    let rows_all = pq.rows + pk.rows + pv.rows;
                    f_qkv
                        .launch((rows_all, nb, 1), (128, 1, 1), 0, &mut [
                            art.weights().ptr_arg(), xn.ptr_arg(),
                            qb.ptr_arg(), kb.ptr_arg(), vb.ptr_arg(),
                            arg(&mut pq), arg(&mut pk), arg(&mut pv),
                            arg(&mut nb), arg(&mut xst),
                            arg(&mut osq), arg(&mut osk), arg(&mut osv),
                        ])
                        .unwrap();
                }
                // q, k, v: one launch each over the whole batch.
                let qkv_jobs: &[(OffQ4, &zeru_cuda::device::DeviceBuffer, u32,
                                 &Option<zeru_cuda::device::DeviceBuffer>)] =
                    if qkv_fused { &[] } else { &[
                        (l.q, &qb, qdim as u32, &sc_p),
                        (l.k, &kb, kvdim as u32, &sc_pk),
                        (l.v, &vb, kvdim as u32, &sc_pv),
                    ] };
                for &(p, out, odim, scr) in qkv_jobs {
                    let mut pp = p;
                    let (mut xs, mut os) = (dm as u32, odim);
                    // Same argument as the FFN: unpack once per layer
                    // per step rather than once per sequence, then let
                    // cuBLAS do the matmul. These carry a learned bias
                    // on some families (Qwen2 on q/k/v), which cuBLAS
                    // cannot add, so the fast path is only taken when
                    // there is none.
                    if use_cublas && nb >= cublas_min && pp.has_bias == 0
                        && std::env::var("ZERU_NO_CUBLAS_QKV").is_err() {
                        let cb = cublas.as_ref().expect("use_cublas");
                        cb.set_stream(cap_raw);
                        let sp = scr.as_ref().expect("use_cublas");
                        let mut qp = OffQ4 { w: pp.w, s: pp.s, b: pp.b, bias: 0,
                            rows: pp.rows, cols: pp.cols, group, has_bias: 0 };
                        let nwp = (pp.rows as usize * pp.cols as usize / 8) as u32;
                        f_deq.launch((nwp.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                            art.weights().ptr_arg(), sp.ptr_arg(), arg(&mut qp),
                        ]).unwrap();
                        // SAFETY: device memory in this context, sized
                        // for these shapes at allocation.
                        unsafe {
                            cb.hgemm_rowmajor(
                                sp.device_ptr() as *const u16,
                                xn.device_ptr() as *const u16,
                                out.device_ptr() as *mut u16,
                                pp.rows as usize, nb as usize, pp.cols as usize);
                        }
                    } else if wide {
                        f_gemm
                            .launch((if gemm_tiled { pp.rows.div_ceil(GEMM_ROWS) } else { pp.rows }, nb.div_ceil(GEMM_MAXN), 1), (gemm_threads, 1, 1), gemm_shmem, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), out.ptr_arg(),
                        arg(&mut pp), arg(&mut nb), arg(&mut xs), arg(&mut os),

                            ])
                            .unwrap();
                    } else if use_mvh2 {
                        f_mvh2
                            .launch((pp.rows, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), out.ptr_arg(),
                        arg(&mut pp), arg(&mut nb), arg(&mut xs), arg(&mut os),
                            ])
                            .unwrap();
                    } else if use_mvrows {
                        let wpb = 4u32; // 128 threads = 4 warps
                        let blocks = pp.rows.div_ceil(wpb * mv_rows_per_warp);
                        f_mvrows
                            .launch((blocks, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), out.ptr_arg(),
                        arg(&mut pp), arg(&mut nb), arg(&mut xs), arg(&mut os),
                            ])
                            .unwrap();
                    } else {
                        f_mv
                            .launch((pp.rows, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), out.ptr_arg(),
                        arg(&mut pp), arg(&mut nb), arg(&mut xs), arg(&mut os),

                            ])
                            .unwrap();
                    }
                }

                

                

                // q/k norm, when the artifact carries it. rmsnorm_batch
                // normalises one row of `stride` per sequence; q/k are
                // per-head for Qwen3, so the row length is the full
                // projection exactly as run.rs does it.
                let (qsrc, ksrc) = if l.q_norm != 0 {
                    let (mut qo, mut ko) = (l.q_norm, l.k_norm);
                    if l.qk_per_head {
                        // Qwen3: each head normed separately, with a
                        // head_dim-long weight shared across heads.
                        let (mut hdv, mut qh, mut kh) =
                            (hd as u32, shape.n_heads, shape.n_kv_heads);
                        f_norm_heads
                            .launch((qh, nb, 1), (128, 1, 1), 0, &mut [
                                qb.ptr_arg(), art.weights().ptr_arg(), qn.ptr_arg(),
                                arg(&mut qo), arg(&mut hdv), arg(&mut qh),
                                arg(&mut eps), arg(&mut nb), arg(&mut zero_i32),
                            ])
                            .unwrap();
                        f_norm_heads
                            .launch((kh, nb, 1), (128, 1, 1), 0, &mut [
                                kb.ptr_arg(), art.weights().ptr_arg(), kn.ptr_arg(),
                                arg(&mut ko), arg(&mut hdv), arg(&mut kh),
                                arg(&mut eps), arg(&mut nb), arg(&mut zero_i32),
                            ])
                            .unwrap();
                    } else {
                        let (mut qd, mut kvd) = (qdim as u32, kvdim as u32);
                        f_norm
                            .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                                qb.ptr_arg(), art.weights().ptr_arg(), qn.ptr_arg(),
                                arg(&mut qo), arg(&mut qd), arg(&mut eps),
                                arg(&mut nb), arg(&mut zero_i32),
                            ])
                            .unwrap();
                        f_norm
                            .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                                kb.ptr_arg(), art.weights().ptr_arg(), kn.ptr_arg(),
                                arg(&mut ko), arg(&mut kvd), arg(&mut eps),
                                arg(&mut nb), arg(&mut zero_i32),
                            ])
                            .unwrap();
                    }
                    (&qn, &kn)
                } else {
                    (&qb, &kb)
                };

                // RoPE: each sequence rotates by its own position.
                let mut nkvh = shape.n_kv_heads;
                for (buf, heads, stride) in
                    [(qsrc, &mut nh, qdim as u32), (ksrc, &mut nkvh, kvdim as u32)]
                {
                    let mut st = stride;
                    f_rope
                        .launch(
                            ((*heads * (hd as u32 / 2)).div_ceil(256), nb, 1),
                            (256, 1, 1), 0,
                            &mut [
                                buf.ptr_arg(), arg(heads), arg(&mut hdu),
                                d_pos.ptr_arg(), arg(&mut theta),
                                arg(&mut nb), arg(&mut st),
                            ],
                        )
                        .unwrap();
                }

                // Append this step's k/v into each sequence's page, then
                // attend over its own table and length.
                // nb_run, not n: a prefill pass runs more slots than
                // there are sequences, and every one of them writes a
                // position. Passing `n` stored only slot 0's KV and
                // left the rest of the prompt unwritten, so attention
                // read positions that were never filled.
                append_kv(&d, &mdec, &kp[li], &vp[li], ksrc, &vb, &d_pos,
                          &d_tables, nb_run as usize, pages_per_seq, page,
                          shape.n_kv_heads, hd);

                ap.window = if shape.sliding_period == 0 {
                    0
                } else if (li as u32 + 1) % shape.sliding_period == 0 {
                    0
                } else {
                    shape.window
                };
                let mut app = ap;
                f_attn
                    .launch((shape.n_heads, nc, nb), (32, 1, 1), 0, &mut [
                        qsrc.ptr_arg(), kp[li].ptr_arg(), vp[li].ptr_arg(),
                        d_tables.ptr_arg(), pacc.ptr_arg(), pm.ptr_arg(), pl.ptr_arg(),
                        arg(&mut app), arg(&mut nc), d_lens.ptr_arg(),
                        arg(&mut nb), arg(&mut tbl_stride),
                    ])
                    .unwrap();
                f_merge
                    .launch((shape.n_heads, nb, 1), (hd as u32, 1, 1), 0, &mut [
                        pacc.ptr_arg(), pm.ptr_arg(), pl.ptr_arg(), ao.ptr_arg(),
                        arg(&mut app), arg(&mut nc), arg(&mut nb),
                    ])
                    .unwrap();

                

                // Output projection into f32, then residual + norm.
                let mut po2 = l.o;
                let (mut xs, mut os) = (qdim as u32, dm as u32);
                if use_cublas && nb >= cublas_min && po2.has_bias == 0
                    && std::env::var("ZERU_NO_CUBLAS_O").is_err() {
                    let cb = cublas.as_ref().expect("use_cublas");
                    cb.set_stream(cap_raw);
                    let sp = sc_po.as_ref().expect("use_cublas");
                    let mut qo = OffQ4 { w: po2.w, s: po2.s, b: po2.b, bias: 0,
                        rows: po2.rows, cols: po2.cols, group, has_bias: 0 };
                    let nwo = (po2.rows as usize * po2.cols as usize / 8) as u32;
                    f_deq.launch((nwo.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), sp.ptr_arg(), arg(&mut qo),
                    ]).unwrap();
                    // SAFETY: device memory in this context, sized at
                    // allocation for the largest per-layer projection.
                    unsafe {
                        cb.hgemm_rowmajor(
                            sp.device_ptr() as *const u16,
                            ao.device_ptr() as *const u16,
                            oh.device_ptr() as *mut u16,
                            po2.rows as usize, nb as usize, po2.cols as usize);
                    }
                } else if wide {
                    f_gemm
                            .launch((if gemm_tiled { po2.rows.div_ceil(GEMM_ROWS) } else { po2.rows }, nb.div_ceil(GEMM_MAXN), 1), (gemm_threads, 1, 1), gemm_shmem, &mut [
                    art.weights().ptr_arg(), ao.ptr_arg(), oh.ptr_arg(),
                    arg(&mut po2), arg(&mut nb), arg(&mut xs), arg(&mut os),

                        ])
                        .unwrap();
                } else {
                    f_mv
                        .launch((po2.rows, nb, 1), (128, 1, 1), 0, &mut [
                    art.weights().ptr_arg(), ao.ptr_arg(), oh.ptr_arg(),
                    arg(&mut po2), arg(&mut nb), arg(&mut xs), arg(&mut os),

                        ])
                        .unwrap();
                }
                // nb_run, not n: a prefill pass runs more slots than
                // there are sequences, and every slot's attention
                // output has to be widened. Converting only the first
                // `n` left the rest of the prompt's residual as
                // whatever the f32 buffer held.
                half_to_float(&d, &mdec, &oh, &proj, nb_run * dm as u32);

                let mut n2 = l.norm2;
                let mut one = 1.0f32;
                if sandwich {
                    // Gemma 2/3: norm2 normalises the attention OUTPUT,
                    // which is then added to the residual. The MLP
                    // input comes from a separate pre-feedforward norm,
                    // so these two steps cannot be fused the way the
                    // ordinary path below fuses them.
                    let mut off1 = norm_offset_one as i32;
                    f_norm_accum
                        .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                            x.ptr_arg(), proj.ptr_arg(), art.weights().ptr_arg(),
                            arg(&mut n2), arg(&mut dmu), arg(&mut eps),
                            arg(&mut off1), arg(&mut nb),
                        ])
                        .unwrap();
                    let mut pre = l.pre_ffn;
                    f_norm
                        .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                            x.ptr_arg(), art.weights().ptr_arg(), xn.ptr_arg(),
                            arg(&mut pre), arg(&mut dmu), arg(&mut eps),
                            arg(&mut nb), arg(&mut off1),
                        ])
                        .unwrap();
                } else {
                    f_accum
                        .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                            x.ptr_arg(), proj.ptr_arg(), art.weights().ptr_arg(),
                            xn.ptr_arg(), arg(&mut n2), arg(&mut one),
                            arg(&mut dmu), arg(&mut eps), arg(&mut nb), arg(&mut zero_i32),
                        ])
                        .unwrap();
                }

                

                if !is_dense {
                    let mut pr = l.router;
                    let (mut rxs, mut ros) = (dm as u32, shape.n_experts);
                    if wide {
                        f_gemm
                            .launch((if gemm_tiled { pr.rows.div_ceil(GEMM_ROWS) } else { pr.rows }, nb.div_ceil(GEMM_MAXN), 1), (gemm_threads, 1, 1), gemm_shmem, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), rlog_h.ptr_arg(),
                        arg(&mut pr), arg(&mut nb), arg(&mut rxs), arg(&mut ros),

                            ])
                            .unwrap();
                    } else {
                        f_mv
                            .launch((pr.rows, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), rlog_h.ptr_arg(),
                        arg(&mut pr), arg(&mut nb), arg(&mut rxs), arg(&mut ros),

                            ])
                            .unwrap();
                    }
                    half_to_float(&d, &mdec, &rlog_h, &rlog,
                                  (n * shape.n_experts as usize) as u32);
                    let mut ntk = l.norm_topk;
                    let rt = shape.n_experts.next_power_of_two().clamp(32, 1024);
                    f_router
                        .launch((nb, 1, 1), (rt, 1, 1), 0, &mut [
                            rlog.ptr_arg(), sel.ptr_arg(), selw.ptr_arg(),
                            arg(&mut nex), arg(&mut ktop), arg(&mut ntk), arg(&mut nb),
                        ])
                        .unwrap();
                }

                

                let mut om = l.moe;
                let mut gelu = dense_gelu as i32;
                // A dense model's whole batch shares one expert, so a
                // tile can read each weight word once and accumulate it
                // against every sequence in the tile. The per-sequence
                // kernels re-read the lot per sequence: 2.8 GB of
                // weights times 32 is 90 GB a step on a 7B, which is
                // the bandwidth wall under a measured 183 ms p50 and
                // the reason batch 1 -> 32 gained 1.4x where vLLM
                // gained 22x.
                //
                // ZERU_NO_FFN_TILE falls back for comparison.
                // Dense FFN through cuBLAS: three GEMMs and an
                // elementwise activation, where the fused kernel does
                // all of it on CUDA cores. Only for a dense model --
                // an MoE batch picks different experts per sequence,
                // so there is no single matrix to unpack.
                // The FFN cuBLAS path diverges on phi3 (MHA, d_model
                // 3072, head_dim 96) and on qwen2 at group 32, from
                // batch 6 up, at token 23, deterministically. The same
                // qwen2 at group 64 passes, so it is not the
                // architecture alone; phi3 fails at group 64, so it is
                // not the group alone.
                //
                // What is measured and does NOT explain it: the
                // dequantise group indexing (checked against all four
                // shapes), the header group against the real group
                // derived from scales_len, buffer aliasing on sg, the
                // GEMM dimensions, leading-dimension alignment, CUDA
                // graphs, and the dynamic chunk count. Per-layer
                // residual RMS is bit-identical between the two paths
                // for all 32 layers at the steps traced, so the FFN
                // arithmetic itself is right.
                //
                // Correctness first: these two shapes take the kernel
                // path until the cause is found. Ten of twelve
                // artifacts keep the cuBLAS FFN.
                // head_dim and group are the two discriminators the
                // measurements actually support:
                //
                //   model      head_dim  group  40-token parity
                //   phi3             96     64  FAILS
                //   qwen2            64     32  FAILS
                //   qwen2            64     64  passes
                //   llama            64     64  passes
                //   mistral         128     64  passes
                //   qwen3           128     64  passes
                //
                // phi3 is the only model whose head_dim is not a power
                // of two, and the only MHA one. qwen2 fails only at
                // group 32. Neither alone explains both, so the guard
                // requires both to be in the verified set.
                let ffn_shape_safe =
                    group == 64 && (hd == 64 || hd == 128);
                let cb_ok = use_cublas && ffn_shape_safe && nb >= cublas_min
                    && std::env::var("ZERU_NO_CUBLAS_FFN").is_err();
                if cb_ok {
                    let cb = cublas.as_ref().expect("checked by use_cublas");
                    // Put cuBLAS on the SAME stream as our kernels.
                    //
                    // Without this it runs on stream 0 while
                    // q4_dequantise runs on the capture stream, so the
                    // GEMM reads the scratch before the unpack has
                    // written it. The output was wrong but never
                    // crashed -- a race reads stale memory, it does not
                    // fault -- which is why every component passed its
                    // own test and the engine still produced nonsense.
                    cb.set_stream(cap_raw);
                    let (sg, su) = (
                        sc_g.as_ref().unwrap(),
                        sc_u.as_ref().unwrap(),
                    );
                    let (gq, uq, hq) = (
                        ffn_g.as_ref().unwrap(),
                        ffn_u.as_ref().unwrap(),
                        ffn_h.as_ref().unwrap(),
                    );
                    // Each matrix is unpacked once; the cost is per
                    // layer per step, not per sequence.
                    let mut qg = OffQ4 { w: om.gw, s: om.gs, b: om.gb, bias: 0,
                        rows: ffn as u32, cols: dm as u32, group, has_bias: 0 };
                    let mut qu = OffQ4 { w: om.uw, s: om.us, b: om.ub, bias: 0,
                        rows: ffn as u32, cols: dm as u32, group, has_bias: 0 };
                    let mut qd = OffQ4 { w: om.dw, s: om.ds, b: om.db, bias: 0,
                        rows: dm as u32, cols: ffn as u32, group, has_bias: 0 };
                    let nwg = (ffn * dm / 8) as u32;
                    let nwd = (dm * ffn / 8) as u32;
                    // gate and up first. down is NOT unpacked yet: it
                    // reuses gate's buffer below, once gate is spent.
                    for (q, dst) in [(&mut qg, sg), (&mut qu, su)] {
                        f_deq.launch((nwg.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                            art.weights().ptr_arg(), dst.ptr_arg(), arg(q),
                        ]).unwrap();
                    }
                    // SAFETY: every pointer is device memory in this
                    // context, sized above for exactly these shapes.
                    unsafe {
                        cb.hgemm_rowmajor(sg.device_ptr() as *const u16, xn.device_ptr() as *const u16,
                            gq.device_ptr() as *mut u16, ffn, nb as usize, dm);
                        cb.hgemm_rowmajor(su.device_ptr() as *const u16, xn.device_ptr() as *const u16,
                            uq.device_ptr() as *mut u16, ffn, nb as usize, dm);
                    }
                    let mut nact = (nb as usize * ffn) as u32;
                    f_actmul.launch((nact.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                        gq.ptr_arg(), uq.ptr_arg(), hq.ptr_arg(),
                        arg(&mut nact), arg(&mut gelu),
                    ]).unwrap();
                    // Now gate's f16 is dead -- the activation above
                    // consumed gq, and sg itself was only read by the
                    // hgemm two lines up. Unpack down into it instead
                    // of holding a third ffn*dm buffer for the whole
                    // run: 112 MB on a 7B, and serving in less memory
                    // is what this engine is for. Both are on the same
                    // stream, so the ordering is the dependency.
                    f_deq.launch((nwd.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), sg.ptr_arg(), arg(&mut qd),
                    ]).unwrap();
                    // down writes f16; the reduce reads f32 partials.
                    unsafe {
                        cb.hgemm_rowmajor(sg.device_ptr() as *const u16, hq.device_ptr() as *const u16,
                            gq.device_ptr() as *mut u16, dm, nb as usize, ffn);
                    }
                    let mut nout = (nb as usize * dm) as u32;
                    f_widen.launch((nout.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                        gq.ptr_arg(), parts.ptr_arg(), arg(&mut nout),
                    ]).unwrap();
                } else {
                let tiled = is_dense
                    && nb > 1
                    && std::env::var("ZERU_NO_FFN_TILE").is_err();
                if tiled {
                    f_gu_tile.launch(
                        (ffn as u32, ktop, nb.div_ceil(FFN_TILE)), (64, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), sel.ptr_arg(),
                        acts.ptr_arg(), arg(&mut om), arg(&mut gelu), arg(&mut nb),
                    ])
                    .unwrap();
                    f_dn_tile.launch(
                        (dm as u32, ktop, nb.div_ceil(FFN_TILE)), (64, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), acts.ptr_arg(), sel.ptr_arg(),
                        parts.ptr_arg(), arg(&mut om), arg(&mut nb),
                    ])
                    .unwrap();
                } else {
                f_gu.launch((ffn as u32, ktop, nb), (64, 1, 1), 0, &mut [
                    art.weights().ptr_arg(), xn.ptr_arg(), sel.ptr_arg(),
                    acts.ptr_arg(), arg(&mut om), arg(&mut gelu), arg(&mut nb),
                ])
                .unwrap();
                f_dn.launch(((dm as u32).div_ceil(2), ktop, nb), (64, 1, 1), 0, &mut [
                    art.weights().ptr_arg(), acts.ptr_arg(), sel.ptr_arg(),
                    parts.ptr_arg(), arg(&mut om), arg(&mut nb),
                ])
                .unwrap();
                }
                }
                if sandwich {
                    // Gemma norms the FFN OUTPUT before adding it to
                    // the residual, the same shape as the attention
                    // side. moe_reduce sums the partials straight into
                    // the residual, so the norm replaces it here rather
                    // than following it.
                    let mut post = l.post_ffn;
                    let mut off1 = norm_offset_one as i32;
                    f_norm_accum
                        .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                            x.ptr_arg(), parts.ptr_arg(), art.weights().ptr_arg(),
                            arg(&mut post), arg(&mut dmu), arg(&mut eps),
                            arg(&mut off1), arg(&mut nb),
                        ])
                        .unwrap();
                } else {
                    f_rd.launch(((dm as u32).div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                        parts.ptr_arg(), selw.ptr_arg(), x.ptr_arg(),
                        arg(&mut dmu), arg(&mut ktop), arg(&mut nb),
                    ])
                    .unwrap();
                }

                // `capturing` guards the sync: cuCtxSynchronize is
                // illegal while a stream is capturing, so tracing the
                // first step -- which is the step that captures the
                // graph -- aborted the run instead of printing.
                if trace_layers && steps == 0 && !capturing {
                    d.sync().unwrap();
                    let hv: Vec<u16> = x.download(dm.min(256)).unwrap();
                    let r: f32 = (hv
                        .iter()
                        .map(|&v| {
                            let f = half_to_f32(v);
                            f * f
                        })
                        .sum::<f32>()
                        / hv.len() as f32)
                        .sqrt();
                    eprintln!("    L{li} residual rms: {r:.6}");
                }
            }

            let mut fno = final_norm;
            let mut foff1 = norm_offset_one as i32;
            f_norm
                .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                    x.ptr_arg(), art.weights().ptr_arg(), xn.ptr_arg(),
                    arg(&mut fno), arg(&mut dmu), arg(&mut eps),
                    arg(&mut nb), arg(&mut foff1),
                ])
                .unwrap();
            let mut ph = head;
            let (mut hxs, mut hos) = (dm as u32, vocab as u32);
            // `vocab` is padded in some artifacts -- Mistral reports
            // 32768 against 32000 real rows -- and hgemm_rowmajor
            // writes with ldc = rows while everything downstream reads
            // with stride vocab. When they differ the GEMM lands in a
            // packed scratch and is re-strided; when they match it
            // writes logits_h directly and the copy is skipped.
            // Padded vocabularies are excluded again. The restride
            // path produces output that matches `run` for 12 tokens
            // and diverges at token 21 on Mistral, deterministically,
            // at every batch width from 6 up; Qwen, whose vocabulary
            // is not padded and so takes no restride, matches for 55.
            // Disabling the head alone makes Mistral match at every
            // width, which places the fault here and not in qkv, o or
            // the FFN.
            //
            // The cause is not yet known -- the divergent tokens are
            // well inside the real vocabulary, so it is not the
            // padding being selected. Unpadded models keep the win
            // (Qwen3-8B is 2.11x at batch 64); padded ones wait.
            let head_padded = ph.rows as usize != vocab;
            // 128-aligned row counts only. phi3's vocabulary is 32064,
            // the only one in the store that is not a multiple of 128
            // (mistral 32768, llama 32000, qwen 151936 all are), and
            // it is the only unpadded model whose head diverges --
            // at batch 32, not at 8, which is what an alignment-
            // dependent cuBLAS tile path looks like.
            // Two conditions, both from measurement. phi3's vocabulary
            // is 32064, the only one in the store not a multiple of
            // 128, and its head diverges at batch 32 but not at 8 --
            // what an alignment-dependent cuBLAS tile path looks like.
            // qwen2 at group 32 diverges too although its vocabulary
            // is 151936 and well aligned, which matches the FFN
            // finding that group 32 is not safe on this path either.
            let head_aligned = ph.rows % 128 == 0 && group == 64;
            if use_cublas && nb >= cublas_min && ph.has_bias == 0
                && !head_padded && head_aligned
                && std::env::var("ZERU_NO_CUBLAS_HEAD").is_err() {
                let cb = cublas.as_ref().expect("use_cublas");
                cb.set_stream(cap_raw);
                let sh = sc_h.as_ref().expect("use_cublas");
                let mut qh = OffQ4 { w: ph.w, s: ph.s, b: ph.b, bias: 0,
                    rows: ph.rows, cols: ph.cols, group, has_bias: 0 };
                let nwh = (ph.rows as usize * ph.cols as usize / 8) as u32;
                f_deq.launch((nwh.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                    art.weights().ptr_arg(), sh.ptr_arg(), arg(&mut qh),
                ]).unwrap();
                // SAFETY: device memory in this context, sized at
                // allocation for vocab x d_model.
                let dst = if head_padded { &logits_p } else { &logits_h };
                // SAFETY: device memory in this context, sized at
                // allocation for vocab x d_model and b x vocab.
                unsafe {
                    cb.hgemm_rowmajor(
                        sh.device_ptr() as *const u16,
                        xn.device_ptr() as *const u16,
                        dst.device_ptr() as *mut u16,
                        ph.rows as usize, nb as usize, ph.cols as usize);
                }
                if head_padded {
                    let (mut hr, mut hv2, mut hn) =
                        (ph.rows, vocab as u32, nb);
                    let total = nb * vocab as u32;
                    f_restride
                        .launch((total.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                            logits_p.ptr_arg(), logits_h.ptr_arg(),
                            arg(&mut hr), arg(&mut hv2), arg(&mut hn),
                        ])
                        .unwrap();
                }
            } else if wide {
                f_gemm
                            .launch((if gemm_tiled { ph.rows.div_ceil(GEMM_ROWS) } else { ph.rows }, nb.div_ceil(GEMM_MAXN), 1), (gemm_threads, 1, 1), gemm_shmem, &mut [
                art.weights().ptr_arg(), xn.ptr_arg(), logits_h.ptr_arg(),
                arg(&mut ph), arg(&mut nb), arg(&mut hxs), arg(&mut hos),

                    ])
                    .unwrap();
            } else {
                f_mv
                    .launch((ph.rows, nb, 1), (128, 1, 1), 0, &mut [
                art.weights().ptr_arg(), xn.ptr_arg(), logits_h.ptr_arg(),
                arg(&mut ph), arg(&mut nb), arg(&mut hxs), arg(&mut hos),

                    ])
                    .unwrap();
            }
            // nb_run, not n: a prefill pass runs more slots than
            // there are sequences, and the logits it needs are the
            // LAST slot's.
            half_to_float(&d, &mdec, &logits_h, &logits, nb_run * vocab as u32);

            // Gemma 2 caps the final logits. Skipping it leaves the
            // distribution sharper than the model was trained to
            // produce, which argmax can still read as a plausible
            // token -- so it is wrong quietly.
            if h.shape.final_softcap != 0.0 {
                let mut nv = nb_run * vocab as u32;
                let mut cap = h.shape.final_softcap;
                f_softcap
                    .launch((nv.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
                        logits.ptr_arg(), arg(&mut nv), arg(&mut cap),
                    ])
                    .unwrap();
            }
            
            // Per-slot sampling settings in device memory.
            //
            // The kernel used to take temperature, top_k and top_p as
            // scalar arguments, which forced a separate launch per
            // sequence whenever a batch mixed settings -- and makes
            // the step uncapturable, since a graph bakes scalar
            // argument values in. Reading them per slot costs one
            // small async upload and removes both problems.
            // Sample every slot the pass ran, not every sequence: a
            // prefill pass reads the prediction from its last slot.
            let mut nb = nb_run;
            let ids_now: Vec<u64> = sched.seqs().iter().map(|q| q.id).collect();
            let settings: Vec<zeru_cuda::http::Sampling> = ids_now
                .iter()
                .map(|q| sampling.get(q).copied().unwrap_or_default())
                .collect();
            let all_greedy = settings.iter().all(|c| c.temperature <= 0.0);

            if all_greedy {
                // Nothing to sample: the original argmax kernel, so
                // the common path keeps its exact behaviour.
                f_argmax
                    .launch((nb, 1, 1), (1024, 1, 1), 0, &mut [
                        logits.ptr_arg(), arg(&mut vs), out_tok.ptr_arg(), arg(&mut nb),
                    ])
                    .unwrap();
            } else {
                f_sample_dev
                    .launch((nb, 1, 1), (1024, 1, 1), 0, &mut [
                        logits.ptr_arg(), arg(&mut vs), out_tok.ptr_arg(),
                        arg(&mut nb), d_params.ptr_arg(), d_uniform.ptr_arg(),
                    ])
                    .unwrap();
            }
          }
          });
        }

        // Build on the first step at this width; replay on the rest.
        // The replay reads the same buffers the host just wrote.
        if capturing {
            let g = capture.end_capture().expect("end capture");
            g.launch().expect("first replay");
            graphs.insert(graph_key, g);
            capture.sync().expect("graph sync");
        } else if replaying {
            graphs[&graph_key].launch().expect("replay");
            capture.sync().expect("graph sync");
        }

        lat.push(t_step.elapsed().as_secs_f64() * 1e6);
        steps += 1;

        // How much of the step is the host waiting for the device?
        // `download` is the only synchronisation point in the loop, so
        // its duration is the stall a fully captured graph would
        // remove. Measured before building one, because the last
        // attempt assumed the answer and was wrong.
        // A prefill pass belongs to one sequence and yields one useful
        // number: the prediction from its LAST slot, which follows the
        // whole prompt written so far.
        if prefill.is_some() {
            // One download for the whole pass. Each sequence's useful
            // prediction is the one from the LAST slot it occupied,
            // which follows all of its prompt written so far.
            let sampled: Vec<u32> = out_tok.download(nb_run as usize).unwrap();
            for (id, toks, _, off) in chunks.iter() {
                let last = off + toks.len() - 1;
                let next = sampled[last];
                let done = sched.finish_prefill(*id, toks.len() as u32, next);
                if done {
                    // The prompt is resident, so that prediction is the
                    // first real output token.
                    live.entry(*id).or_default().push(next);
                    if let Some(tx) = reply.get(id) {
                        let _ = tx.send(zeru_cuda::http::Event::Token(next));
                    }
                    if stop_at.get(id).map(|v| v.contains(&next)).unwrap_or(false) {
                        sched.stop(*id);
                    }
                }
            }
            for (rid, _why) in sched.retire() {
                let out = live.remove(&rid).unwrap_or_default();
                if let Some(tx) = reply.remove(&rid) {
                    let _ = tx.send(zeru_cuda::http::Event::Done);
                }
                stop_at.remove(&rid);
                sampling.remove(&rid);
                rng_state.remove(&rid);
                produced.push((rid, out));
            }
            lat.push(t_step.elapsed().as_secs_f64() * 1e6);
            steps += 1;
            continue;
        }

        let t_dl = std::time::Instant::now();
        let toks: Vec<u32> = out_tok.download(n).unwrap();
        dl_us += t_dl.elapsed().as_secs_f64() * 1e6;
        // NOTE: this download is where the host waits for the whole
        // step's kernels to finish, so its duration is GPU execution,
        // not overhead. A graph removes submission cost, which is
        // already overlapped -- it cannot remove this.
        let ids: Vec<u64> = sched.seqs().iter().map(|s| s.id).collect();
        // A sequence still writing its prompt feeds the next prompt
        // token and discards what it sampled; one that is done feeds
        // its own prediction, and that is output. The scheduler knows
        // which, so the loop asks it rather than keeping a parallel
        // map that can disagree.
        // NOT every prompt is resident by here. The prefill pass above
        // runs for slot 0 only -- a chunked pass writes its positions
        // into device slots 0..n, so a sequence at slot i > 0 would
        // have its prompt written through slot 0's state. Everything
        // else has to walk its prompt one token per pass through this
        // path, which is what the prefill gate's own comment says and
        // what this loop did not do.
        //
        // It fed `toks` -- the sampled token -- to every sequence,
        // including those whose prompt had not been written yet. Those
        // sequences decoded from an empty KV cache and produced
        // confident nonsense: at batch 2 with four sequences, slots 0
        // and 2 were right and slots 1 and 3 were identically wrong.
        // The engine's own divergence check had been reporting it
        // since continuous batching was built.
        //
        // `consume_prompt` returns the next prompt token while one is
        // left, and None once the prompt is resident -- which is the
        // signal that the sample is real output. Asking it, rather
        // than reading `prefilling()`, is what keeps the two apart:
        // consuming the last token empties `pending` while that token
        // is still on its way through the model.
        let mut feed = Vec::with_capacity(ids.len());
        for (i, id) in ids.iter().enumerate() {
            match sched.consume_prompt(*id) {
                // Prompt left: feed it, and throw the sample away --
                // it is a prediction from a partial prompt.
                Some(t) => feed.push(t),
                // Prompt resident: this sample is real output.
                None => {
                    live.entry(*id).or_default().push(toks[i]);
                    // Publish the moment the token exists, not when
                    // the sequence retires. A dead receiver means the
                    // client disconnected; the sequence still runs to
                    // completion so its pages are released normally.
                    if let Some(tx) = reply.get(id) {
                        let _ = tx.send(zeru_cuda::http::Event::Token(toks[i]));
                    }
                    feed.push(toks[i]);
                }
            }
        }
        // A sequence ends on its own stop token, which is how a chat
        // turn terminates rather than running to the length limit.
        let stop_set: std::collections::HashSet<u32> = ids
            .iter()
            .filter_map(|i| stop_at.get(i))
            .flatten()
            .copied()
            .collect();
        sched.advance(&feed, &|t| stop_set.contains(&t));
        for (id, _why) in sched.retire() {
            let toks = live.remove(&id).unwrap_or_default();
            if let Some(tx) = reply.remove(&id) {
                // The receiver is gone if the client disconnected,
                // which is normal and not worth reporting.
                let _ = tx.send(zeru_cuda::http::Event::Done);
            }
            stop_at.remove(&id);
            sampling.remove(&id);
            rng_state.remove(&id);
            produced.push((id, toks));
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let total_tokens: usize = steps * sched.stats.mean_width().round() as usize;
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| lat[((lat.len().saturating_sub(1)) as f64 * q) as usize];

    println!();
    println!(
        "  host wait   {:.0} us/step ({:.0}% of the step)",
        dl_us / steps.max(1) as f64,
        100.0 * dl_us / (dt * 1e6)
    );
    println!("  sequences   {}", sched.stats.admitted);
    println!("  steps       {steps}");
    println!("  mean width  {:.2} of {b}", sched.stats.mean_width());
    println!("  wall        {dt:.2} s");
    println!(
        "  aggregate   {:.1} tok/s",
        total_tokens as f64 / dt
    );
    println!(
        "  per-step    p50 {:.0} us  p90 {:.0} us  p99 {:.0} us",
        p(0.50), p(0.90), p(0.99)
    );
    println!(
        "  per-user    {:.1} tok/s",
        1e6 / p(0.50)
    );

    // Every sequence used the same prompt and greedy decoding, so they
    // must all have produced the same tokens. Divergence means
    // sequences read each other's KV or routed with the wrong
    // selections -- the failure batching is most prone to.
    println!();
    let first = produced.first().map(|(_, t)| t.clone()).unwrap_or_default();
    let same = produced.iter().all(|(_, t)| *t == first);
    // 12 by default, because that is enough to eyeball. But a cap is
    // also a blind spot: parity.sh compares whatever this prints, so
    // with a fixed 12 no divergence after token 12 is visible to it.
    // The qkv scratch bug diverged at token 45 and shipped twice.
    let show = std::env::var("ZERU_SHOW_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(12);
    println!(
        "  first sequence: {}",
        first.iter().take(show).map(|t| t.to_string()).collect::<Vec<_>>().join(",")
    );
    if same {
        println!("  all {} sequences IDENTICAL", produced.len());
    } else {
        println!("  SEQUENCES DIVERGED -- they share a prompt and decode greedily");
        // Name the FIRST sequence that differs and the position it
        // differs at. Printing the first four at eight tokens says
        // nothing when the fault is in sequence 40 at token 31, which
        // is what a width-dependent bug looks like.
        for (i, (id, t)) in produced.iter().enumerate() {
            if *t == first {
                continue;
            }
            let at = t
                .iter()
                .zip(first.iter())
                .position(|(a, b)| a != b);
            match at {
                Some(k) => println!(
                    "    seq {id} (index {i}) differs at token {k}: {} vs {}",
                    t[k], first[k]
                ),
                None => println!(
                    "    seq {id} (index {i}) is a {} -token prefix of {}",
                    t.len(),
                    first.len()
                ),
            }
            println!(
                "      got  {}",
                t.iter().take(12).map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            );
            println!(
                "      want {}",
                first.iter().take(12).map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            );
            break;
        }
        let ndiff = produced.iter().filter(|(_, t)| *t != first).count();
        println!("    {ndiff} of {} sequences differ", produced.len());
        std::process::exit(1);
    }
}

/// Append this step's k/v into each sequence's page slot.
fn append_kv(
    d: &Device, m: &Module,
    kp: &DeviceBuffer, vp: &DeviceBuffer,
    kb: &DeviceBuffer, vb: &DeviceBuffer,
    pos: &DeviceBuffer, tables: &DeviceBuffer,
    n: usize, tbl_stride: u32, page: u32, n_kv: u32, hd: usize,
) {
    let f = m.function("kv_append_batch").expect("kv_append_batch");
    let (mut nb, mut ts, mut pg, mut nk, mut h) =
        (n as u32, tbl_stride, page, n_kv, hd as u32);
    // SAFETY: matches kv_append_batch(half*, half*, const half*,
    // const half*, const uint*, const uint*, uint, uint, uint, uint, uint).
    unsafe {
        f.launch(((n_kv * hd as u32).div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
            kp.ptr_arg(), vp.ptr_arg(), kb.ptr_arg(), vb.ptr_arg(),
            pos.ptr_arg(), tables.ptr_arg(),
            arg(&mut nb), arg(&mut ts), arg(&mut pg), arg(&mut nk), arg(&mut h),
        ])
        .unwrap();
    }
}

/// In-place f16 -> f32 widening, for buffers the next kernel reads as f32.
fn half_to_float(d: &Device, m: &Module, src: &DeviceBuffer, dst: &DeviceBuffer, n: u32) {
    let f = m.function("half_to_float").expect("half_to_float");
    let mut nn = n;
    let _ = d;
    // SAFETY: matches half_to_float(const half*, float*, uint).
    unsafe {
        f.launch((n.div_ceil(256), 1, 1), (256, 1, 1), 0, &mut [
            src.ptr_arg(), dst.ptr_arg(), arg(&mut nn),
        ])
        .unwrap();
    }
}


/// RMS of the first `n` f16 values, for comparing two pipelines at the

/// Stop tokens: the special tokens whose names mark an end of turn.
///
/// Read from the tokenizer rather than hardcoded, since the spelling
/// differs by family -- `<|im_end|>` on Qwen, `<end_of_turn>` on Gemma,
/// `</s>` elsewhere.
/// Which chat template this model was tuned on, read from the
/// vocabulary rather than guessed from the model's name.
fn chat_style(sec: &[u8]) -> http::Chat {
    let Ok(t) = Tokenizer::from_bytes(sec) else {
        return http::Chat::ChatMl;
    };
    if t.special_id("<start_of_turn>").is_some() {
        http::Chat::Gemma
    } else if t.special_id("<|im_start|>").is_some() {
        http::Chat::ChatMl
    } else if t.special_id("<|assistant|>").is_some() {
        http::Chat::Llama
    } else {
        http::Chat::ChatMl
    }
}

fn stop_ids(sec: &[u8]) -> Vec<u32> {
    let Ok(t) = Tokenizer::from_bytes(sec) else {
        return Vec::new();
    };
    // Looked up directly, not probed through `encode`: encode prepends
    // the post-processor's BOS, so every name would come back as two
    // ids and every stop token would be silently dropped -- which
    // leaves generation running to the length limit.
    ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "</s>", "<eos>"]
        .iter()
        .filter_map(|name| t.special_id(name))
        .collect()
}
