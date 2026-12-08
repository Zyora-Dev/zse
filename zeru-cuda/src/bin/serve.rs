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

use zeru_cuda::batch::{Batch, Finish};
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
    k_norm: u64,
    q: OffQ4,
    k: OffQ4,
    v: OffQ4,
    o: OffQ4,
    router: OffQ4,
    moe: OffMoe,
    norm_topk: u32,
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

    let d = Device::new(dev).expect("device");
    eprintln!("device: {}", d.name());

    let art = Artifact::open(path, &d).expect("open artifact");
    let h = *art.header();
    let shape = h.shape;
    if h.shape.n_experts == 0 && h.flags & zeru_format::header::flags::SANDWICH_NORMS != 0 {
        eprintln!("serve does not implement Gemma's sandwich norms yet; use `run`");
        std::process::exit(1);
    }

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
    // Prefetch imm=0 carries the q/k norms; AttnQkv.imm says whether they apply.
    let mut pqk: (u64, u64) = (0, 0);
    let mut pqk_on = false;
    let (mut embed, mut final_norm, mut head) = (OffQ4::default(), 0u64, OffQ4::default());
    let mut embed_f16 = false;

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
                pqk = (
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
                    k_norm: if pqk_on { pqk.1 } else { 0 },
                    q: with_bias(pq, pbias.0),
                    k: with_bias(pk, pbias.1),
                    v: with_bias(pv, pbias.2),
                    o: po,
                    router,
                    moe,
                    norm_topk: if op.kind == OpKind::MoeRoute { op.imm } else { 0 },
                });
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
    let f_embed_f16 = moff.function("embed_lookup_f16").unwrap();
    let f_norm = moff.function("rmsnorm_batch").unwrap();
    let f_accum = moff.function("accum_rmsnorm_batch").unwrap();
    let f_mv = moff.function("q4_matvec_batch_h").unwrap();
    let f_attn = moff.function("paged_attention_batch").unwrap();
    let f_merge = moff.function("attention_merge_batch").unwrap();
    let f_gu = moff.function("moe_gate_up_batch").unwrap();
    let f_dn = moff.function("moe_down_batch").unwrap();
    let f_rd = moff.function("moe_reduce_batch").unwrap();
    let f_rope = mdec.function("rope_batch").unwrap();
    let f_router = mdec.function("router_topk_batch").unwrap();
    let f_argmax = mdec.function("argmax_batch").unwrap();

    // --- buffers, all width-strided -------------------------------------
    let b = width;
    let page = 16u32;
    let max_ctx = (per_seq + 16) as u32;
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
    let logits = d.alloc(b * vocab * 4).unwrap();
    let out_tok = d.alloc(b * 4).unwrap();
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
    let kp: Vec<DeviceBuffer> = (0..n_layers).map(|_| d.alloc(kvel * 2).unwrap()).collect();
    let vp: Vec<DeviceBuffer> = (0..n_layers).map(|_| d.alloc(kvel * 2).unwrap()).collect();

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

    // Dense routes to a single "expert" 0 with weight 1.0.
    if is_dense {
        d.copy_in(&sel, &vec![0u32; b * na]).unwrap();
        d.copy_in(&selw, &vec![1.0f32; b * na]).unwrap();
    }

    // --- the serving loop ------------------------------------------------
    let prompt: Vec<u32> = vec![1, 2, 3, 4];
    let mut sched = Batch::new(total_pages, page, b);
    let mut produced: Vec<(u64, Vec<u32>)> = Vec::new();
    // Keyed by sequence id, not by batch slot: a slot is reused the
    // moment its sequence retires, so indexing by slot would append one
    // sequence's tokens onto another's.
    let mut live: std::collections::HashMap<u64, Vec<u32>> =
        std::collections::HashMap::new();
    // Prompt tokens a sequence has yet to consume. While this is
    // non-empty the sequence is prefilling, and the sampled token is
    // discarded in favour of the next prompt token.
    let mut prompt_left: std::collections::HashMap<u64, Vec<u32>> =
        std::collections::HashMap::new();
    let mut lat: Vec<f64> = Vec::new();

    let trace = std::env::var("ZERU_TRACE_LAYERS").is_ok();
    let dump_logits = std::env::var("ZERU_DUMP_LOGITS").is_ok();
    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    let total_seqs = b * 2; // admit twice the width, so slots recycle

    while produced.len() < total_seqs {
        // Admit whatever fits. This is the continuous part: it happens
        // every step, not once at the start.
        while sched.len() < b && sched.stats.admitted < total_seqs as u64 {
            // Admitted EMPTY. Telling the scheduler the prompt is
            // already resident would be a lie: nothing has written its
            // KV, and attention would read uninitialised pages. The
            // prompt is walked through the same batched step as decode
            // -- slower than a dedicated prefill, but correct, and one
            // code path instead of two.
            match sched.admit(prompt[0], 0, (prompt.len() + per_seq) as u32) {
                Some(id) => {
                    live.insert(id, Vec::new());
                    prompt_left.insert(id, prompt[1..].to_vec());
                }
                None => break,
            }
        }
        if sched.is_empty() {
            break;
        }

        let n = sched.len();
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

        let t_step = std::time::Instant::now();
        let (mut dmu, mut eps) = (dm as u32, 1e-5f32);
        let (mut nb, mut zero_i32) = (n as u32, 0i32);
        let (mut nh, mut hdu) = (shape.n_heads, hd as u32);
        let mut theta = h.shape.quant_group as f32; // placeholder, set below
        theta = 10000.0;
        let mut nc = n_chunks;
        let mut nex = shape.n_experts;
        let mut ktop = na as u32;
        let mut vs = vocab as u32;
        let mut tbl_stride = pages_per_seq;

        // SAFETY (all launches): each argument list matches its kernel's
        // parameter list in count, order and type, and every buffer is
        // sized for `width` sequences.
        unsafe {
            let mut eb = embed;
            if embed_f16 {
                // No batched f16 lookup yet; those checkpoints go
                // through `run`.
                eprintln!("serve needs a quantised embedding; use `run`");
                std::process::exit(1);
            }
            let _ = &f_embed_f16;
            f_embed
                .launch(((dm as u32).div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                    art.weights().ptr_arg(),
                    x.ptr_arg(),
                    arg(&mut eb),
                    d_tokens.ptr_arg(),
                    arg(&mut nb),
                ])
                .unwrap();

            if dump_logits && steps == 0 {
                d.sync().unwrap();
                let got: Vec<u16> = x.download(8).unwrap();
                // Dequantise the same row from the mapped artifact.
                let w = art.weights_host();
                let tok = 1usize;
                let words = dm / 8;
                let groups = dm / group as usize;
                let rd32 = |o: usize| u32::from_le_bytes(
                    [w[o], w[o + 1], w[o + 2], w[o + 3]]);
                let rd16 = |o: usize| u16::from_le_bytes([w[o], w[o + 1]]);
                let mut want = Vec::new();
                for i in 0..8usize {
                    let word = rd32(embed.w as usize + (tok * words + i / 8) * 4);
                    let nib = (word >> ((i % 8) * 4)) & 0xf;
                    let g = i / group as usize;
                    let sv = half_bits_to_f32(
                        rd16(embed.s as usize + (tok * groups + g) * 2));
                    let bv = half_bits_to_f32(
                        rd16(embed.b as usize + (tok * groups + g) * 2));
                    want.push(nib as f32 * sv + bv);
                }
                eprintln!("  embed got:  {:?}",
                    got.iter().map(|&h| (half_bits_to_f32(h) * 1e4).round() / 1e4)
                        .collect::<Vec<_>>());
                eprintln!("  embed want: {:?}",
                    want.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>());
            }

            for (li, l) in layers.iter().enumerate() {
                if dump_logits && steps == 0 && li == 0 {
                    d.sync().unwrap();
                    let xs: Vec<u16> = x.download(dm).unwrap();
                    let w = art.weights_host();
                    let rd16 = |o: usize| u16::from_le_bytes([w[o], w[o + 1]]);
                    let ss: f32 = xs.iter()
                        .map(|&h| { let v = half_bits_to_f32(h); v * v })
                        .sum();
                    let sc = 1.0f32 / (ss / dm as f32 + 1e-5).sqrt();
                    let want: Vec<f32> = (0..8)
                        .map(|i| {
                            half_bits_to_f32(xs[i]) * sc
                                * half_bits_to_f32(rd16(l.norm1 as usize + i * 2))
                        })
                        .collect();
                    eprintln!("  norm1 want: {:?}",
                        want.iter().map(|v| (v * 1e4).round() / 1e4)
                            .collect::<Vec<_>>());
                }

                let mut n1 = l.norm1;
                f_norm
                    .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                        x.ptr_arg(), art.weights().ptr_arg(), xn.ptr_arg(),
                        arg(&mut n1), arg(&mut dmu), arg(&mut eps),
                        arg(&mut nb), arg(&mut zero_i32),
                    ])
                    .unwrap();

                // q, k, v: one launch each over the whole batch.
                for (p, out, odim) in [
                    (l.q, &qb, qdim as u32),
                    (l.k, &kb, kvdim as u32),
                    (l.v, &vb, kvdim as u32),
                ] {
                    let mut pp = p;
                    let (mut xs, mut os) = (dm as u32, odim);
                    f_mv.launch((pp.rows, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), out.ptr_arg(),
                        arg(&mut pp), arg(&mut nb), arg(&mut xs), arg(&mut os),
                    ])
                    .unwrap();
                }

                if dump_logits && steps == 0 && li == 0 {
                    d.sync().unwrap();
                    let got: Vec<u16> = xn.download(8).unwrap();
                    eprintln!("  norm1 got:  {:?}",
                        got.iter().map(|&h| (half_bits_to_f32(h) * 1e4).round() / 1e4)
                            .collect::<Vec<_>>());
                    // Row 0 of the q projection, computed on the host
                    // from the same xn the kernel just read.
                    let xall: Vec<u16> = xn.download(dm).unwrap();
                    let w = art.weights_host();
                    let rd32 = |o: usize| u32::from_le_bytes(
                        [w[o], w[o + 1], w[o + 2], w[o + 3]]);
                    let rd16 = |o: usize| u16::from_le_bytes([w[o], w[o + 1]]);
                    let words = dm / 8;
                    let groups = dm / group as usize;
                    let mut acc = 0.0f32;
                    for v in 0..words {
                        let word = rd32(l.q.w as usize + v * 4);
                        let g = v / (group as usize / 8);
                        let sv = half_bits_to_f32(rd16(l.q.s as usize + g * 2));
                        let bv = half_bits_to_f32(rd16(l.q.b as usize + g * 2));
                        for k in 0..8 {
                            let nib = (word >> (k * 4)) & 0xf;
                            acc += (nib as f32 * sv + bv)
                                * half_bits_to_f32(xall[v * 8 + k]);
                        }
                    }
                    let _ = groups;
                    eprintln!("  q[0] want:  {:.5}", acc);
                }

                if dump_logits && steps == 0 && li == 0 {
                    d.sync().unwrap();
                    let g: Vec<u16> = qb.download(1).unwrap();
                    eprintln!("  q[0] got:   {:.5}", half_bits_to_f32(g[0]));
                }

                // q/k norm, when the artifact carries it. rmsnorm_batch
                // normalises one row of `stride` per sequence; q/k are
                // per-head for Qwen3, so the row length is the full
                // projection exactly as run.rs does it.
                let (qsrc, ksrc) = if l.q_norm != 0 {
                    let (mut qo, mut ko) = (l.q_norm, l.k_norm);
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
                append_kv(&d, &mdec, &kp[li], &vp[li], ksrc, &vb, &d_pos,
                          &d_tables, n, pages_per_seq, page, shape.n_kv_heads, hd);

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

                if dump_logits && steps == 0 && li == 0 {
                    d.sync().unwrap();
                    let got: Vec<u16> = ao.download(8).unwrap();
                    let want: Vec<u16> = vb.download(8).unwrap();
                    eprintln!("  attn got:   {:?}",
                        got.iter().map(|&h| (half_bits_to_f32(h) * 1e5).round() / 1e5)
                            .collect::<Vec<_>>());
                    eprintln!("  attn want:  {:?} (= v, softmax over one key)",
                        want.iter().map(|&h| (half_bits_to_f32(h) * 1e5).round() / 1e5)
                            .collect::<Vec<_>>());
                }

                // Output projection into f32, then residual + norm.
                let mut po2 = l.o;
                let (mut xs, mut os) = (qdim as u32, dm as u32);
                f_mv.launch((po2.rows, nb, 1), (128, 1, 1), 0, &mut [
                    art.weights().ptr_arg(), ao.ptr_arg(), oh.ptr_arg(),
                    arg(&mut po2), arg(&mut nb), arg(&mut xs), arg(&mut os),
                ])
                .unwrap();
                half_to_float(&d, &mdec, &oh, &proj, (n * dm) as u32);

                let mut n2 = l.norm2;
                let mut one = 1.0f32;
                f_accum
                    .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                        x.ptr_arg(), proj.ptr_arg(), art.weights().ptr_arg(),
                        xn.ptr_arg(), arg(&mut n2), arg(&mut one),
                        arg(&mut dmu), arg(&mut eps), arg(&mut nb), arg(&mut zero_i32),
                    ])
                    .unwrap();

                if dump_logits && steps == 0 && li == 0 {
                    d.sync().unwrap();
                    let xs: Vec<u16> = x.download(8).unwrap();
                    let pr: Vec<f32> = proj.download(8).unwrap();
                    eprintln!("  resid x:    {:?}",
                        xs.iter().map(|&h| (half_bits_to_f32(h) * 1e5).round() / 1e5)
                            .collect::<Vec<_>>());
                    eprintln!("  proj:       {:?}",
                        pr.iter().map(|v| (v * 1e5).round() / 1e5)
                            .collect::<Vec<_>>());
                }

                if !is_dense {
                    let mut pr = l.router;
                    let (mut rxs, mut ros) = (dm as u32, shape.n_experts);
                    f_mv.launch((pr.rows, nb, 1), (128, 1, 1), 0, &mut [
                        art.weights().ptr_arg(), xn.ptr_arg(), rlog_h.ptr_arg(),
                        arg(&mut pr), arg(&mut nb), arg(&mut rxs), arg(&mut ros),
                    ])
                    .unwrap();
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

                if dump_logits && steps == 0 && li == 0 && !is_dense {
                    d.sync().unwrap();
                    let ids: Vec<u32> = sel.download(na).unwrap();
                    let ws: Vec<f32> = selw.download(na).unwrap();
                    let rl: Vec<f32> = rlog.download(shape.n_experts as usize).unwrap();
                    // Top-k of the router logits, computed on the host.
                    let mut rank: Vec<(usize, f32)> =
                        rl.iter().copied().enumerate().collect();
                    rank.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    let want: Vec<u32> =
                        rank[..na].iter().map(|(i, _)| *i as u32).collect();
                    eprintln!("  router got:  {ids:?}");
                    eprintln!("  router want: {want:?}");
                    eprintln!("  weights sum: {:.5} (norm_topk={})",
                              ws.iter().sum::<f32>(), l.norm_topk);
                    eprintln!("  logit range: {:.3} .. {:.3}",
                              rl.iter().cloned().fold(f32::INFINITY, f32::min),
                              rl.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
                    let xall: Vec<u16> = xn.download(dm).unwrap();
                    let w = art.weights_host();
                    let rd32 = |o: usize| u32::from_le_bytes(
                        [w[o], w[o + 1], w[o + 2], w[o + 3]]);
                    let rd16 = |o: usize| u16::from_le_bytes([w[o], w[o + 1]]);
                    let words = dm / 8;
                    let mut acc = 0.0f32;
                    for v in 0..words {
                        let word = rd32(l.router.w as usize + v * 4);
                        let g = v / (group as usize / 8);
                        let sv = half_bits_to_f32(rd16(l.router.s as usize + g * 2));
                        let bv = half_bits_to_f32(rd16(l.router.b as usize + g * 2));
                        for k in 0..8 {
                            let nib = (word >> (k * 4)) & 0xf;
                            acc += (nib as f32 * sv + bv)
                                * half_bits_to_f32(xall[v * 8 + k]);
                        }
                    }
                    eprintln!("  rlog[0] got {:.6}  want {:.6}", rl[0], acc);
                    eprintln!("  xn rms {:.6}",
                        (xall.iter().map(|&h| {
                            let f = half_bits_to_f32(h); f * f
                        }).sum::<f32>() / dm as f32).sqrt());
                }

                let mut om = l.moe;
                let mut gelu = 0i32;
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
                f_rd.launch(((dm as u32).div_ceil(256), nb, 1), (256, 1, 1), 0, &mut [
                    parts.ptr_arg(), selw.ptr_arg(), x.ptr_arg(),
                    arg(&mut dmu), arg(&mut ktop), arg(&mut nb),
                ])
                .unwrap();
            }

            let mut fno = final_norm;
            f_norm
                .launch((nb, 1, 1), (256, 1, 1), 0, &mut [
                    x.ptr_arg(), art.weights().ptr_arg(), xn.ptr_arg(),
                    arg(&mut fno), arg(&mut dmu), arg(&mut eps),
                    arg(&mut nb), arg(&mut zero_i32),
                ])
                .unwrap();
            let mut ph = head;
            let (mut hxs, mut hos) = (dm as u32, vocab as u32);
            f_mv.launch((ph.rows, nb, 1), (128, 1, 1), 0, &mut [
                art.weights().ptr_arg(), xn.ptr_arg(), logits_h.ptr_arg(),
                arg(&mut ph), arg(&mut nb), arg(&mut hxs), arg(&mut hos),
            ])
            .unwrap();
            half_to_float(&d, &mdec, &logits_h, &logits, (n * vocab) as u32);
            if dump_logits && steps == 0 {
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
            f_argmax
                .launch((nb, 1, 1), (1024, 1, 1), 0, &mut [
                    logits.ptr_arg(), arg(&mut vs), out_tok.ptr_arg(), arg(&mut nb),
                ])
                .unwrap();
        }

        let toks: Vec<u32> = out_tok.download(n).unwrap();
        lat.push(t_step.elapsed().as_secs_f64() * 1e6);
        steps += 1;

        let ids: Vec<u64> = sched.seqs().iter().map(|s| s.id).collect();
        // A sequence still consuming its prompt feeds the next prompt
        // token rather than what it sampled, and its sampled token is
        // not part of the output.
        let mut feed = toks.clone();
        for (i, id) in ids.iter().enumerate() {
            match prompt_left.get_mut(id) {
                Some(rest) if !rest.is_empty() => {
                    feed[i] = rest.remove(0);
                }
                _ => {
                    live.entry(*id).or_default().push(toks[i]);
                }
            }
        }
        sched.advance(&feed, &|_| false);
        for (id, _why) in sched.retire() {
            produced.push((id, live.remove(&id).unwrap_or_default()));
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let total_tokens: usize = steps * sched.stats.mean_width().round() as usize;
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| lat[((lat.len().saturating_sub(1)) as f64 * q) as usize];

    println!();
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
    println!(
        "  first sequence: {}",
        first.iter().take(12).map(|t| t.to_string()).collect::<Vec<_>>().join(",")
    );
    if same {
        println!("  all {} sequences IDENTICAL", produced.len());
    } else {
        println!("  SEQUENCES DIVERGED -- they share a prompt and decode greedily");
        for (id, t) in produced.iter().take(4) {
            println!(
                "    seq {id}: {}",
                t.iter().take(8).map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            );
        }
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
/// same point. Magnitudes diverge long before tokens do.
fn rms_half(b: &DeviceBuffer, n: usize) -> f32 {
    let h: Vec<u16> = b.download(n).unwrap();
    let s: f32 = h
        .iter()
        .map(|&x| {
            let v = half_bits_to_f32(x);
            v * v
        })
        .sum();
    (s / n as f32).sqrt()
}

fn half_bits_to_f32(h: u16) -> f32 {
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
