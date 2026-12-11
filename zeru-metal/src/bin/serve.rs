//! Batched Metal serving: an OpenAI-compatible endpoint over continuous
//! batching.
//!
//! The scheduler (`zeru_runtime::batch`) and the HTTP layer
//! (`zeru_runtime::http`) are shared with the CUDA server; what is here
//! is the Metal decode step. One command buffer per step runs every
//! live sequence together, so the per-token kernel launch cost is paid
//! once for the batch rather than once per request.
//!
//! Prompts are walked through the same batched step as decode. A
//! dedicated prefill pass is faster, but this is one code path instead
//! of two, and the second path is where prefill was got wrong twice.

use std::collections::{HashMap, VecDeque};
use zeru_format::tokenizer::Tokenizer;
use zeru_metal::attention::AttnParams;
use zeru_metal::batched::{BATCHED_MATMUL_SRC, BATCHED_MOE_SRC, BATCHED_SRC};
use zeru_metal::binding::Bound;
use zeru_metal::device::Storage;
use zeru_metal::*;
use zeru_runtime::batch::Batch;
use zeru_runtime::http::{self, Event, Request, Serving};

/// Draw one token from `logits`, with the same semantics as CUDA's
/// `sample_body`.
///
/// Host-side rather than a kernel: the logits are already in a Shared
/// buffer the CPU can read, the scan runs once per token against a
/// matvec that reads the whole weight matrix, and a serial walk in a
/// fixed order is what makes a seed reproduce.
///
/// Order matters and is not arbitrary:
///   1. top_k sets a floor on the logit, chosen by RANK not value, so
///      ties cannot smuggle in more than k candidates.
///   2. top_p raises that floor to the smallest nucleus reaching p.
///   3. The draw walks the survivors in index order against a uniform.
/// The argmax always survives, whatever p is, so a degenerate p can
/// never leave the set empty.
fn sample(logits: &[f32], c: &zeru_runtime::http::Sampling, rng: &mut u64) -> u32 {
    let n = logits.len();
    let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            arg = i;
        }
    }
    // Greedy is the exact argmax path, taken before any sampling work,
    // so nothing measured before sampling existed can move.
    if c.temperature <= 0.0 {
        return arg as u32;
    }
    let inv_t = 1.0 / c.temperature;

    // --- the floor from top_k, by rank -----------------------------
    let mut floor = f32::NEG_INFINITY;
    let k = c.top_k as usize;
    if k > 0 && k < n {
        let mut v: Vec<f32> = logits.to_vec();
        // Partial order is enough: we only need the k-th largest.
        v.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        floor = v[k - 1];
    }

    // --- raise it to the top_p nucleus -----------------------------
    let mass = |cut: f32| -> f64 {
        logits
            .iter()
            .filter(|&&v| v >= cut)
            .map(|&v| (((v - best) * inv_t) as f64).exp())
            .sum()
    };
    let mut cut = floor;
    if c.top_p > 0.0 && c.top_p < 1.0 {
        let total = mass(floor);
        if total > 0.0 {
            // Keep the SMALLEST set whose mass reaches p: sort the
            // survivors and walk down until the cumulative share
            // crosses it. Bisection on the logit, as the kernel does,
            // needs a bracket; sorting is exact and n is one vocab.
            let mut v: Vec<f32> = logits.iter().copied().filter(|&x| x >= floor).collect();
            v.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let mut acc = 0.0f64;
            for &x in &v {
                acc += (((x - best) * inv_t) as f64).exp();
                cut = x;
                if acc / total >= c.top_p as f64 {
                    break;
                }
            }
        }
    }
    // The single most likely token always survives.
    if cut > best {
        cut = best;
    }

    let norm = mass(cut);
    if norm <= 0.0 {
        // Everything underflowed; greedy is the only safe answer.
        return arg as u32;
    }

    // xorshift64*, advanced once per token so a seeded run reproduces.
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64) / ((1u64 << 53) as f64);

    let target = u * norm;
    let mut acc = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v < cut {
            continue;
        }
        acc += (((v - best) * inv_t) as f64).exp();
        if acc >= target {
            return i as u32;
        }
    }
    arg as u32
}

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
    gelu: u32,
}

/// Which chat template the tokenizer implies.
///
/// Read from the special tokens the artifact carries, never from the
/// model's name: the name is metadata a user can change, the tokens are
/// what the model was trained against.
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
    // Looked up directly rather than probed through `encode`: encode
    // prepends the post-processor's BOS, so every name would come back
    // as two ids and every stop token would be silently dropped --
    // which leaves generation running to the length limit.
    [
        "<|im_end|>",
        "<|endoftext|>",
        "<end_of_turn>",
        "</s>",
        "<eos>",
    ]
    .iter()
    .filter_map(|name| t.special_id(name))
    .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: serve <artifact.zeru> [--port N] [--batch N] [--tokens N] [--prompt S]");
        std::process::exit(2);
    }
    let path = &a[1];
    let flag = |name: &str| -> Option<String> {
        a.iter()
            .position(|x| x == name)
            .and_then(|i| a.get(i + 1))
            .cloned()
    };
    let port: Option<u16> = flag("--port").and_then(|v| v.parse().ok());
    let width: usize = flag("--batch").and_then(|v| v.parse().ok()).unwrap_or(8);
    let n_new: usize = flag("--tokens").and_then(|v| v.parse().ok()).unwrap_or(32);
    let prompt_text = flag("--prompt");

    let d = device::Device::new().expect("metal device");
    let art = artifact::Artifact::open(path, &d).expect("open artifact");
    let h = *art.header();
    let shape = h.shape;
    let dm = shape.d_model as usize;
    let hd = shape.head_dim as usize;
    let ffn = shape.ffn_dim as usize;
    let vocab = shape.vocab_size as usize;
    let group = shape.quant_group;
    let eps = shape.rms_eps;
    let theta = shape.rope_theta;

    use zeru_format::header::flags as hf;
    let sandwich = h.flags & hf::SANDWICH_NORMS != 0;
    let offset_one = u32::from(h.flags & hf::NORM_OFFSET_ONE != 0);
    let scale_embeddings = h.flags & hf::SCALE_EMBEDDINGS != 0;
    let embed_scale = {
        let v = (dm as f32).sqrt();
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        f32::from_bits((b + 0x7fff + lsb) & 0xffff_0000)
    };

    let b = zeru_metal::binding::walk(&art);
    let layers = b.layers;
    let n_layers = layers.len();
    let is_dense = shape.n_experts == 0;
    let na = if is_dense {
        1
    } else {
        shape.n_experts_active as usize
    };

    eprintln!(
        "artifact: {:.2} GB, {} layers, {}/{} experts, vocab {}",
        art.file_len() as f64 / 1e9,
        shape.n_layers,
        shape.n_experts_active,
        shape.n_experts,
        vocab
    );

    // --- pipelines -------------------------------------------------
    let lb = d.compile(BATCHED_SRC).expect("batched shaders");
    let lbm = d
        .compile(BATCHED_MATMUL_SRC)
        .expect("batched matmul shaders");
    let lbe = d.compile(BATCHED_MOE_SRC).expect("batched moe shaders");
    let p = |lib: &device::Library, n: &str| d.pipeline(lib, n).expect(n);
    let p_norm = p(&lb, "rmsnorm_batch");
    let p_accum = p(&lb, "accum_scaled_batch");
    let p_norm_accum = p(&lb, "norm_then_accum_batch");
    // rmsnorm_heads_batch exists for Qwen3, which norms each attention
    // head separately. None of the models verified here use it: OLMoE,
    // the only one with q/k norms, norms the whole projection. Bound
    // when a model that needs it is wired up, not before.
    let _p_qknorm = p(&lb, "rmsnorm_heads_batch");
    let p_embed = p(&lb, "embed_lookup_batch");
    let p_embed_f16 = p(&lb, "embed_lookup_f16_batch");
    let p_scale_embed = p(&lb, "scale_embed_batch");
    let p_rope = p(&lb, "rope_batch");
    let p_kv = p(&lb, "kv_append_batch");
    let p_softcap = p(&lb, "softcap_logits_batch");
    let p_argmax = p(&lb, "argmax_batch");
    let p_q4 = p(&lbm, "q4_matvec_batch");
    let p_deq = p(&lbm, "q4_dequantise_mtl");
    let p_sg = p(&lbm, "q4_gemm_sg");
    let p_actmul = p(&lbm, "ffn_act_mul_sg");
    let p_r4 = p(&lbm, "q4_matvec_rows4");
    let p_qkv = p(&lbm, "q4_qkv_fused_mtl");
    // Split-K: several threadgroups share one weight row, each taking
    // a slice of K and atomically accumulating. A threadgroup that
    // walks all of K serially cannot keep enough loads in flight;
    // measured, halving K nearly doubled bandwidth.
    let p_sk = p(&lbm, "q4_matvec_splitk");
    let p_zero = p(&lbm, "zero_f32");
    let p_gusk = p(&lbe, "moe_gate_up_splitk");
    // Chunked attention. The single-dispatch form gives one
    // threadgroup per (seq, head) -- 8 on a batch-1 Gemma-2 against a
    // 10-core GPU -- and measured 10.3 ms of a 27.6 ms step. The chunk
    // axis splits the KV scan the way the CUDA backend already does.
    let p_attnc = p(&lbm, "paged_attention_chunked");
    // head_dim split across lanes instead of replicated per thread.
    let p_attnl = p(&lbm, "paged_attention_lane");
    // Default on: measured 1.07x to 1.31x across every local model,
    // with identical output at batch 1, 4, 8 and 16. ZERU_NO_ATTN_LANE
    // falls back to the replicated-accumulator kernel.
    let attn_lane = std::env::var("ZERU_NO_ATTN_LANE").is_err();
    // Norm threadgroup width. 256 measured, 512 and 1024 are flat --
    // the row sum already reduces across simdgroups, so a wider group
    // buys nothing at these model widths.
    let norm_tg: usize = std::env::var("ZERU_NORM_TG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let p_merge = p(&lbm, "attention_merge_batch");
    let n_chunks: u32 = std::env::var("ZERU_ATTN_CHUNKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let p_comb = p(&lbe, "moe_act_combine");
    let splitk_ffn: u32 = std::env::var("ZERU_SPLITK_FFN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    // Diagnostic: skip a named class of dispatch so its cost shows up
    // as the difference. Output is garbage with any of these set --
    // this measures where the time goes, not what the model says.
    let skip = std::env::var("ZERU_SKIP").unwrap_or_default();
    // No skip_head: the lm_head runs once per step, outside the layer
    // loop, and its cost shows up in the baseline either way.
    let (skip_norm, skip_attn, skip_rope) = (
        skip.contains("norm"),
        skip.contains("attn"),
        skip.contains("rope"),
    );
    let splitk: u32 = std::env::var("ZERU_SPLITK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let r4 = std::env::var("ZERU_R4").is_ok();
    const NR0: usize = 4;
    let nsg: usize = std::env::var("ZERU_NSG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let rows_per_tg = NR0 * nsg;
    let p_cast = p(&lbm, "cast_f32_f16_batch");
    let p_attn = p(&lbm, "paged_attention_batch");
    let p_gu = p(&lbe, "moe_gate_up_batch");
    let p_dn = p(&lbe, "moe_down_batch");
    let p_rd = p(&lbe, "moe_reduce_batch");
    let p_router = p(&lbe, "router_topk_batch");

    // --- buffers, sized for the batch width ------------------------
    let page = 16u32;
    let max_ctx: u32 = shape.max_seq_len.min(2048);
    let pages_per_seq = max_ctx.div_ceil(page);
    let total_pages = pages_per_seq * width as u32;
    let qdim = shape.n_heads as usize * hd;
    let kvdim = shape.n_kv_heads as usize * hd;

    let nb = |n: usize| d.new_buffer(n, Storage::Shared).unwrap();
    let x = nb(width * dm * 2);
    // Rounded up to 8 rows: the simdgroup GEMM loads 8x8 fragments, so
    // a batch of 1 still has it reading rows 0..7 of the activation.
    // Without the padding that read runs past the buffer and the
    // accumulator comes back zero.
    let xn = nb(width.next_multiple_of(8) * dm * 2);
    // f32, not f16: the o-projection writes f32 and the residual
    // accumulate reads f32. Casting to half in between discards ~1e-6
    // per layer, which over sixteen layers moved the argmax.
    let proj = nb(width * dm * 4);
    let tmp = nb(width * qdim.max(dm).max(vocab) * 4);
    // Fused qkv needs three distinct f32 outputs; the serial path
    // reuses `tmp` because each projection is cast away before the
    // next runs.
    let qkv_fuse = std::env::var("ZERU_QKV_FUSE").is_ok();
    let qkv_tq = nb(width * qdim * 4);
    let qkv_tk = nb(width * kvdim * 4);
    let qkv_tv = nb(width * kvdim * 4);
    // f16 scratch for the dequantise-once path. The lm_head is the
    // largest single matmul in the step -- qwen2's vocabulary is
    // 151936 -- so it is where a blocked GEMM has the most to win.
    // Only allocated when the path is on, since it is vocab*dm halves.
    let sg_gemm = std::env::var("ZERU_SG_GEMM").is_ok();
    let sc_head = if sg_gemm {
        Some(nb(vocab * dm * 2))
    } else {
        None
    };
    // FFN scratch. The FFN is 59% of a Gemma-2's weight -- 26 layers
    // of gate, up and down against one lm_head -- so it is where the
    // blocked GEMM has the most left to win. One buffer per matrix,
    // reused across layers.
    let (sc_g, sc_u2, sc_d2, ffn_g, ffn_u) = if sg_gemm && is_dense {
        (
            Some(nb(ffn * dm * 2)),
            Some(nb(ffn * dm * 2)),
            Some(nb(dm * ffn * 2)),
            Some(nb(width.next_multiple_of(8) * ffn * 2)),
            Some(nb(width.next_multiple_of(8) * ffn * 2)),
        )
    } else {
        (None, None, None, None, None)
    };
    let qb = nb(width * qdim * 2);
    let kb = nb(width * kvdim * 2);
    let vb = nb(width * kvdim * 2);
    let ao = nb(width * qdim * 2);
    // Post-q/k-norm projections. Separate buffers rather than in-place,
    // because the norm reads every element to form its scale.
    let qn = nb(width * qdim * 2);
    let kn = nb(width * kvdim * 2);
    // Per-chunk attention partials: accumulator, running max, running
    // sum, one set per (seq, head, chunk).
    let (pacc, pm, pl) = if n_chunks > 1 {
        let slots = width * shape.n_heads as usize * n_chunks as usize;
        (
            Some(nb(slots * hd * 4)),
            Some(nb(slots * 4)),
            Some(nb(slots * 4)),
        )
    } else {
        (None, None, None)
    };
    let acts = nb(width * na * ffn * 2);
    // Split-K gate+up accumulates f32 partials: gate and up halves per
    // slot, combined by moe_act_combine into `acts`.
    let ffn_part = if std::env::var("ZERU_SPLITK_FFN").is_ok() {
        Some(nb(width * na * ffn * 2 * 4))
    } else {
        None
    };
    let parts = nb(width * na * dm * 4);
    let rlog = nb(width * shape.n_experts.max(1) as usize * 4);
    let sel = nb(width * na * 4);
    let selw = nb(width * na * 4);
    let logits = nb(width * vocab * 4);
    let ntok = nb(width * 4);
    let toks = nb(width * 4);
    let posb = nb(width * 4);
    let lensb = nb(width * 4);
    let btab = nb(width * pages_per_seq as usize * 4);

    let kvel = total_pages as usize * page as usize * kvdim;
    let kp: Vec<device::Buffer> = (0..n_layers).map(|_| nb(kvel * 2)).collect();
    let vp: Vec<device::Buffer> = (0..n_layers).map(|_| nb(kvel * 2)).collect();

    // A dense model has one "expert" per sequence, chosen once.
    if is_dense {
        let s: Vec<u32> = vec![0; width * na];
        let w: Vec<f32> = vec![1.0; width * na];
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), sel.contents() as *mut u32, s.len());
            std::ptr::copy_nonoverlapping(w.as_ptr(), selw.contents() as *mut f32, w.len());
        }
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

    let w = art.weights();
    let mut sched = Batch::new(total_pages, page, width);

    // --- HTTP front end --------------------------------------------
    let (tx, rx) = std::sync::mpsc::channel::<Request>();
    let tsec = art.section(h.tokenizer).to_vec();
    let stop = stop_ids(&tsec);
    let style = chat_style(&tsec);
    let stop_set: std::collections::HashSet<u32> = stop.iter().copied().collect();
    let serve_forever = port.is_some();

    if let Some(prt) = port {
        let txc = tx.clone();
        let model = std::path::Path::new(path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "zeru".into());
        let (t1, t2, t3) = (
            Tokenizer::from_bytes(&tsec).expect("tokenizer"),
            Tokenizer::from_bytes(&tsec).expect("tokenizer"),
            Tokenizer::from_bytes(&tsec).expect("tokenizer"),
        );
        let st = stop.clone();
        std::thread::spawn(move || {
            let s = Serving {
                model,
                tx: txc,
                encode: Box::new(move |v: &str| t1.encode(v)),
                decode: Box::new(move |v: &[u32]| t2.decode(v)),
                decode_bytes: Box::new(move |v: &[u32]| t3.decode_bytes(v)),
                stop: st,
                chat: style,
            };
            if let Err(e) = http::listen(&format!("0.0.0.0:{prt}"), s) {
                eprintln!("http: {e}");
            }
        });
    }

    // Without --port the engine runs one fixed workload and exits, which
    // is what the parity script drives.
    if !serve_forever {
        let ids: Vec<u32> = match &prompt_text {
            Some(t) if t.chars().all(|c| c.is_ascii_digit() || c == ',') => {
                t.split(',').filter_map(|v| v.trim().parse().ok()).collect()
            }
            Some(t) => Tokenizer::from_bytes(&tsec).expect("tokenizer").encode(t),
            // Encode real text with THIS artifact's tokenizer. A
            // hardcoded id list is only "The capital of France is" in
            // the vocabulary it was taken from: in Gemma's 256000-token
            // vocabulary those same ids are unrelated text, and the
            // model answered with <end_of_turn> after one token. The
            // benchmark then reported 1.1 tok/s for a working engine.
            None => Tokenizer::from_bytes(&tsec)
                .expect("tokenizer")
                .encode("The capital of France is"),
        };
        for _ in 0..width {
            let _ = tx.send(Request {
                prompt: ids.clone(),
                max_tokens: n_new,
                sampling: Default::default(),
                stop: Vec::new(),
                reply: None,
            });
        }
    }
    drop(tx);

    let mut pending: VecDeque<Request> = VecDeque::new();
    let mut live: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut reply: HashMap<u64, std::sync::mpsc::Sender<Event>> = HashMap::new();
    // Sampling is per request and a batch mixes requests, so both are
    // keyed by sequence id: a slot is reused the moment its sequence
    // retires, and indexing by slot would hand one request's settings
    // to another.
    let mut sampling: HashMap<u64, zeru_runtime::http::Sampling> = HashMap::new();
    let mut rng_state: HashMap<u64, u64> = HashMap::new();
    let mut produced: Vec<(u64, Vec<u32>)> = Vec::new();
    let total_want = width;

    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    let mut tokens_out = 0usize;

    while serve_forever || produced.len() < total_want {
        while let Ok(r) = rx.try_recv() {
            pending.push_back(r);
        }
        // Admit whatever fits. This is the continuous part: it happens
        // every step, not once at the start.
        while sched.len() < width && !pending.is_empty() {
            let want = {
                let r = pending.front().expect("non-empty");
                (r.prompt.len() + r.max_tokens) as u32
            };
            if want > max_ctx {
                let r = pending.pop_front().expect("non-empty");
                if let Some(tx) = r.reply {
                    let _ = tx.send(Event::Refused(format!(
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
                    if let Some(t) = r.reply {
                        reply.insert(id, t);
                    }
                    // A seeded request reproduces; an unseeded one is
                    // mixed with the id and the clock so two concurrent
                    // requests never share a stream.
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
                // Out of pages: leave it queued. That is back-pressure,
                // not an error.
                None => break,
            }
        }

        if sched.is_empty() {
            if !serve_forever && pending.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        }

        let n = sched.len();
        let nb_u = n as u32;
        let lens: Vec<u32> = sched.lengths().iter().map(|v| v + 1).collect();
        let pos: Vec<u32> = sched.lengths();
        let tk: Vec<u32> = sched.tokens();
        let bt = sched.block_tables(pages_per_seq as usize);

        unsafe {
            std::ptr::copy_nonoverlapping(tk.as_ptr(), toks.contents() as *mut u32, n);
            std::ptr::copy_nonoverlapping(pos.as_ptr(), posb.contents() as *mut u32, n);
            std::ptr::copy_nonoverlapping(lens.as_ptr(), lensb.contents() as *mut u32, n);
            std::ptr::copy_nonoverlapping(bt.as_ptr(), btab.contents() as *mut u32, bt.len());
        }

        let cb = d.command_buffer();
        let e = cb.encoder();

        // --- embed -------------------------------------------------
        if b.embed_f16 {
            e.set_pipeline(&p_embed_f16);
            e.set_buffer(0, w);
            e.set_buffer(1, &x);
            e.set_buffer(2, &toks);
            e.set_bytes(3, &b.embed.w);
            e.set_bytes(4, &(dm as u32));
            e.set_bytes(5, &nb_u);
        } else {
            e.set_pipeline(&p_embed);
            e.set_buffer(0, w);
            e.set_buffer(1, &x);
            e.set_buffer(2, &toks);
            e.set_bytes(3, &b.embed.w);
            e.set_bytes(4, &b.embed.s);
            e.set_bytes(5, &b.embed.b);
            e.set_bytes(6, &(dm as u32));
            e.set_bytes(7, &group);
            e.set_bytes(8, &nb_u);
        }
        e.dispatch((dm, n, 1), (64, 1, 1));

        if scale_embeddings {
            e.set_pipeline(&p_scale_embed);
            e.set_buffer(0, &x);
            e.set_bytes(1, &(dm as u32));
            e.set_bytes(2, &embed_scale);
            e.set_bytes(3, &nb_u);
            e.dispatch((dm, n, 1), (64, 1, 1));
        }

        for (li, l) in layers.iter().enumerate() {
            let window = if shape.sliding_period == 0
                || (li as u32 + 1).is_multiple_of(shape.sliding_period)
            {
                0
            } else {
                shape.window
            };
            let mut ap = AttnParams::new(
                nb_u,
                shape.n_heads,
                shape.n_kv_heads,
                hd as u32,
                page,
                pages_per_seq,
            )
            .unwrap_or_else(|err| panic!("attention params rejected: {err}"));
            ap.scale = 1.0 / shape.attn_scalar.max(1.0).sqrt();
            ap.softcap = shape.attn_softcap;
            ap.window = window;

            // --- norm1 ---------------------------------------------
            if !skip_norm {
                e.set_pipeline(&p_norm);
                e.set_buffer(0, &x);
                e.set_buffer(1, w);
                e.set_buffer(2, &xn);
                e.set_bytes(3, &l.norm1);
                e.set_bytes(4, &(dm as u32));
                e.set_bytes(5, &eps);
                e.set_bytes(6, &nb_u);
                e.set_bytes(7, &offset_one);
                e.dispatch((n, 1, 1), (norm_tg, 1, 1));
            }

            // --- q, k, v -------------------------------------------
            if qkv_fuse {
                // One dispatch over the concatenated row space instead
                // of three. A step spends ~46us per dispatch, so this
                // is two fewer per layer.
                let (pq, pk, pv) = (q4(&l.q), q4(&l.k), q4(&l.v));
                let rows_all = (l.q.rows + l.k.rows + l.v.rows) as usize;
                e.set_pipeline(&p_qkv);
                e.set_buffer(0, w);
                e.set_buffer(1, &xn);
                e.set_buffer(2, &qkv_tq);
                e.set_buffer(3, &qkv_tk);
                e.set_buffer(4, &qkv_tv);
                e.set_bytes(5, &pq);
                e.set_bytes(6, &pk);
                e.set_bytes(7, &pv);
                e.set_bytes(8, &nb_u);
                e.set_bytes(9, &(dm as u32));
                e.dispatch((rows_all, n, 1), (matmul::BEST_THREADS_PER_GROUP, 1, 1));

                for (src, dst, outn) in [
                    (&qkv_tq, &qb, qdim),
                    (&qkv_tk, &kb, kvdim),
                    (&qkv_tv, &vb, kvdim),
                ] {
                    e.set_pipeline(&p_cast);
                    e.set_buffer(0, src);
                    e.set_buffer(1, dst);
                    e.set_bytes(2, &(outn as u32));
                    e.set_bytes(3, &(outn as u32));
                    e.set_bytes(4, &(outn as u32));
                    e.set_bytes(5, &nb_u);
                    e.dispatch((outn, n, 1), (64, 1, 1));
                }
            } else {
                for (bd, dst, outn) in [(&l.q, &qb, qdim), (&l.k, &kb, kvdim), (&l.v, &vb, kvdim)] {
                    let pq = q4(bd);
                    if splitk > 1 {
                        // Accumulating, so the target must start at zero.
                        let nel = (n * outn) as u32;
                        e.set_pipeline(&p_zero);
                        e.set_buffer(0, &tmp);
                        e.set_bytes(1, &nel);
                        e.dispatch(((nel as usize).div_ceil(256), 1, 1), (256, 1, 1));

                        e.set_pipeline(&p_sk);
                        e.set_buffer(0, w);
                        e.set_buffer(1, &xn);
                        e.set_buffer(2, &tmp);
                        e.set_bytes(3, &pq);
                        e.set_bytes(4, &nb_u);
                        e.set_bytes(5, &(dm as u32));
                        e.set_bytes(6, &(outn as u32));
                        e.set_bytes(7, &splitk);
                        e.dispatch(
                            (bd.rows as usize, splitk as usize, n),
                            (matmul::BEST_THREADS_PER_GROUP, 1, 1),
                        );
                    } else {
                        e.set_pipeline(if r4 { &p_r4 } else { &p_q4 });
                        e.set_buffer(0, w);
                        e.set_buffer(1, &xn);
                        e.set_buffer(2, &tmp);
                        e.set_bytes(3, &pq);
                        e.set_bytes(4, &nb_u);
                        e.set_bytes(5, &(dm as u32));
                        e.set_bytes(6, &(outn as u32));
                        e.dispatch(
                            if r4 {
                                ((bd.rows as usize).div_ceil(rows_per_tg), n, 1)
                            } else {
                                (bd.rows as usize, n, 1)
                            },
                            if r4 {
                                (nsg * 32, 1, 1)
                            } else {
                                (matmul::BEST_THREADS_PER_GROUP, 1, 1)
                            },
                        );
                    }

                    e.set_pipeline(&p_cast);
                    e.set_buffer(0, &tmp);
                    e.set_buffer(1, dst);
                    e.set_bytes(2, &(outn as u32));
                    e.set_bytes(3, &(outn as u32));
                    e.set_bytes(4, &(outn as u32));
                    e.set_bytes(5, &nb_u);
                    e.dispatch((outn, n, 1), (64, 1, 1));
                }
            }

            // --- q/k norms, where the artifact carries them --------
            //
            // RMSNorm over the FULL projection, before the head
            // reshape, matching mlx_lm and `run`. NOT the per-head
            // norm: OLMoE is the only one of our models with q/k norms
            // and it norms the whole 2048-wide projection as one. Using
            // the per-head kernel here computed 16 separate scales
            // instead of one, which left the first few tokens right --
            // the residual is small early -- and drifted into a stuck
            // repeat from about position 8.
            if l.q_norm != 0 {
                if !skip_norm {
                    e.set_pipeline(&p_norm);
                    e.set_buffer(0, &qb);
                    e.set_buffer(1, w);
                    e.set_buffer(2, &qn);
                    e.set_bytes(3, &l.q_norm);
                    e.set_bytes(4, &(qdim as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }

                if !skip_norm {
                    e.set_pipeline(&p_norm);
                    e.set_buffer(0, &kb);
                    e.set_buffer(1, w);
                    e.set_buffer(2, &kn);
                    e.set_bytes(3, &l.k_norm);
                    e.set_bytes(4, &(kvdim as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }
            }
            // Post-norm buffers where the family has q/k norms, the raw
            // projections where it does not.
            let (qsrc, ksrc) = if l.q_norm != 0 {
                (&qn, &kn)
            } else {
                (&qb, &kb)
            };

            // --- RoPE, at each sequence's own position -------------
            // qsrc/ksrc, NOT qb/kb: on a family with q/k norms the
            // normalised projections live in qn/kn, and roping the raw
            // ones rotates a buffer nothing downstream reads while the
            // KV write and attention see unrotated vectors.
            if !skip_rope {
                e.set_pipeline(&p_rope);
                e.set_buffer(0, qsrc);
                e.set_buffer(1, &posb);
                e.set_bytes(2, &shape.n_heads);
                e.set_bytes(3, &(hd as u32));
                e.set_bytes(4, &theta);
                e.set_bytes(5, &nb_u);
                e.dispatch((hd / 2, shape.n_heads as usize, n), (32, 1, 1));
            }

            if !skip_rope {
                e.set_pipeline(&p_rope);
                e.set_buffer(0, ksrc);
                e.set_buffer(1, &posb);
                e.set_bytes(2, &shape.n_kv_heads);
                e.set_bytes(3, &(hd as u32));
                e.set_bytes(4, &theta);
                e.set_bytes(5, &nb_u);
                e.dispatch((hd / 2, shape.n_kv_heads as usize, n), (32, 1, 1));
            }

            // --- write this token's KV, then attend ----------------
            if !skip_rope {
                e.set_pipeline(&p_kv);
                e.set_buffer(0, ksrc);
                e.set_buffer(1, &vb);
                e.set_buffer(2, &kp[li]);
                e.set_buffer(3, &vp[li]);
                e.set_buffer(4, &btab);
                e.set_buffer(5, &lensb);
                e.set_bytes(6, &shape.n_kv_heads);
                e.set_bytes(7, &(hd as u32));
                e.set_bytes(8, &page);
                e.set_bytes(9, &pages_per_seq);
                e.set_bytes(10, &nb_u);
                e.dispatch((kvdim, n, 1), (64, 1, 1));
            }

            if !skip_attn {
                if let (Some(pa), Some(pmm), Some(pll)) = (pacc.as_ref(), pm.as_ref(), pl.as_ref())
                {
                    e.set_pipeline(&p_attnc);
                    e.set_buffer(0, qsrc);
                    e.set_buffer(1, &kp[li]);
                    e.set_buffer(2, &vp[li]);
                    e.set_buffer(3, &btab);
                    e.set_buffer(4, &lensb);
                    e.set_buffer(5, pa);
                    e.set_buffer(6, pmm);
                    e.set_buffer(7, pll);
                    e.set_bytes(8, &ap);
                    e.set_bytes(9, &n_chunks);
                    e.dispatch(
                        (n, shape.n_heads as usize, n_chunks as usize),
                        (attention::BEST_THREADS_PER_GROUP, 1, 1),
                    );

                    e.set_pipeline(&p_merge);
                    e.set_buffer(0, pa);
                    e.set_buffer(1, pmm);
                    e.set_buffer(2, pll);
                    e.set_buffer(3, &ao);
                    e.set_bytes(4, &ap);
                    e.set_bytes(5, &n_chunks);
                    e.dispatch((n, shape.n_heads as usize, 1), (hd.min(256), 1, 1));
                } else {
                    e.set_pipeline(if attn_lane { &p_attnl } else { &p_attn });
                    e.set_buffer(0, qsrc);
                    e.set_buffer(1, &kp[li]);
                    e.set_buffer(2, &vp[li]);
                    e.set_buffer(3, &btab);
                    e.set_buffer(4, &lensb);
                    e.set_buffer(5, &ao);
                    e.set_bytes(6, &ap);
                    // The lane kernel is one simdgroup per (seq, head): every
                    // lane walks the sequence and owns a slice of head_dim.
                    e.dispatch(
                        (n, shape.n_heads as usize, 1),
                        if attn_lane {
                            (32, 1, 1)
                        } else {
                            (attention::BEST_THREADS_PER_GROUP, 1, 1)
                        },
                    );
                }
            }

            // ZERU_SERVE_STAGE=<name> dumps the first few values of a
            // layer-0 buffer, so the two paths can be compared stage by
            // stage the way run's ZERU_STAGE does.
            let stage_li: usize = std::env::var("ZERU_SERVE_STAGE_LAYER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if li == stage_li {
                if let Ok(want) = std::env::var("ZERU_SERVE_STAGE") {
                    macro_rules! dump {
                        ($nm:literal, $buf:expr, $len:expr) => {
                            if want == $nm {
                                e.end();
                                cb.commit_and_wait();
                                let v: &[u16] = unsafe {
                                    core::slice::from_raw_parts($buf.contents() as *const u16, $len)
                                };
                                let vals: Vec<f32> =
                                    v[..$len.min(8)].iter().map(|&b| half_to_f32(b)).collect();
                                eprintln!("  {:<10} {:?}", $nm, vals);
                                std::process::exit(0);
                            }
                        };
                    }
                    dump!("norm1", xn, dm);
                    dump!("q", qb, qdim);
                    dump!("k", kb, kvdim);
                    dump!("v", vb, kvdim);
                    dump!("rope_q", qsrc, qdim);
                    dump!("rope_k", ksrc, kvdim);
                    dump!("attn", ao, qdim);
                }
            }

            // --- output projection ---------------------------------

            // Straight into `proj` as f32, with no cast: `run` does the
            // same and the residual accumulate below reads f32.
            let po = q4(&l.o);
            e.set_pipeline(if r4 { &p_r4 } else { &p_q4 });
            e.set_buffer(0, w);
            e.set_buffer(1, &ao);
            e.set_buffer(2, &proj);
            e.set_bytes(3, &po);
            e.set_bytes(4, &nb_u);
            e.set_bytes(5, &(qdim as u32));
            e.set_bytes(6, &(dm as u32));
            e.dispatch(
                if r4 {
                    ((dm).div_ceil(rows_per_tg), n, 1)
                } else {
                    (dm, n, 1)
                },
                if r4 {
                    (nsg * 32, 1, 1)
                } else {
                    (matmul::BEST_THREADS_PER_GROUP, 1, 1)
                },
            );

            // --- residual + norm2 ----------------------------------
            if sandwich {
                // Gemma norms the attention OUTPUT and adds that to the
                // residual; the MLP input comes from a separate
                // pre-feedforward norm.
                if !skip_norm {
                    e.set_pipeline(&p_norm_accum);
                    e.set_buffer(0, &x);
                    // `proj`, not `tmp`: the o-projection writes f32 there.
                    e.set_buffer(1, &proj);
                    e.set_buffer(2, w);
                    e.set_bytes(3, &l.norm2);
                    e.set_bytes(4, &(dm as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }

                if !skip_norm {
                    e.set_pipeline(&p_norm);
                    e.set_buffer(0, &x);
                    e.set_buffer(1, w);
                    e.set_buffer(2, &xn);
                    e.set_bytes(3, &l.pre_ffn);
                    e.set_bytes(4, &(dm as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }
            } else {
                // Accumulate, then norm: two dispatches, as `run` does.
                // The fused version differs by one f16 ULP per element.
                let one = 1.0f32;
                if !skip_norm {
                    e.set_pipeline(&p_accum);
                    e.set_buffer(0, &x);
                    e.set_buffer(1, &proj);
                    e.set_bytes(2, &one);
                    e.set_bytes(3, &(dm as u32));
                    e.set_bytes(4, &nb_u);
                    e.dispatch((dm, n, 1), (64, 1, 1));
                }

                if !skip_norm {
                    e.set_pipeline(&p_norm);
                    e.set_buffer(0, &x);
                    e.set_buffer(1, w);
                    e.set_buffer(2, &xn);
                    e.set_bytes(3, &l.norm2);
                    e.set_bytes(4, &(dm as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }
            }

            if li == stage_li {
                if std::env::var("ZERU_SERVE_STAGE").as_deref() == Ok("ffn_in") {
                    e.end();
                    cb.commit_and_wait();
                    let v: &[u16] =
                        unsafe { core::slice::from_raw_parts(xn.contents() as *const u16, dm) };
                    let vals: Vec<f32> = v[..8].iter().map(|&b| half_to_f32(b)).collect();
                    eprintln!("  ffn_in     {vals:?}");
                    std::process::exit(0);
                }
            }

            // --- route, where there are experts to route to --------
            if !is_dense {
                let pr = q4(&l.router);
                e.set_pipeline(if r4 { &p_r4 } else { &p_q4 });
                e.set_buffer(0, w);
                e.set_buffer(1, &xn);
                e.set_buffer(2, &rlog);
                e.set_bytes(3, &pr);
                e.set_bytes(4, &nb_u);
                e.set_bytes(5, &(dm as u32));
                e.set_bytes(6, &shape.n_experts);
                e.dispatch(
                    (shape.n_experts as usize, n, 1),
                    (matmul::BEST_THREADS_PER_GROUP, 1, 1),
                );

                e.set_pipeline(&p_router);
                e.set_buffer(0, &rlog);
                e.set_buffer(1, &sel);
                e.set_buffer(2, &selw);
                e.set_bytes(3, &shape.n_experts);
                e.set_bytes(4, &(na as u32));
                e.set_bytes(5, &l.norm_topk);
                e.set_bytes(6, &nb_u);
                e.dispatch((n, 1, 1), (64, 1, 1));
            }

            // --- FFN ------------------------------------------------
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
                gelu: u32::from(b.dense_gelu),
            };
            // Gated on width, like the CUDA path: the unpack is per
            // layer per step and flat in batch, so it only pays once
            // there are enough activation rows to amortise it.
            // Measured on gemma2, M5: 0.22x at batch 1, 0.78x at 8,
            // 1.20x at 16.
            let sg_min: usize = std::env::var("ZERU_SG_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16);
            if n >= sg_min {
                if let (Some(sg), Some(su), Some(sd), Some(fg), Some(fu)) = (
                    sc_g.as_ref(),
                    sc_u2.as_ref(),
                    sc_d2.as_ref(),
                    ffn_g.as_ref(),
                    ffn_u.as_ref(),
                ) {
                    // Unpack gate, up and down once, then three GEMMs.
                    // The FFN is 59% of a Gemma-2's weight, so this is
                    // where the blocked kernel has the most to win.
                    let qg = q4(&l.gate);
                    let qu = q4(&l.up);
                    let qd = q4(&l.down);
                    let wg = (l.gate.rows as usize * l.gate.cols as usize) / 8;
                    let wd = (l.down.rows as usize * l.down.cols as usize) / 8;
                    for (qq, dst, nw) in [(&qg, sg, wg), (&qu, su, wg), (&qd, sd, wd)] {
                        e.set_pipeline(&p_deq);
                        e.set_buffer(0, w);
                        e.set_buffer(1, dst);
                        e.set_bytes(2, qq);
                        e.dispatch((nw.div_ceil(256), 1, 1), (256, 1, 1));
                    }
                    let (fm, fnn, fk) = (ffn as u32, n as u32, dm as u32);
                    for (src, dst) in [(sg, fg), (su, fu)] {
                        e.set_pipeline(&p_sg);
                        e.set_buffer(0, src);
                        e.set_buffer(1, &xn);
                        e.set_buffer(2, dst);
                        e.set_bytes(3, &fm);
                        e.set_bytes(4, &fnn);
                        e.set_bytes(5, &fk);
                        e.set_bytes(6, &(ffn as u32));
                        e.dispatch((ffn.div_ceil(32), n.div_ceil(8), 1), (128, 1, 1));
                    }
                    let nel = (n * ffn) as u32;
                    let gelu_u = u32::from(b.dense_gelu);
                    e.set_pipeline(&p_actmul);
                    e.set_buffer(0, fg);
                    e.set_buffer(1, fu);
                    e.set_buffer(2, &acts);
                    e.set_bytes(3, &nel);
                    e.set_bytes(4, &gelu_u);
                    e.dispatch(((n * ffn).div_ceil(256), 1, 1), (256, 1, 1));

                    let (dmm, dkk) = (dm as u32, ffn as u32);
                    e.set_pipeline(&p_sg);
                    e.set_buffer(0, sd);
                    e.set_buffer(1, &acts);
                    e.set_buffer(2, &parts);
                    e.set_bytes(3, &dmm);
                    e.set_bytes(4, &fnn);
                    e.set_bytes(5, &dkk);
                    e.set_bytes(6, &(dm as u32));
                    e.dispatch((dm.div_ceil(32), n.div_ceil(8), 1), (128, 1, 1));
                } else if let Some(fp) = ffn_part.as_ref().filter(|_| splitk_ffn > 1) {
                    // gate+up with K split across threadgroups, then one
                    // pass to apply the activation and narrow to f16.
                    let nz = (n * na * ffn * 2) as u32;
                    e.set_pipeline(&p_zero);
                    e.set_buffer(0, fp);
                    e.set_bytes(1, &nz);
                    e.dispatch(((nz as usize).div_ceil(256), 1, 1), (256, 1, 1));

                    e.set_pipeline(&p_gusk);
                    e.set_buffer(0, w);
                    e.set_buffer(1, &xn);
                    e.set_buffer(2, &sel);
                    e.set_buffer(3, fp);
                    e.set_bytes(4, &om);
                    e.set_bytes(5, &nb_u);
                    e.set_bytes(6, &splitk_ffn);
                    e.dispatch((ffn * splitk_ffn as usize, na, n), (64, 1, 1));

                    let nel = (n * na * ffn) as u32;
                    let gelu_u = u32::from(b.dense_gelu);
                    e.set_pipeline(&p_comb);
                    e.set_buffer(0, fp);
                    e.set_buffer(1, &acts);
                    e.set_bytes(2, &(ffn as u32));
                    e.set_bytes(3, &nel);
                    e.set_bytes(4, &gelu_u);
                    e.dispatch(((nel as usize).div_ceil(256), 1, 1), (256, 1, 1));

                    e.set_pipeline(&p_dn);
                    e.set_buffer(0, w);
                    e.set_buffer(1, &acts);
                    e.set_buffer(2, &sel);
                    e.set_buffer(3, &parts);
                    e.set_bytes(4, &om);
                    e.set_bytes(5, &nb_u);
                    e.dispatch((dm, na, n), (32, 1, 1));
                } else {
                    e.set_pipeline(&p_gu);
                    e.set_buffer(0, w);
                    e.set_buffer(1, &xn);
                    e.set_buffer(2, &sel);
                    e.set_buffer(3, &acts);
                    e.set_bytes(4, &om);
                    e.set_bytes(5, &nb_u);
                    e.dispatch((ffn, na, n), (64, 1, 1));

                    e.set_pipeline(&p_dn);
                    e.set_buffer(0, w);
                    e.set_buffer(1, &acts);
                    e.set_buffer(2, &sel);
                    e.set_buffer(3, &parts);
                    e.set_bytes(4, &om);
                    e.set_bytes(5, &nb_u);
                    e.dispatch((dm, na, n), (32, 1, 1));
                }
            } else {
                e.set_pipeline(&p_gu);
                e.set_buffer(0, w);
                e.set_buffer(1, &xn);
                e.set_buffer(2, &sel);
                e.set_buffer(3, &acts);
                e.set_bytes(4, &om);
                e.set_bytes(5, &nb_u);
                e.dispatch((ffn, na, n), (64, 1, 1));

                e.set_pipeline(&p_dn);
                e.set_buffer(0, w);
                e.set_buffer(1, &acts);
                e.set_buffer(2, &sel);
                e.set_buffer(3, &parts);
                e.set_bytes(4, &om);
                e.set_bytes(5, &nb_u);
                e.dispatch((dm, na, n), (32, 1, 1));
            }

            if sandwich {
                if !skip_norm {
                    e.set_pipeline(&p_norm_accum);
                    e.set_buffer(0, &x);
                    e.set_buffer(1, &parts);
                    e.set_buffer(2, w);
                    e.set_bytes(3, &l.post_ffn);
                    e.set_bytes(4, &(dm as u32));
                    e.set_bytes(5, &eps);
                    e.set_bytes(6, &nb_u);
                    e.set_bytes(7, &offset_one);
                    e.dispatch((n, 1, 1), (norm_tg, 1, 1));
                }
            } else {
                e.set_pipeline(&p_rd);
                e.set_buffer(0, &parts);
                e.set_buffer(1, &selw);
                e.set_buffer(2, &x);
                e.set_bytes(3, &(dm as u32));
                e.set_bytes(4, &(na as u32));
                e.set_bytes(5, &nb_u);
                e.dispatch((dm, n, 1), (64, 1, 1));
            }

            // ZERU_SERVE_LAYER=<n> dumps the residual after layer n,
            // the same point and the same form as run's stage!("layer").
        }

        // --- final norm, head, cap, argmax -------------------------
        if !skip_norm {
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &x);
            e.set_buffer(1, w);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &b.final_norm);
            e.set_bytes(4, &(dm as u32));
            e.set_bytes(5, &eps);
            e.set_bytes(6, &nb_u);
            e.set_bytes(7, &offset_one);
            e.dispatch((n, 1, 1), (norm_tg, 1, 1));
        }

        let ph = q4(&b.head);
        // Same gate as the FFN: unpacking a 590 MB head to serve one
        // row of activations costs far more than it saves.
        let sg_min_h: usize = std::env::var("ZERU_SG_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        if let Some(sh) = sc_head.as_ref().filter(|_| n >= sg_min_h) {
            // Unpack the head once, then one blocked GEMM over it.
            let words = (b.head.rows as usize * b.head.cols as usize) / 8;
            e.set_pipeline(&p_deq);
            e.set_buffer(0, w);
            e.set_buffer(1, sh);
            e.set_bytes(2, &ph);
            e.dispatch((words.div_ceil(256), 1, 1), (256, 1, 1));

            // 4 simdgroups per threadgroup, each owning an 8-row slice.
            let (mm, nn, kk) = (vocab as u32, n as u32, dm as u32);
            e.set_pipeline(&p_sg);
            e.set_buffer(0, sh);
            e.set_buffer(1, &xn);
            e.set_buffer(2, &logits);
            e.set_bytes(3, &mm);
            e.set_bytes(4, &nn);
            e.set_bytes(5, &kk);
            e.set_bytes(6, &(vocab as u32));
            e.dispatch((vocab.div_ceil(32), n.div_ceil(8), 1), (128, 1, 1));
        } else {
            e.set_pipeline(if r4 { &p_r4 } else { &p_q4 });
            e.set_buffer(0, w);
            e.set_buffer(1, &xn);
            e.set_buffer(2, &logits);
            e.set_bytes(3, &ph);
            e.set_bytes(4, &nb_u);
            e.set_bytes(5, &(dm as u32));
            e.set_bytes(6, &(vocab as u32));
            e.dispatch(
                if r4 {
                    ((vocab).div_ceil(rows_per_tg), n, 1)
                } else {
                    (vocab, n, 1)
                },
                if r4 {
                    (nsg * 32, 1, 1)
                } else {
                    (matmul::BEST_THREADS_PER_GROUP, 1, 1)
                },
            );
        }

        if shape.final_softcap != 0.0 {
            e.set_pipeline(&p_softcap);
            e.set_buffer(0, &logits);
            e.set_bytes(1, &(vocab as u32));
            e.set_bytes(2, &shape.final_softcap);
            e.set_bytes(3, &nb_u);
            e.dispatch((vocab, n, 1), (64, 1, 1));
        }

        e.set_pipeline(&p_argmax);
        e.set_buffer(0, &logits);
        e.set_buffer(1, &ntok);
        e.set_bytes(2, &(vocab as u32));
        e.set_bytes(3, &nb_u);
        e.dispatch((n, 1, 1), (256, 1, 1));
        e.end();
        cb.commit_and_wait();

        // ZERU_DUMP_STEP=<n> prints the residual's RMS and the top
        // logits at that step, in the same form `run` prints them, so
        // the two paths can be compared at the exact step they diverge.

        // The argmax kernel ran on device for every slot; a slot whose
        // request asked for sampling overrides it here from the same
        // logits. Greedy requests never touch the CPU-side path, so the
        // numbers measured before sampling existed do not move.
        let ids_now: Vec<u64> = sched.seqs().iter().map(|q| q.id).collect();
        let mut sampled: Vec<u32> =
            unsafe { core::slice::from_raw_parts(ntok.contents() as *const u32, n).to_vec() };
        for (k, id) in ids_now.iter().enumerate() {
            let Some(cfg) = sampling.get(id) else {
                continue;
            };
            if cfg.temperature <= 0.0 {
                continue;
            }
            // SAFETY: Shared buffer holding `width * vocab` f32, written
            // by the command buffer that has just completed.
            let row: &[f32] = unsafe {
                core::slice::from_raw_parts((logits.contents() as *const f32).add(k * vocab), vocab)
            };
            let rng = rng_state.entry(*id).or_insert(0x2545_f491_4f6c_dd1d);
            sampled[k] = sample(row, cfg, rng);
        }

        // A sequence still reading its prompt takes the next prompt
        // token; one that has finished its prompt takes what was
        // sampled. The scheduler owns which is which.
        // What each sequence feeds NEXT, and whether this step's sample
        // is real output.
        //
        // The two questions have different answers on the same step.
        // A sequence with prompt left feeds the next prompt token and
        // throws its sample away -- that sample is a prediction from a
        // partial prompt. But the step that processes the LAST prompt
        // token has nothing left to consume, so it feeds its sample,
        // and that sample is the first real output.
        //
        // Reading `prefilling()` alone conflates them: it goes false
        // one step before the prompt is actually finished being
        // processed, because consuming the last token empties `pending`
        // while that token is still on its way through the model. The
        // result was a sequence that published the second-to-last
        // prompt step's prediction and then fed it back forever --
        // OLMoE repeating one token from exactly the handoff step.
        let ids: Vec<u64> = sched.seqs().iter().map(|s| s.id).collect();
        let mut feed = Vec::with_capacity(n);
        for (k, id) in ids.iter().enumerate() {
            match sched.consume_prompt(*id) {
                // Prompt left: feed it, discard the sample.
                Some(t) => feed.push(t),
                // Prompt exhausted: this step's sample is real output.
                None => {
                    let t = sampled[k];
                    live.entry(*id).or_default().push(t);
                    tokens_out += 1;
                    if let Some(tx) = reply.get(id) {
                        let _ = tx.send(Event::Token(t));
                    }
                    feed.push(t);
                }
            }
        }

        sched.advance(&feed, &|t| stop_set.contains(&t));
        for (id, _why) in sched.retire() {
            sampling.remove(&id);
            rng_state.remove(&id);
            if let Some(tx) = reply.remove(&id) {
                let _ = tx.send(Event::Done);
            }
            if let Some(v) = live.remove(&id) {
                produced.push((id, v));
            }
        }
        steps += 1;
    }

    let secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "{} sequences, {} steps, {} tokens in {:.2}s = {:.1} tok/s (mean width {:.2})",
        produced.len(),
        steps,
        tokens_out,
        secs,
        tokens_out as f64 / secs,
        sched.stats.mean_width()
    );
    if let Some((_, first)) = produced.first() {
        let s: Vec<String> = first.iter().map(|v| v.to_string()).collect();
        println!("first sequence: {}", s.join(","));
    }
    let _ = half_to_f32(0);
}
