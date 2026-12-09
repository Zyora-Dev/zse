//! Tokens per second for a full MoE decode step.
//!
//! Runs 48 layers of: RMSNorm -> paged attention -> RMSNorm -> router ->
//! 8 experts x (gate, up, down) -> weighted accumulate.
//!
//! Weights are random, so outputs are meaningless. This measures COST.

use zeru_metal::attention::BEST_THREADS_PER_GROUP as ATTN_T;
use zeru_metal::matmul::BEST_THREADS_PER_GROUP as Q4_T;
use zeru_metal::*;

// K/V projection weights are allocated but not dispatched: this benchmark
// measures decode against a pre-filled KV cache, so only Q is projected.
// They are kept so the resident footprint matches a real run.
#[allow(dead_code)]
struct Layer {
    // Attention projections, Q4.
    wq: Buffer,
    sq: Buffer,
    wk: Buffer,
    sk: Buffer,
    wv: Buffer,
    sv: Buffer,
    wo: Buffer,
    so: Buffer,
    // Expert weights: all experts, contiguous. Q4.
    w_gate: Buffer,
    s_gate: Buffer,
    w_up: Buffer,
    s_up: Buffer,
    w_down: Buffer,
    s_down: Buffer,
    // Norms.
    norm1: Buffer,
    norm2: Buffer,
    // Router.
    w_router: Buffer,
}

fn q4_buffers(d: &Device, rows: usize, cols: usize, group: usize) -> (Buffer, Buffer) {
    let w = vec![0x5Au8; rows * cols / 2];
    let s = vec![0x2C00u16; rows * (cols / group)]; // ~0.0625h
    (
        d.buffer_from(&w, Storage::Shared).unwrap(),
        d.buffer_from(&s, Storage::Shared).unwrap(),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_layers: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ctx: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let n_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);

    let d = Device::new().expect("device");
    let sh = match std::env::var("ZERU_SHAPE").as_deref() {
        Ok("olmoe") => LayerShape::olmoe_1b_7b(),
        _ => LayerShape::qwen3_30b_a3b(),
    };
    println!("device: {}", d.name());
    println!(
        "shape:  {} layers, d_model {}, {} heads / {} kv, ffn {}, {}/{} experts",
        n_layers, sh.d_model, sh.n_heads, sh.n_kv_heads, sh.ffn_dim, sh.n_active, sh.n_experts
    );
    println!("context: {ctx}\n");

    let lib_attn = d.compile(PAGED_ATTENTION_SRC).expect("attn compile");
    let lib_q4 = d.compile(Q4_MATMUL_SRC).expect("q4 compile");
    let lib_dec = d.compile(DECODE_SRC).expect("decode compile");

    let p_attn = d.pipeline(&lib_attn, "paged_attention").unwrap();
    let p_q4 = d.pipeline(&lib_q4, "q4_matvec").unwrap();
    let p_norm = d.pipeline(&lib_dec, "rmsnorm").unwrap();
    let p_router = d.pipeline(&lib_dec, "router_topk").unwrap();
    let p_swiglu = d.pipeline(&lib_dec, "swiglu").unwrap();
    let p_accum = d.pipeline(&lib_dec, "accum_scaled").unwrap();
    let p_cast = d.pipeline(&lib_dec, "cast_f32_f16").unwrap();

    let dm = sh.d_model as usize;
    let hd = sh.head_dim as usize;
    let qdim = sh.n_heads as usize * hd;
    let kvdim = sh.n_kv_heads as usize * hd;
    let ffn = sh.ffn_dim as usize;
    let g = sh.group_size as usize;
    let ne = sh.n_experts as usize;
    let na = sh.n_active as usize;

    println!("allocating weights ...");
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let (wq, sq) = q4_buffers(&d, qdim, dm, g);
        let (wk, sk) = q4_buffers(&d, kvdim, dm, g);
        let (wv, sv) = q4_buffers(&d, kvdim, dm, g);
        let (wo, so) = q4_buffers(&d, dm, qdim, g);
        // All experts for this layer, stacked.
        let (w_gate, s_gate) = q4_buffers(&d, ffn * ne, dm, g);
        let (w_up, s_up) = q4_buffers(&d, ffn * ne, dm, g);
        let (w_down, s_down) = q4_buffers(&d, dm * ne, ffn, g);
        layers.push(Layer {
            wq,
            sq,
            wk,
            sk,
            wv,
            sv,
            wo,
            so,
            w_gate,
            s_gate,
            w_up,
            s_up,
            w_down,
            s_down,
            norm1: d
                .buffer_from(&vec![0x3C00u16; dm], Storage::Shared)
                .unwrap(),
            norm2: d
                .buffer_from(&vec![0x3C00u16; dm], Storage::Shared)
                .unwrap(),
            w_router: d
                .buffer_from(&vec![0u16; ne * dm], Storage::Shared)
                .unwrap(),
        });
    }

    // Working buffers.
    let x = d
        .buffer_from(&vec![0x3000u16; dm], Storage::Shared)
        .unwrap();
    let xn = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let q_f32 = d.new_buffer(qdim * 4, Storage::Shared).unwrap();
    let q_f16 = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let attn_out = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let proj_f32 = d.new_buffer(dm.max(qdim) * 4, Storage::Shared).unwrap();
    let gate_f32 = d.new_buffer(ffn * 4, Storage::Shared).unwrap();
    let up_f32 = d.new_buffer(ffn * 4, Storage::Shared).unwrap();
    let act_f16 = d.new_buffer(ffn * 2, Storage::Shared).unwrap();
    let down_f32 = d.new_buffer(dm * 4, Storage::Shared).unwrap();
    let logits = d.new_buffer(ne * 4, Storage::Shared).unwrap();
    let sel_e = d.new_buffer(na * 4, Storage::Shared).unwrap();
    let sel_w = d.new_buffer(na * 4, Storage::Shared).unwrap();

    // KV cache: one sequence, `ctx` positions, paged.
    let page_size = 16u32;
    let max_pages = ctx.div_ceil(page_size);
    let ap = AttnParams::new(
        1,
        sh.n_heads,
        sh.n_kv_heads,
        sh.head_dim,
        page_size,
        max_pages,
    )
    .unwrap();
    let kv_elems = max_pages as usize * page_size as usize * sh.n_kv_heads as usize * hd;
    let k_pages = d
        .buffer_from(&vec![0x3000u16; kv_elems], Storage::Shared)
        .unwrap();
    let v_pages = d
        .buffer_from(&vec![0x3000u16; kv_elems], Storage::Shared)
        .unwrap();
    let btable: Vec<u32> = (0..max_pages).collect();
    let b_table = d.buffer_from(&btable, Storage::Shared).unwrap();
    let b_lens = d.buffer_from(&[ctx], Storage::Shared).unwrap();

    let eps = 1e-6f32;
    let kv_mb = kv_elems as f64 * 2.0 * 2.0 * n_layers as f64 / 1e6;
    println!("  KV cache {kv_mb:.0} MB over {n_layers} layers");
    println!(
        "  expert bytes/token/layer {:.1} MB",
        sh.expert_bytes_per_token() as f64 / 1e6
    );
    println!(
        "  TOTAL expert bytes/token {:.0} MB\n",
        sh.expert_bytes_per_token() as f64 * n_layers as f64 / 1e6
    );

    // Warm up.
    println!("running {n_tokens} decode steps ...");
    let mut times = Vec::with_capacity(n_tokens);

    for tok in 0..n_tokens + 2 {
        let t0 = std::time::Instant::now();
        let cb = d.command_buffer();
        let e = cb.encoder();

        for l in &layers {
            // --- attention block ---
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &x);
            e.set_buffer(1, &l.norm1);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &(dm as u32));
            e.set_bytes(4, &eps);
            e.dispatch((1, 1, 1), (256, 1, 1));

            // Q projection (K/V would write into the cache; omitted since
            // this measures decode cost with a pre-filled cache).
            let pq = Q4Params::new(qdim as u32, dm as u32, g as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.wq);
            e.set_buffer(1, &l.sq);
            e.set_buffer(2, &xn);
            e.set_buffer(3, &q_f32);
            e.set_bytes(4, &pq);
            e.dispatch((qdim, 1, 1), (Q4_T, 1, 1));

            e.set_pipeline(&p_cast);
            e.set_buffer(0, &q_f32);
            e.set_buffer(1, &q_f16);
            e.set_bytes(2, &(qdim as u32));
            e.dispatch((qdim.div_ceil(256), 1, 1), (256, 1, 1));

            e.set_pipeline(&p_attn);
            e.set_buffer(0, &q_f16);
            e.set_buffer(1, &k_pages);
            e.set_buffer(2, &v_pages);
            e.set_buffer(3, &b_table);
            e.set_buffer(4, &b_lens);
            e.set_buffer(5, &attn_out);
            e.set_bytes(6, &ap);
            e.dispatch((1, sh.n_heads as usize, 1), (ATTN_T, 1, 1));

            // Output projection.
            let po = Q4Params::new(dm as u32, qdim as u32, g as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.wo);
            e.set_buffer(1, &l.so);
            e.set_buffer(2, &attn_out);
            e.set_buffer(3, &proj_f32);
            e.set_bytes(4, &po);
            e.dispatch((dm, 1, 1), (Q4_T, 1, 1));

            let one = 1.0f32;
            e.set_pipeline(&p_accum);
            e.set_buffer(0, &x);
            e.set_buffer(1, &proj_f32);
            e.set_bytes(2, &one);
            e.set_bytes(3, &(dm as u32));
            e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

            // --- MoE block ---
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &x);
            e.set_buffer(1, &l.norm2);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &(dm as u32));
            e.set_bytes(4, &eps);
            e.dispatch((1, 1, 1), (256, 1, 1));

            // Router.
            let pr = Q4Params::new(ne as u32, dm as u32, g as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.w_router);
            e.set_buffer(1, &l.s_gate);
            e.set_buffer(2, &xn);
            e.set_buffer(3, &logits);
            e.set_bytes(4, &pr);
            e.dispatch((ne, 1, 1), (Q4_T, 1, 1));

            e.set_pipeline(&p_router);
            e.set_buffer(0, &logits);
            e.set_buffer(1, &sel_e);
            e.set_buffer(2, &sel_w);
            e.set_bytes(3, &(ne as u32));
            e.set_bytes(4, &(na as u32));
            e.set_bytes(5, &0u32);
            e.dispatch((1, 1, 1), (32, 1, 1));

            // Each active expert: gate, up, swiglu, down, accumulate.
            // Experts are dispatched at fixed offsets; a real engine would
            // index by the router's choice, which costs the same bytes.
            for _s in 0..na {
                let pg = Q4Params::new(ffn as u32, dm as u32, g as u32).unwrap();
                e.set_pipeline(&p_q4);
                e.set_buffer(0, &l.w_gate);
                e.set_buffer(1, &l.s_gate);
                e.set_buffer(2, &xn);
                e.set_buffer(3, &gate_f32);
                e.set_bytes(4, &pg);
                e.dispatch((ffn, 1, 1), (Q4_T, 1, 1));

                e.set_buffer(0, &l.w_up);
                e.set_buffer(1, &l.s_up);
                e.set_buffer(3, &up_f32);
                e.dispatch((ffn, 1, 1), (Q4_T, 1, 1));

                e.set_pipeline(&p_swiglu);
                e.set_buffer(0, &gate_f32);
                e.set_buffer(1, &up_f32);
                e.set_buffer(2, &act_f16);
                e.set_bytes(3, &(ffn as u32));
                e.dispatch((ffn.div_ceil(256), 1, 1), (256, 1, 1));

                let pd = Q4Params::new(dm as u32, ffn as u32, g as u32).unwrap();
                e.set_pipeline(&p_q4);
                e.set_buffer(0, &l.w_down);
                e.set_buffer(1, &l.s_down);
                e.set_buffer(2, &act_f16);
                e.set_buffer(3, &down_f32);
                e.set_bytes(4, &pd);
                e.dispatch((dm, 1, 1), (Q4_T, 1, 1));

                let w = 0.125f32; // router weight; real value from sel_w
                e.set_pipeline(&p_accum);
                e.set_buffer(0, &x);
                e.set_buffer(1, &down_f32);
                e.set_bytes(2, &w);
                e.set_bytes(3, &(dm as u32));
                e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
            }
        }
        e.end();
        cb.commit_and_wait();
        let dt = t0.elapsed().as_secs_f64();
        if tok >= 2 {
            times.push(dt);
        } // discard warm-up
    }

    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    let best = times[0];

    let expert_bytes = sh.expert_bytes_per_token() * n_layers as u64;
    let attn_bytes = sh.attn_weight_bytes() * n_layers as u64;
    let kv_bytes = kv_elems as u64 * 2 * 2 * n_layers as u64 * (sh.n_heads / sh.n_kv_heads) as u64;
    let total = expert_bytes + attn_bytes + kv_bytes;

    println!("\n=== RESULT ===");
    println!(
        "  median  {:>8.2} ms/token  -> {:>6.1} tok/s",
        med * 1e3,
        1.0 / med
    );
    println!(
        "  best    {:>8.2} ms/token  -> {:>6.1} tok/s",
        best * 1e3,
        1.0 / best
    );
    println!();
    println!(
        "  bytes/token: experts {:.0} MB, attn weights {:.0} MB, KV {:.0} MB",
        expert_bytes as f64 / 1e6,
        attn_bytes as f64 / 1e6,
        kv_bytes as f64 / 1e6
    );
    println!(
        "  effective bandwidth: {:.1} GB/s  ({:.0}% of 129 GB/s roofline)",
        total as f64 / med / 1e9,
        total as f64 / med / 1e9 / 129.0 * 100.0
    );
}
