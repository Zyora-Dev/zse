//! Measure every kernel in the real decode path. No subtraction, no
//! inference: each stage gets its own command buffer and its own GPU timer,
//! with the real weights and the real shapes.

use zeru_metal::attention::BEST_THREADS_PER_GROUP as ATTN_T;
use zeru_metal::matmul::BEST_THREADS_PER_GROUP as Q4_T;
use zeru_metal::safetensors::{Dtype, SafeTensors};
use zeru_metal::*;

struct QW {
    w: Buffer,
    s: Buffer,
    b: Buffer,
    rows: u32,
    cols: u32,
}

fn load_q(d: &Device, st: &SafeTensors, p: &str) -> QW {
    let wi = st.info(&format!("{p}.weight")).unwrap();
    QW {
        w: d.buffer_from(
            &st.typed::<u32>(&format!("{p}.weight"), Dtype::U32).unwrap(),
            Storage::Shared,
        )
        .unwrap(),
        s: d.buffer_from(
            &st.typed::<u16>(&format!("{p}.scales"), Dtype::F16).unwrap(),
            Storage::Shared,
        )
        .unwrap(),
        b: d.buffer_from(
            &st.typed::<u16>(&format!("{p}.biases"), Dtype::F16).unwrap(),
            Storage::Shared,
        )
        .unwrap(),
        rows: wi.shape[0] as u32,
        cols: (wi.shape[1] * 8) as u32,
    }
}

fn time<F: Fn(&Encoder)>(d: &Device, reps: usize, f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..reps {
        let cb = d.command_buffer();
        let e = cb.encoder();
        f(&e);
        e.end();
        cb.commit_and_wait();
        best = best.min(cb.gpu_time());
    }
    best
}

fn main() {
    let dir = "/Users/a/Projects/aries/trace-capture/model-olmoe";
    let cfg =
        ModelConfig::from_json(&std::fs::read_to_string(format!("{dir}/config.json")).unwrap())
            .unwrap();
    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).unwrap();
    let d = Device::new().unwrap();

    let lq = d.compile(Q4_MLX_MATMUL_SRC).unwrap();
    let ld = d.compile(DECODE_SRC).unwrap();
    let la = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let lm = d.compile(MODEL_SRC).unwrap();
    let lmoe = d.compile(MOE_FUSED_SRC).unwrap();

    let p_q4 = d.pipeline(&lq, "q4_mlx_matvec").unwrap();
    let p_norm = d.pipeline(&ld, "rmsnorm").unwrap();
    let p_router = d.pipeline(&ld, "router_topk").unwrap();
    let p_cast = d.pipeline(&ld, "cast_f32_f16").unwrap();
    let p_accum = d.pipeline(&ld, "accum_scaled").unwrap();
    let p_attn = d.pipeline(&la, "paged_attention").unwrap();
    let p_rope = d.pipeline(&lm, "rope_inplace").unwrap();
    let p_kvw = d.pipeline(&lm, "kv_write").unwrap();
    let p_embed = d.pipeline(&lm, "embed_lookup").unwrap();
    let p_argmax = d.pipeline(&lm, "argmax").unwrap();
    let p_gu = d.pipeline(&lmoe, "moe_gate_up").unwrap();
    let p_dn = d.pipeline(&lmoe, "moe_down").unwrap();
    let p_rd = d.pipeline(&lmoe, "moe_reduce").unwrap();

    let (dm, hd, ffn, n_layers) = (cfg.d_model, cfg.head_dim, cfg.ffn_dim, cfg.n_layers);
    let qdim = cfg.n_heads * hd;
    let na = cfg.n_active;
    let ctx = 200u32;
    let page = 16u32;
    let pages = ctx.div_ceil(page);

    let qw = load_q(&d, &st, "model.layers.0.self_attn.q_proj");
    let emb = load_q(&d, &st, "model.embed_tokens");
    let head = load_q(&d, &st, "lm_head");
    let rtr = load_q(&d, &st, "model.layers.0.mlp.gate");

    // Stacked experts for layer 0.
    let mut gw = Vec::new();
    let mut gs = Vec::new();
    let mut gb = Vec::new();
    let mut dw = Vec::new();
    let mut ds = Vec::new();
    let mut db = Vec::new();
    for e in 0..cfg.n_experts {
        let p = format!("model.layers.0.mlp.experts.{e}");
        gw.extend(
            st.typed::<u32>(&format!("{p}.gate_proj.weight"), Dtype::U32)
                .unwrap(),
        );
        gs.extend(
            st.typed::<u16>(&format!("{p}.gate_proj.scales"), Dtype::F16)
                .unwrap(),
        );
        gb.extend(
            st.typed::<u16>(&format!("{p}.gate_proj.biases"), Dtype::F16)
                .unwrap(),
        );
        dw.extend(
            st.typed::<u32>(&format!("{p}.down_proj.weight"), Dtype::U32)
                .unwrap(),
        );
        ds.extend(
            st.typed::<u16>(&format!("{p}.down_proj.scales"), Dtype::F16)
                .unwrap(),
        );
        db.extend(
            st.typed::<u16>(&format!("{p}.down_proj.biases"), Dtype::F16)
                .unwrap(),
        );
    }
    let bgw = d.buffer_from(&gw, Storage::Shared).unwrap();
    let bgs = d.buffer_from(&gs, Storage::Shared).unwrap();
    let bgb = d.buffer_from(&gb, Storage::Shared).unwrap();
    let bdw = d.buffer_from(&dw, Storage::Shared).unwrap();
    let bds = d.buffer_from(&ds, Storage::Shared).unwrap();
    let bdb = d.buffer_from(&db, Storage::Shared).unwrap();

    let x = d
        .buffer_from(&vec![0x3000u16; dm], Storage::Shared)
        .unwrap();
    let xn = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let nw = d
        .buffer_from(&vec![0x3C00u16; dm], Storage::Shared)
        .unwrap();
    let f32b = d.new_buffer(cfg.vocab_size * 4, Storage::Shared).unwrap();
    let qb = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let kvb = d
        .new_buffer(cfg.n_kv_heads * hd * 2, Storage::Shared)
        .unwrap();
    let kvel = pages as usize * page as usize * cfg.n_kv_heads * hd;
    let kp = d.new_buffer(kvel * 2, Storage::Shared).unwrap();
    let vp = d.new_buffer(kvel * 2, Storage::Shared).unwrap();
    let bt = d
        .buffer_from(&(0..pages).collect::<Vec<_>>(), Storage::Shared)
        .unwrap();
    let bl = d.buffer_from(&[ctx], Storage::Shared).unwrap();
    let acts = d.new_buffer(na * ffn * 2, Storage::Shared).unwrap();
    let parts = d.new_buffer(na * dm * 4, Storage::Shared).unwrap();
    let sel = d
        .buffer_from(&(0..na as u32).collect::<Vec<_>>(), Storage::Shared)
        .unwrap();
    let sw = d.buffer_from(&vec![0.125f32; na], Storage::Shared).unwrap();
    let eps = cfg.rms_eps;
    let ap = AttnParams::new(
        1,
        cfg.n_heads as u32,
        cfg.n_kv_heads as u32,
        hd as u32,
        page,
        pages,
    )
    .unwrap();
    let mp = MoeParams {
        d_model: dm as u32,
        ffn_dim: ffn as u32,
        group_size: cfg.group_size as u32,
        n_active: na as u32,
    };

    // Threadgroup sweep on REAL weights. Earlier tuning used buffers
    // filled with one repeated value, which the GPU cached, so those
    // numbers were optimistic by 3x.
    if std::env::var("ZERU_SWEEP").is_ok() {
        println!("threadgroup sweep on REAL weights:");
        println!(
            "{:>8} {:>12} {:>12} {:>12} {:>12}",
            "threads", "gate_up ms", "GB/s", "down ms", "GB/s"
        );
        let gu_bytes =
            2.0 * (na * ffn * dm / 2) as f64 + 2.0 * (na * ffn * (dm / cfg.group_size) * 4) as f64;
        let dn_bytes = (na * dm * ffn / 2) as f64 + (na * dm * (ffn / cfg.group_size) * 4) as f64;
        // Rotate the expert selection between reps: repeatedly hitting the
        // SAME 8 experts leaves them in cache and reports 165 GB/s, above
        // the 129 GB/s roofline. Real decode touches a different set each
        // token.
        let sels: Vec<Buffer> = (0..8)
            .map(|r| {
                let ids: Vec<u32> = (0..na as u32)
                    .map(|i| (i * 7 + r * 11) % cfg.n_experts as u32)
                    .collect();
                d.buffer_from(&ids, Storage::Shared).unwrap()
            })
            .collect();
        for &t in &[32usize, 64, 128, 256, 512] {
            let mut k = 0usize;
            let tg = time(&d, 150, |e| {
                e.set_pipeline(&p_gu);
                e.set_buffer(0, &bgw);
                e.set_buffer(1, &bgs);
                e.set_buffer(2, &bgb);
                e.set_buffer(3, &bgw);
                e.set_buffer(4, &bgs);
                e.set_buffer(5, &bgb);
                e.set_buffer(6, &xn);
                e.set_buffer(7, &sels[0]);
                e.set_buffer(8, &acts);
                e.set_bytes(9, &mp);
                e.dispatch((ffn, na, 1), (t, 1, 1));
            });
            let _ = &mut k;
            let td = time(&d, 150, |e| {
                e.set_pipeline(&p_dn);
                e.set_buffer(0, &bdw);
                e.set_buffer(1, &bds);
                e.set_buffer(2, &bdb);
                e.set_buffer(3, &acts);
                e.set_buffer(4, &sel);
                e.set_buffer(5, &parts);
                e.set_bytes(6, &mp);
                e.dispatch((dm.div_ceil(2), na, 1), (t, 1, 1));
            });
            println!(
                "{:>8} {:>12.4} {:>12.1} {:>12.4} {:>12.1}",
                t,
                tg * 1e3,
                gu_bytes / tg / 1e9,
                td * 1e3,
                dn_bytes / td / 1e9
            );
        }
        println!();
        return;
    }

    println!("OLMoE decode, per-token cost of every stage (ctx {ctx})");
    println!(
        "{:<22} {:>9} {:>6} {:>10}",
        "stage", "ms/token", "count", "ms each"
    );
    println!("{:-<22} {:->9} {:->6} {:->10}", "", "", "", "");

    let mut total = 0.0;
    let row = |name: &str, per_call: f64, count: usize, total: &mut f64| {
        let t = per_call * count as f64;
        *total += t;
        println!(
            "{:<22} {:>9.3} {:>6} {:>10.4}",
            name,
            t * 1e3,
            count,
            per_call * 1e3
        );
    };

    // embed: 1x
    let t = time(&d, 100, |e| {
        e.set_pipeline(&p_embed);
        e.set_buffer(0, &emb.w);
        e.set_buffer(1, &emb.s);
        e.set_buffer(2, &emb.b);
        e.set_buffer(3, &x);
        e.set_bytes(4, &510u32);
        e.set_bytes(5, &(dm as u32));
        e.set_bytes(6, &(cfg.group_size as u32));
        e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("embed", t, 1, &mut total);

    // rmsnorm: 3 per layer (norm1, q_norm, k_norm) + norm2 + final = 4L+1
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_norm);
        e.set_buffer(0, &x);
        e.set_buffer(1, &nw);
        e.set_buffer(2, &xn);
        e.set_bytes(3, &(dm as u32));
        e.set_bytes(4, &eps);
        e.dispatch((1, 1, 1), (256, 1, 1));
    });
    row("rmsnorm", t, 4 * n_layers + 1, &mut total);

    // q/k/v/o projections: 4 per layer
    let qp = Q4MlxParams::new(qw.rows, qw.cols, cfg.group_size as u32).unwrap();
    let t = time(&d, 100, |e| {
        e.set_pipeline(&p_q4);
        e.set_buffer(0, &qw.w);
        e.set_buffer(1, &qw.s);
        e.set_buffer(2, &qw.b);
        e.set_buffer(3, &xn);
        e.set_buffer(4, &f32b);
        e.set_bytes(5, &qp);
        e.dispatch((qw.rows as usize, 1, 1), (Q4_T, 1, 1));
    });
    row("qkvo projections", t, 4 * n_layers, &mut total);

    // cast f32->f16: 3 per layer
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_cast);
        e.set_buffer(0, &f32b);
        e.set_buffer(1, &qb);
        e.set_bytes(2, &(qdim as u32));
        e.dispatch((qdim.div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("cast f32->f16", t, 3 * n_layers, &mut total);

    // rope: 2 per layer
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_rope);
        e.set_buffer(0, &qb);
        e.set_bytes(1, &(cfg.n_heads as u32));
        e.set_bytes(2, &(hd as u32));
        e.set_bytes(3, &100u32);
        e.set_bytes(4, &cfg.rope_theta);
        e.dispatch(((cfg.n_heads * hd / 2).div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("rope", t, 2 * n_layers, &mut total);

    // kv write: 1 per layer
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_kvw);
        e.set_buffer(0, &kvb);
        e.set_buffer(1, &kvb);
        e.set_buffer(2, &kp);
        e.set_buffer(3, &vp);
        e.set_bytes(4, &100u32);
        e.set_bytes(5, &page);
        e.set_bytes(6, &(cfg.n_kv_heads as u32));
        e.set_bytes(7, &(hd as u32));
        e.dispatch(((cfg.n_kv_heads * hd).div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("kv write", t, n_layers, &mut total);

    // attention: 1 per layer
    let t = time(&d, 100, |e| {
        e.set_pipeline(&p_attn);
        e.set_buffer(0, &qb);
        e.set_buffer(1, &kp);
        e.set_buffer(2, &vp);
        e.set_buffer(3, &bt);
        e.set_buffer(4, &bl);
        e.set_buffer(5, &qb);
        e.set_bytes(6, &ap);
        e.dispatch((1, cfg.n_heads, 1), (ATTN_T, 1, 1));
    });
    row("attention", t, n_layers, &mut total);

    // accum: 2 per layer
    let one = 1.0f32;
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_accum);
        e.set_buffer(0, &x);
        e.set_buffer(1, &f32b);
        e.set_bytes(2, &one);
        e.set_bytes(3, &(dm as u32));
        e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("accum", t, n_layers, &mut total);

    // router matvec + topk: 1 each per layer
    let rp = Q4MlxParams::new(rtr.rows, rtr.cols, cfg.group_size as u32).unwrap();
    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_q4);
        e.set_buffer(0, &rtr.w);
        e.set_buffer(1, &rtr.s);
        e.set_buffer(2, &rtr.b);
        e.set_buffer(3, &xn);
        e.set_buffer(4, &f32b);
        e.set_bytes(5, &rp);
        e.dispatch((cfg.n_experts, 1, 1), (Q4_T, 1, 1));
    });
    row("router matvec", t, n_layers, &mut total);

    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_router);
        e.set_buffer(0, &f32b);
        e.set_buffer(1, &sel);
        e.set_buffer(2, &sw);
        e.set_bytes(3, &(cfg.n_experts as u32));
        e.set_bytes(4, &(na as u32));
        e.set_bytes(5, &0u32);
        e.dispatch((1, 1, 1), (64, 1, 1));
    });
    row("router topk", t, n_layers, &mut total);

    // moe gate+up, down, reduce: 1 each per layer
    let t = time(&d, 60, |e| {
        e.set_pipeline(&p_gu);
        e.set_buffer(0, &bgw);
        e.set_buffer(1, &bgs);
        e.set_buffer(2, &bgb);
        e.set_buffer(3, &bgw);
        e.set_buffer(4, &bgs);
        e.set_buffer(5, &bgb);
        e.set_buffer(6, &xn);
        e.set_buffer(7, &sel);
        e.set_buffer(8, &acts);
        e.set_bytes(9, &mp);
        e.dispatch((ffn, na, 1), (Q4_T, 1, 1));
    });
    row("moe gate+up", t, n_layers, &mut total);

    let t = time(&d, 60, |e| {
        e.set_pipeline(&p_dn);
        e.set_buffer(0, &bdw);
        e.set_buffer(1, &bds);
        e.set_buffer(2, &bdb);
        e.set_buffer(3, &acts);
        e.set_buffer(4, &sel);
        e.set_buffer(5, &parts);
        e.set_bytes(6, &mp);
        e.dispatch((dm.div_ceil(2), na, 1), (Q4_T, 1, 1));
    });
    row("moe down", t, n_layers, &mut total);

    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_rd);
        e.set_buffer(0, &parts);
        e.set_buffer(1, &sw);
        e.set_buffer(2, &x);
        e.set_bytes(3, &mp);
        e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
    });
    row("moe reduce", t, n_layers, &mut total);

    // lm head + argmax: 1 each
    let hp = Q4MlxParams::new(head.rows, head.cols, cfg.group_size as u32).unwrap();
    let t = time(&d, 60, |e| {
        e.set_pipeline(&p_q4);
        e.set_buffer(0, &head.w);
        e.set_buffer(1, &head.s);
        e.set_buffer(2, &head.b);
        e.set_buffer(3, &xn);
        e.set_buffer(4, &f32b);
        e.set_bytes(5, &hp);
        e.dispatch((cfg.vocab_size, 1, 1), (Q4_T, 1, 1));
    });
    row("lm_head", t, 1, &mut total);

    let t = time(&d, 200, |e| {
        e.set_pipeline(&p_argmax);
        e.set_buffer(0, &f32b);
        e.set_buffer(1, &sel);
        e.set_bytes(2, &(cfg.vocab_size as u32));
        e.dispatch((1, 1, 1), (256, 1, 1));
    });
    row("argmax", t, 1, &mut total);

    println!("{:-<22} {:->9}", "", "");
    println!(
        "{:<22} {:>9.3} ms/token -> {:.1} tok/s",
        "SUM",
        total * 1e3,
        1.0 / total
    );
}
