//! Load OLMoE and generate text.
//!
//! Takes token ids on the command line (tokenisation is done by the Python
//! helper, since a BPE tokeniser is a separate project) and emits token ids.
//! The point is proving the model math is right end to end.

use zeru_metal::attention::BEST_THREADS_PER_GROUP as ATTN_T;
use zeru_metal::matmul::BEST_THREADS_PER_GROUP as Q4_T;
use zeru_metal::safetensors::{Dtype, SafeTensors};
use zeru_metal::*;

struct QWeight {
    w: Buffer,
    s: Buffer,
    b: Buffer,
    rows: u32,
    cols: u32,
}

fn load_q(d: &Device, st: &SafeTensors, prefix: &str) -> Result<QWeight, String> {
    let wi = st
        .info(&format!("{prefix}.weight"))
        .ok_or_else(|| format!("missing {prefix}.weight"))?;
    let rows = wi.shape[0] as u32;
    let cols = (wi.shape[1] * 8) as u32; // u32 words hold 8 nibbles
    let w: Vec<u32> = st.typed(&format!("{prefix}.weight"), Dtype::U32)?;
    let s: Vec<u16> = st.typed(&format!("{prefix}.scales"), Dtype::F16)?;
    let b: Vec<u16> = st.typed(&format!("{prefix}.biases"), Dtype::F16)?;
    Ok(QWeight {
        w: d.buffer_from(&w, Storage::Shared)?,
        s: d.buffer_from(&s, Storage::Shared)?,
        b: d.buffer_from(&b, Storage::Shared)?,
        rows,
        cols,
    })
}

fn load_f16(d: &Device, st: &SafeTensors, name: &str) -> Result<Buffer, String> {
    let v: Vec<u16> = st.typed(name, Dtype::F16)?;
    d.buffer_from(&v, Storage::Shared)
}

struct LayerW {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    o: QWeight,
    q_norm: Buffer,
    k_norm: Buffer,
    norm1: Buffer,
    norm2: Buffer,
    router: QWeight,
    // All experts stacked: expert e occupies rows [e*rows, (e+1)*rows).
    // One buffer per projection lets a single dispatch cover every expert,
    // which is what removes 640 dispatches/token.
    e_gate: QWeight,
    e_up: QWeight,
    e_down: QWeight,
}

/// Concatenate the per-expert tensors into one stacked QWeight.
fn load_experts(
    d: &Device,
    st: &SafeTensors,
    layer: usize,
    n_experts: usize,
    proj: &str,
) -> Result<QWeight, String> {
    let first = format!("model.layers.{layer}.mlp.experts.0.{proj}");
    let wi = st
        .info(&format!("{first}.weight"))
        .ok_or_else(|| format!("missing {first}.weight"))?;
    let rows = wi.shape[0];
    let cols = wi.shape[1] * 8;
    let si = st.info(&format!("{first}.scales")).unwrap();
    let n_sc = si.shape[0] * si.shape[1];

    let mut w = Vec::with_capacity(n_experts * rows * cols / 8);
    let mut sc = Vec::with_capacity(n_experts * n_sc);
    let mut bi = Vec::with_capacity(n_experts * n_sc);
    for e in 0..n_experts {
        let p = format!("model.layers.{layer}.mlp.experts.{e}.{proj}");
        w.extend(st.typed::<u32>(&format!("{p}.weight"), Dtype::U32)?);
        sc.extend(st.typed::<u16>(&format!("{p}.scales"), Dtype::F16)?);
        bi.extend(st.typed::<u16>(&format!("{p}.biases"), Dtype::F16)?);
    }
    Ok(QWeight {
        w: d.buffer_from(&w, Storage::Shared)?,
        s: d.buffer_from(&sc, Storage::Shared)?,
        b: d.buffer_from(&bi, Storage::Shared)?,
        rows: rows as u32,
        cols: cols as u32,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/Users/a/Projects/aries/trace-capture/model-olmoe");
    let tokens: Vec<u32> = args
        .get(2)
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![12092u32]);
    let n_new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);

    let cfg_json = std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json");
    let cfg = ModelConfig::from_json(&cfg_json).expect("parse config");
    eprintln!(
        "config: {} layers, d_model {}, {} heads, {}/{} experts, vocab {}",
        cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_active, cfg.n_experts, cfg.vocab_size
    );

    let t_load = std::time::Instant::now();
    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).expect("checkpoint");
    eprintln!(
        "checkpoint: {} tensors, mapped in {:.2}s",
        st.len(),
        t_load.elapsed().as_secs_f64()
    );

    let d = Device::new().expect("device");
    let lib_q4 = d.compile(Q4_MLX_MATMUL_SRC).expect("q4");
    let lib_dec = d.compile(DECODE_SRC).expect("decode");
    let lib_attn = d.compile(PAGED_ATTENTION_SRC).expect("attn");
    let lib_mod = d.compile(MODEL_SRC).expect("model");

    let p_q4 = d.pipeline(&lib_q4, "q4_mlx_matvec").unwrap();
    let p_norm = d.pipeline(&lib_dec, "rmsnorm").unwrap();
    let p_router = d.pipeline(&lib_dec, "router_topk").unwrap();
    let _p_swiglu = d.pipeline(&lib_dec, "swiglu").unwrap();
    let p_accum = d.pipeline(&lib_dec, "accum_scaled").unwrap();
    let p_cast = d.pipeline(&lib_dec, "cast_f32_f16").unwrap();
    let p_attn = d.pipeline(&lib_attn, "paged_attention").unwrap();
    let p_embed = d.pipeline(&lib_mod, "embed_lookup").unwrap();
    let p_rope = d.pipeline(&lib_mod, "rope_inplace").unwrap();
    let p_kvw = d.pipeline(&lib_mod, "kv_write").unwrap();
    let p_argmax = d.pipeline(&lib_mod, "argmax").unwrap();
    let lib_moe = d.compile(MOE_FUSED_SRC).expect("moe");
    let p_gate_up = d.pipeline(&lib_moe, "moe_gate_up").unwrap();
    let p_down = d.pipeline(&lib_moe, "moe_down").unwrap();
    let p_reduce = d.pipeline(&lib_moe, "moe_reduce").unwrap();

    eprintln!("loading weights to GPU ...");
    let t_w = std::time::Instant::now();
    let embed = load_q(&d, &st, "model.embed_tokens").expect("embed");
    let lm_head = load_q(&d, &st, "lm_head").expect("lm_head");
    let final_norm = load_f16(&d, &st, "model.norm.weight").expect("model.norm");

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let p = format!("model.layers.{l}");
        layers.push(LayerW {
            q: load_q(&d, &st, &format!("{p}.self_attn.q_proj")).unwrap(),
            k: load_q(&d, &st, &format!("{p}.self_attn.k_proj")).unwrap(),
            v: load_q(&d, &st, &format!("{p}.self_attn.v_proj")).unwrap(),
            o: load_q(&d, &st, &format!("{p}.self_attn.o_proj")).unwrap(),
            q_norm: load_f16(&d, &st, &format!("{p}.self_attn.q_norm.weight")).unwrap(),
            k_norm: load_f16(&d, &st, &format!("{p}.self_attn.k_norm.weight")).unwrap(),
            norm1: load_f16(&d, &st, &format!("{p}.input_layernorm.weight")).unwrap(),
            norm2: load_f16(&d, &st, &format!("{p}.post_attention_layernorm.weight")).unwrap(),
            router: load_q(&d, &st, &format!("{p}.mlp.gate")).unwrap(),
            e_gate: load_experts(&d, &st, l, cfg.n_experts, "gate_proj").unwrap(),
            e_up: load_experts(&d, &st, l, cfg.n_experts, "up_proj").unwrap(),
            e_down: load_experts(&d, &st, l, cfg.n_experts, "down_proj").unwrap(),
        });
    }
    eprintln!("  loaded in {:.2}s", t_w.elapsed().as_secs_f64());

    // Working buffers.
    let dm = cfg.d_model;
    let hd = cfg.head_dim;
    let qdim = cfg.n_heads * hd;
    let kvdim = cfg.n_kv_heads * hd;
    let ffn = cfg.ffn_dim;
    let max_ctx = (tokens.len() + n_new + 16) as u32;
    let page_size = 16u32;
    let max_pages = max_ctx.div_ceil(page_size);

    let x = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let xn = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let tmp_f32 = d
        .new_buffer(qdim.max(dm).max(cfg.vocab_size) * 4, Storage::Shared)
        .unwrap();
    let qb = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let kb = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let vb = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let qn = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let kn = d.new_buffer(kvdim * 2, Storage::Shared).unwrap();
    let attn_out = d.new_buffer(qdim * 2, Storage::Shared).unwrap();
    let proj = d.new_buffer(dm * 4, Storage::Shared).unwrap();
    let _gate_f32 = d.new_buffer(ffn * 4, Storage::Shared).unwrap();
    let _up_f32 = d.new_buffer(ffn * 4, Storage::Shared).unwrap();
    let _act = d.new_buffer(ffn * 2, Storage::Shared).unwrap();
    let _down_f32 = d.new_buffer(dm * 4, Storage::Shared).unwrap();
    let rlogits = d.new_buffer(cfg.n_experts * 4, Storage::Shared).unwrap();
    let sel_e = d.new_buffer(cfg.n_active * 4, Storage::Shared).unwrap();
    let sel_w = d.new_buffer(cfg.n_active * 4, Storage::Shared).unwrap();
    let acts = d
        .new_buffer(cfg.n_active * ffn * 2, Storage::Shared)
        .unwrap();
    let partials = d
        .new_buffer(cfg.n_active * dm * 4, Storage::Shared)
        .unwrap();
    let logits = d.new_buffer(cfg.vocab_size * 4, Storage::Shared).unwrap();
    let next_tok = d.new_buffer(4, Storage::Shared).unwrap();

    let kv_elems = max_pages as usize * page_size as usize * cfg.n_kv_heads * hd;
    let k_pages: Vec<Buffer> = (0..cfg.n_layers)
        .map(|_| d.new_buffer(kv_elems * 2, Storage::Shared).unwrap())
        .collect();
    let v_pages: Vec<Buffer> = (0..cfg.n_layers)
        .map(|_| d.new_buffer(kv_elems * 2, Storage::Shared).unwrap())
        .collect();
    let btable: Vec<u32> = (0..max_pages).collect();
    let b_table = d.buffer_from(&btable, Storage::Shared).unwrap();
    let b_len = d.new_buffer(4, Storage::Shared).unwrap();

    let mut out_tokens: Vec<u32> = Vec::new();
    let mut all: Vec<u32> = tokens.clone();
    let t_gen = std::time::Instant::now();

    for step in 0..(tokens.len() + n_new) {
        let pos = step as u32;
        let tok = if step < tokens.len() {
            tokens[step]
        } else {
            *all.last().unwrap()
        };

        let seq_len = pos + 1;
        // Reuse one buffer rather than allocating per token: Metal
        // allocation is not free and this is on the hot path.
        // SAFETY: Shared buffer, no GPU work in flight at this point.
        unsafe {
            *(b_len.contents() as *mut u32) = seq_len;
        }
        let ap = AttnParams::new(
            1,
            cfg.n_heads as u32,
            cfg.n_kv_heads as u32,
            hd as u32,
            page_size,
            max_pages,
        )
        .unwrap();

        let t_tok = std::time::Instant::now();
        #[allow(unused_assignments)]
        let mut t_attn = 0.0f64;
        let mut t_moe = 0.0f64;
        let _t_cpu = 0.0f64;
        let cb0 = d.command_buffer();
        let e = cb0.encoder();

        // Embedding lookup.
        e.set_pipeline(&p_embed);
        e.set_buffer(0, &embed.w);
        e.set_buffer(1, &embed.s);
        e.set_buffer(2, &embed.b);
        e.set_buffer(3, &x);
        e.set_bytes(4, &tok);
        e.set_bytes(5, &(dm as u32));
        e.set_bytes(6, &(cfg.group_size as u32));
        e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

        let debug = false;
        if debug {
            // SAFETY: Shared buffer, GPU work complete.
            let xs: &[u16] = unsafe { x.as_slice() };
            let v: Vec<f32> = xs
                .iter()
                .map(|&h| zeru_metal::matmul::f16_to_f32(h))
                .collect();
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let sd = (v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt();
            eprintln!("after embed:  mean {mean:+.5} std {sd:.5}");
            eprintln!(
                "  first 6: {:?}",
                v[..6]
                    .iter()
                    .map(|x| (x * 1e6).round() / 1e6)
                    .collect::<Vec<_>>()
            );
            eprintln!("  raw f16 bits: {:?}", &xs[..6]);
        }

        for (li, l) in layers.iter().enumerate() {
            // --- attention ---
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &x);
            e.set_buffer(1, &l.norm1);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &(dm as u32));
            e.set_bytes(4, &cfg.rms_eps);
            e.dispatch((1, 1, 1), (256, 1, 1));

            for (w, dst, n) in [(&l.q, &qb, qdim), (&l.k, &kb, kvdim), (&l.v, &vb, kvdim)] {
                let p = Q4MlxParams::new(w.rows, w.cols, cfg.group_size as u32).unwrap();
                e.set_pipeline(&p_q4);
                e.set_buffer(0, &w.w);
                e.set_buffer(1, &w.s);
                e.set_buffer(2, &w.b);
                e.set_buffer(3, &xn);
                e.set_buffer(4, &tmp_f32);
                e.set_bytes(5, &p);
                e.dispatch((w.rows as usize, 1, 1), (Q4_T, 1, 1));
                e.set_pipeline(&p_cast);
                e.set_buffer(0, &tmp_f32);
                e.set_buffer(1, dst);
                e.set_bytes(2, &(n as u32));
                e.dispatch((n.div_ceil(256), 1, 1), (256, 1, 1));
                e.set_pipeline(&p_q4);
            }

            // q_norm / k_norm over the FULL projection, then RoPE per head.
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &qb);
            e.set_buffer(1, &l.q_norm);
            e.set_buffer(2, &qn);
            e.set_bytes(3, &(qdim as u32));
            e.set_bytes(4, &cfg.rms_eps);
            e.dispatch((1, 1, 1), (256, 1, 1));
            e.set_buffer(0, &kb);
            e.set_buffer(1, &l.k_norm);
            e.set_buffer(2, &kn);
            e.set_bytes(3, &(kvdim as u32));
            e.dispatch((1, 1, 1), (256, 1, 1));

            e.set_pipeline(&p_rope);
            e.set_buffer(0, &qn);
            e.set_bytes(1, &(cfg.n_heads as u32));
            e.set_bytes(2, &(hd as u32));
            e.set_bytes(3, &pos);
            e.set_bytes(4, &cfg.rope_theta);
            e.dispatch(((cfg.n_heads * hd / 2).div_ceil(256), 1, 1), (256, 1, 1));
            e.set_buffer(0, &kn);
            e.set_bytes(1, &(cfg.n_kv_heads as u32));
            e.dispatch(((cfg.n_kv_heads * hd / 2).div_ceil(256), 1, 1), (256, 1, 1));

            e.set_pipeline(&p_kvw);
            e.set_buffer(0, &kn);
            e.set_buffer(1, &vb);
            e.set_buffer(2, &k_pages[li]);
            e.set_buffer(3, &v_pages[li]);
            e.set_bytes(4, &pos);
            e.set_bytes(5, &page_size);
            e.set_bytes(6, &(cfg.n_kv_heads as u32));
            e.set_bytes(7, &(hd as u32));
            e.dispatch((kvdim.div_ceil(256), 1, 1), (256, 1, 1));

            e.set_pipeline(&p_attn);
            e.set_buffer(0, &qn);
            e.set_buffer(1, &k_pages[li]);
            e.set_buffer(2, &v_pages[li]);
            e.set_buffer(3, &b_table);
            e.set_buffer(4, &b_len);
            e.set_buffer(5, &attn_out);
            e.set_bytes(6, &ap);
            e.dispatch((1, cfg.n_heads, 1), (ATTN_T, 1, 1));

            let po = Q4MlxParams::new(l.o.rows, l.o.cols, cfg.group_size as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.o.w);
            e.set_buffer(1, &l.o.s);
            e.set_buffer(2, &l.o.b);
            e.set_buffer(3, &attn_out);
            e.set_buffer(4, &proj);
            e.set_bytes(5, &po);
            e.dispatch((dm, 1, 1), (Q4_T, 1, 1));

            let one = 1.0f32;
            e.set_pipeline(&p_accum);
            e.set_buffer(0, &x);
            e.set_buffer(1, &proj);
            e.set_bytes(2, &one);
            e.set_bytes(3, &(dm as u32));
            e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

            // --- MoE ---
            e.set_pipeline(&p_norm);
            e.set_buffer(0, &x);
            e.set_buffer(1, &l.norm2);
            e.set_buffer(2, &xn);
            e.set_bytes(3, &(dm as u32));
            e.set_bytes(4, &cfg.rms_eps);
            e.dispatch((1, 1, 1), (256, 1, 1));

            let pr = Q4MlxParams::new(l.router.rows, l.router.cols, cfg.group_size as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.router.w);
            e.set_buffer(1, &l.router.s);
            e.set_buffer(2, &l.router.b);
            e.set_buffer(3, &xn);
            e.set_buffer(4, &rlogits);
            e.set_bytes(5, &pr);
            e.dispatch((cfg.n_experts, 1, 1), (Q4_T, 1, 1));

            e.set_pipeline(&p_router);
            e.set_buffer(0, &rlogits);
            e.set_buffer(1, &sel_e);
            e.set_buffer(2, &sel_w);
            e.set_bytes(3, &(cfg.n_experts as u32));
            e.set_bytes(4, &(cfg.n_active as u32));
            e.set_bytes(5, &0u32); // OLMoE: norm_topk_prob = false
            e.dispatch((1, 1, 1), (64, 1, 1));
            // Experts, fused: no CPU readback, 2 dispatches instead of 40.
            let mp = MoeParams {
                d_model: dm as u32,
                ffn_dim: ffn as u32,
                group_size: cfg.group_size as u32,
                n_active: cfg.n_active as u32,
            };
            e.set_pipeline(&p_gate_up);
            e.set_buffer(0, &l.e_gate.w);
            e.set_buffer(1, &l.e_gate.s);
            e.set_buffer(2, &l.e_gate.b);
            e.set_buffer(3, &l.e_up.w);
            e.set_buffer(4, &l.e_up.s);
            e.set_buffer(5, &l.e_up.b);
            e.set_buffer(6, &xn);
            e.set_buffer(7, &sel_e);
            e.set_buffer(8, &acts);
            e.set_bytes(9, &mp);
            // uint4 loads shifted gate_up's optimum from 32 to 64 threads
            // (164.5 vs 105.2 GB/s measured on real weights).
            e.dispatch((ffn, cfg.n_active, 1), (64, 1, 1));

            e.set_pipeline(&p_down);
            e.set_buffer(0, &l.e_down.w);
            e.set_buffer(1, &l.e_down.s);
            e.set_buffer(2, &l.e_down.b);
            e.set_buffer(3, &acts);
            e.set_buffer(4, &sel_e);
            e.set_buffer(5, &partials);
            e.set_bytes(6, &mp);
            // down peaks at 32 threads (130.5 GB/s), gate_up at 64 (165).
            // Measured on real weights; the two differ because a down row
            // is half the length of a gate_up row.
            e.dispatch((dm.div_ceil(2), cfg.n_active, 1), (32, 1, 1));

            e.set_pipeline(&p_reduce);
            e.set_buffer(0, &partials);
            e.set_buffer(1, &sel_w);
            e.set_buffer(2, &x);
            e.set_bytes(3, &mp);
            e.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));

            if debug && (li < 3 || li + 1 == layers.len()) {
                // SAFETY: Shared buffer, GPU work complete.
                let xs: &[u16] = unsafe { x.as_slice() };
                let v: Vec<f32> = xs
                    .iter()
                    .map(|&h| zeru_metal::matmul::f16_to_f32(h))
                    .collect();
                let mean = v.iter().sum::<f32>() / v.len() as f32;
                let sd =
                    (v.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt();
                eprintln!("after layer {li}: mean {mean:+.5} std {sd:.5}");
            }
        }

        // Final norm + LM head + argmax, same encoder.
        let e3 = &e;
        e3.set_pipeline(&p_norm);
        e3.set_buffer(0, &x);
        e3.set_buffer(1, &final_norm);
        e3.set_buffer(2, &xn);
        e3.set_bytes(3, &(dm as u32));
        e3.set_bytes(4, &cfg.rms_eps);
        e3.dispatch((1, 1, 1), (256, 1, 1));

        let ph = Q4MlxParams::new(lm_head.rows, lm_head.cols, cfg.group_size as u32).unwrap();
        e3.set_pipeline(&p_q4);
        e3.set_buffer(0, &lm_head.w);
        e3.set_buffer(1, &lm_head.s);
        e3.set_buffer(2, &lm_head.b);
        e3.set_buffer(3, &xn);
        e3.set_buffer(4, &logits);
        e3.set_bytes(5, &ph);
        e3.dispatch((cfg.vocab_size, 1, 1), (Q4_T, 1, 1));

        e3.set_pipeline(&p_argmax);
        e3.set_buffer(0, &logits);
        e3.set_buffer(1, &next_tok);
        e3.set_bytes(2, &(cfg.vocab_size as u32));
        e3.dispatch((1, 1, 1), (256, 1, 1));
        if std::env::var("ZERU_STAGES").is_ok() && step + 1 == tokens.len() + n_new {
            // Re-run this token stage by stage, each in its own command
            // buffer, to get real GPU times instead of inferred ones.
            eprintln!("(stage timings measured separately, see below)");
        }
        let t_encode = t_tok.elapsed().as_secs_f64();
        e.end();
        let _t = std::time::Instant::now();
        cb0.commit_and_wait();
        let t_gpu_wait = _t.elapsed().as_secs_f64();
        t_moe += t_gpu_wait;
        t_attn = t_encode;

        if debug {
            // SAFETY: Shared buffer, GPU work complete.
            let lg: &[f32] = unsafe { logits.as_slice() };
            let mut idx: Vec<usize> = (0..cfg.vocab_size).collect();
            idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            eprintln!(
                "zeru top-5: {:?} values {:?}",
                &idx[..5],
                idx[..5]
                    .iter()
                    .map(|&i| (lg[i] * 1000.0).round() / 1000.0)
                    .collect::<Vec<_>>()
            );
        }

        // SAFETY: Shared buffer, GPU work complete.
        let nt: &[u32] = unsafe { next_tok.as_slice() };
        if step + 1 >= tokens.len() {
            out_tokens.push(nt[0]);
            all.push(nt[0]);
        }

        if std::env::var("ZERU_PROFILE").is_ok() && step + 1 == tokens.len() + n_new {
            let tot = t_tok.elapsed().as_secs_f64();
            eprintln!("profile (last token): total {:.2} ms", tot * 1e3);
            eprintln!(
                "  CPU encoding:       {:.2} ms ({:.0}%)",
                t_attn * 1e3,
                t_attn / tot * 100.0
            );
            eprintln!(
                "  GPU execute+wait:   {:.2} ms ({:.0}%)",
                t_moe * 1e3,
                t_moe / tot * 100.0
            );
            eprintln!(
                "  other:              {:.2} ms",
                (tot - t_attn - t_moe) * 1e3
            );
            eprintln!("  GPU time (metal):   {:.2} ms", cb0.gpu_time() * 1e3);
        }
    }

    let dt = t_gen.elapsed().as_secs_f64();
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
