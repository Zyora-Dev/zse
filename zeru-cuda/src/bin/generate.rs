//! Generate text on CUDA. The NVIDIA twin of zeru-metal's `generate`.
//!
//! Loads a real OLMoE checkpoint and runs the full decode path on the GPU:
//! embedding, 16 layers of (norm, QKV, q/k norm, RoPE, KV write, paged
//! attention, output projection, router, 8 experts, residual), final norm,
//! LM head, argmax.
//!
//! Takes token ids and emits token ids; tokenisation is the Python helper's
//! job. The point is that the model math matches the Metal backend exactly.

use zeru_cuda::*;
use zeru_format::safetensors::{Dtype, SafeTensors};

const PTX_Q4: &str = include_str!("../../kernels/q4_mlx.ptx");
const PTX_MOE: &str = include_str!("../../kernels/moe.ptx");
const PTX_DEC: &str = include_str!("../../kernels/decode.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

struct QW { w: DeviceBuffer, s: DeviceBuffer, b: DeviceBuffer, rows: u32, cols: u32 }

fn load_q(d: &Device, st: &SafeTensors, p: &str) -> QW {
    let wi = st.info(&format!("{p}.weight")).unwrap_or_else(|| panic!("missing {p}.weight"));
    QW {
        w: d.upload(&st.typed::<u32>(&format!("{p}.weight"), Dtype::U32).unwrap()).unwrap(),
        s: d.upload(&st.typed::<u16>(&format!("{p}.scales"), Dtype::F16).unwrap()).unwrap(),
        b: d.upload(&st.typed::<u16>(&format!("{p}.biases"), Dtype::F16).unwrap()).unwrap(),
        rows: wi.shape[0] as u32,
        cols: (wi.shape[1] * 8) as u32,
    }
}

fn load_f16(d: &Device, st: &SafeTensors, n: &str) -> DeviceBuffer {
    d.upload(&st.typed::<u16>(n, Dtype::F16).unwrap()).unwrap()
}

/// All experts of one layer, stacked so expert e starts at row e*rows.
fn load_experts(d: &Device, st: &SafeTensors, layer: usize, ne: usize, proj: &str) -> QW {
    let first = format!("model.layers.{layer}.mlp.experts.0.{proj}");
    let wi = st.info(&format!("{first}.weight")).unwrap();
    let (rows, cols) = (wi.shape[0], wi.shape[1] * 8);
    let mut w = Vec::new();
    let mut s = Vec::new();
    let mut b = Vec::new();
    for e in 0..ne {
        let p = format!("model.layers.{layer}.mlp.experts.{e}.{proj}");
        w.extend(st.typed::<u32>(&format!("{p}.weight"), Dtype::U32).unwrap());
        s.extend(st.typed::<u16>(&format!("{p}.scales"), Dtype::F16).unwrap());
        b.extend(st.typed::<u16>(&format!("{p}.biases"), Dtype::F16).unwrap());
    }
    QW {
        w: d.upload(&w).unwrap(), s: d.upload(&s).unwrap(), b: d.upload(&b).unwrap(),
        rows: rows as u32, cols: cols as u32,
    }
}

struct Layer {
    q: QW, k: QW, v: QW, o: QW,
    q_norm: DeviceBuffer, k_norm: DeviceBuffer,
    norm1: DeviceBuffer, norm2: DeviceBuffer,
    router: QW,
    e_gate: QW, e_up: QW, e_down: QW,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).map(String::as_str).unwrap_or("/home/zyora/zeru/model-olmoe");
    let tokens: Vec<u32> = a.get(2)
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![510, 5347, 273, 6181, 310]);
    let n_new: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);

    let cfg = ModelConfig::from_json(
        &std::fs::read_to_string(format!("{dir}/config.json")).expect("config.json"))
        .expect("parse config");
    eprintln!("config: {} layers, d_model {}, {} heads, {}/{} experts, vocab {}",
        cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_active, cfg.n_experts, cfg.vocab_size);

    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).expect("checkpoint");
    eprintln!("checkpoint: {} tensors", st.len());

    let d = Device::new(0).expect("device 0");
    eprintln!("device: {}", d.name());

    let mq = d.load_module(PTX_Q4.as_bytes()).unwrap();
    let mm = d.load_module(PTX_MOE.as_bytes()).unwrap();
    let md = d.load_module(PTX_DEC.as_bytes()).unwrap();
    let f_q4 = mq.function("q4_mlx_matvec").unwrap();
    let f_gu = mm.function("moe_gate_up").unwrap();
    let f_dn = mm.function("moe_down").unwrap();
    let f_rd = mm.function("moe_reduce").unwrap();
    let f_embed = md.function("embed_lookup").unwrap();
    let f_norm = md.function("rmsnorm").unwrap();
    let f_rope = md.function("rope_inplace").unwrap();
    let f_kvw = md.function("kv_write").unwrap();
    let f_attn = md.function("paged_attention_split").unwrap();
    let f_merge = md.function("attention_merge").unwrap();
    let f_router = md.function("router_topk").unwrap();
    let f_cast = md.function("cast_f32_f16").unwrap();
    let f_accum = md.function("accum_scaled").unwrap();
    let f_argmax = md.function("argmax_kernel").unwrap();

    eprintln!("uploading weights ...");
    let t_up = std::time::Instant::now();
    let mut embed = load_q(&d, &st, "model.embed_tokens");
    let mut lm_head = load_q(&d, &st, "lm_head");
    let mut final_norm = load_f16(&d, &st, "model.norm.weight");
    let mut layers: Vec<Layer> = (0..cfg.n_layers).map(|l| {
        let p = format!("model.layers.{l}");
        Layer {
            q: load_q(&d, &st, &format!("{p}.self_attn.q_proj")),
            k: load_q(&d, &st, &format!("{p}.self_attn.k_proj")),
            v: load_q(&d, &st, &format!("{p}.self_attn.v_proj")),
            o: load_q(&d, &st, &format!("{p}.self_attn.o_proj")),
            q_norm: load_f16(&d, &st, &format!("{p}.self_attn.q_norm.weight")),
            k_norm: load_f16(&d, &st, &format!("{p}.self_attn.k_norm.weight")),
            norm1: load_f16(&d, &st, &format!("{p}.input_layernorm.weight")),
            norm2: load_f16(&d, &st, &format!("{p}.post_attention_layernorm.weight")),
            router: load_q(&d, &st, &format!("{p}.mlp.gate")),
            e_gate: load_experts(&d, &st, l, cfg.n_experts, "gate_proj"),
            e_up: load_experts(&d, &st, l, cfg.n_experts, "up_proj"),
            e_down: load_experts(&d, &st, l, cfg.n_experts, "down_proj"),
        }
    }).collect();
    eprintln!("  uploaded in {:.1}s", t_up.elapsed().as_secs_f64());

    let (dm, hd) = (cfg.d_model, cfg.head_dim);
    let qdim = cfg.n_heads * hd;
    let kvdim = cfg.n_kv_heads * hd;
    let (ffn, na) = (cfg.ffn_dim, cfg.n_active);
    let max_ctx = (tokens.len() + n_new + 16) as u32;
    let page = 16u32;
    let pages = max_ctx.div_ceil(page);
    let n_chunks = 8u32;

    let mut x = d.alloc(dm * 2).unwrap();
    let mut xn = d.alloc(dm * 2).unwrap();
    let mut tmp = d.alloc(qdim.max(dm).max(cfg.vocab_size) * 4).unwrap();
    let mut qb = d.alloc(qdim * 2).unwrap();
    let mut kb = d.alloc(kvdim * 2).unwrap();
    let mut vb = d.alloc(kvdim * 2).unwrap();
    let mut qn = d.alloc(qdim * 2).unwrap();
    let mut kn = d.alloc(kvdim * 2).unwrap();
    let mut ao = d.alloc(qdim * 2).unwrap();
    let mut proj = d.alloc(dm * 4).unwrap();
    let mut acts = d.alloc(na * ffn * 2).unwrap();
    let mut parts = d.alloc(na * dm * 4).unwrap();
    let mut rlog = d.alloc(cfg.n_experts * 4).unwrap();
    let mut sel = d.alloc(na * 4).unwrap();
    let mut selw = d.alloc(na * 4).unwrap();
    let mut logits = d.alloc(cfg.vocab_size * 4).unwrap();
    let mut ntok = d.alloc(4).unwrap();
    // Per-token state, kept on device so a captured graph stays correct:
    // graph capture freezes argument VALUES, so anything that changes per
    // token must be read through a pointer the host updates in place.
    let mut d_token = d.upload(&[tokens[0]]).unwrap();
    let mut d_pos = d.upload(&[0u32]).unwrap();
    let mut d_seqlen = d.upload(&[1u32]).unwrap();
    let mut d_hist = d.alloc((tokens.len() + n_new + 8) * 4).unwrap();
    d_hist.zero().unwrap();
    {
        // Seed the history with the prompt so advance_step can feed it.
        let mut h = vec![0u32; tokens.len() + n_new + 8];
        h[..tokens.len()].copy_from_slice(&tokens);
        d_hist = d.upload(&h).unwrap();
    }
    let mut pacc = d.alloc(cfg.n_heads * n_chunks as usize * hd * 4).unwrap();
    let mut pm = d.alloc(cfg.n_heads * n_chunks as usize * 4).unwrap();
    let mut pl = d.alloc(cfg.n_heads * n_chunks as usize * 4).unwrap();

    let kvel = pages as usize * page as usize * cfg.n_kv_heads * hd;
    let mut kp: Vec<DeviceBuffer> = (0..cfg.n_layers).map(|_| d.alloc(kvel*2).unwrap()).collect();
    let mut vp: Vec<DeviceBuffer> = (0..cfg.n_layers).map(|_| d.alloc(kvel*2).unwrap()).collect();
    let mut bt = d.upload(&(0..pages).collect::<Vec<u32>>()).unwrap();

    let f_advance = md.function("advance_step").unwrap();
    let use_graph = std::env::var("ZERU_NO_GRAPH").is_err();

    // Constants that do not change between tokens. Held in locals whose
    // addresses are captured, so they must outlive the graph.
    let mut dmu = dm as u32;
    let mut gru = cfg.group_size as u32;
    let mut eps = cfg.rms_eps;
    let mut qd = qdim as u32;
    let mut kvd = kvdim as u32;
    let mut nh = cfg.n_heads as u32;
    let mut nkv = cfg.n_kv_heads as u32;
    let mut hdu = hd as u32;
    let mut theta = cfg.rope_theta;
    let mut pg = page;
    let mut nc = n_chunks;
    let mut nex = cfg.n_experts as u32;
    let mut ktop = na as u32;
    let mut normk = 0u32;
    let mut one = 1.0f32;
    let mut vs = cfg.vocab_size as u32;
    let mut plen = tokens.len() as u32;
    let mut ap = AttnParams {
        n_heads: cfg.n_heads as u32, n_kv_heads: cfg.n_kv_heads as u32,
        head_dim: hd as u32, page_size: page, max_pages: pages,
        seq_len: 0, scale: 1.0 / (hd as f32).sqrt(),
    };
    let mut mp = MoeParams {
        d_model: dm as u32, ffn_dim: ffn as u32,
        group_size: cfg.group_size as u32, n_active: na as u32,
    };
    let mut qkv_params: Vec<Q4Params> = Vec::new();
    for l in &layers {
        for w in [&l.q, &l.k, &l.v] {
            qkv_params.push(Q4Params { n_rows: w.rows, n_cols: w.cols,
                                       group_size: cfg.group_size as u32 });
        }
    }
    let mut o_params: Vec<Q4Params> = layers.iter().map(|l|
        Q4Params { n_rows: l.o.rows, n_cols: l.o.cols,
                   group_size: cfg.group_size as u32 }).collect();
    let mut r_params: Vec<Q4Params> = layers.iter().map(|l|
        Q4Params { n_rows: l.router.rows, n_cols: l.router.cols,
                   group_size: cfg.group_size as u32 }).collect();
    let mut head_params = Q4Params { n_rows: lm_head.rows, n_cols: lm_head.cols,
                                     group_size: cfg.group_size as u32 };
    let mut qn_dims = [qdim as u32, kvdim as u32, kvdim as u32];

    // Record the whole decode step, then replay it once per token.
    //
    // A step issues ~290 launches at roughly 10us each on an A100, which is
    // ~2.9 ms against the ~7 ms a token takes. Capturing collapses that to
    // a single launch. The Metal backend cannot do this: MTLCommandBuffer
    // refuses a second commit.
    let stream = d.stream().unwrap();
    let st_raw = stream.raw();

    macro_rules! record {
        () => {{
            // The body is a closure so `?` resolves against it rather than
            // against main, which returns ().
            let mut body = || -> Result<(), String> {
            // SAFETY: every argument list below matches its kernel's
            // parameter list in count, order and type, and all referenced
            // buffers and locals outlive the graph.
            unsafe {
                f_embed.launch_on(st_raw, ((dm as u32).div_ceil(256),1,1),(256,1,1),0,
                    &mut [embed.w.as_arg(), embed.s.as_arg(), embed.b.as_arg(),
                          x.as_arg(), d_token.as_arg(), arg(&mut dmu), arg(&mut gru)])?;

                for (li, l) in layers.iter_mut().enumerate() {
                    f_norm.launch_on(st_raw, (1,1,1),(256,1,1),0, &mut [
                        x.as_arg(), l.norm1.as_arg(), xn.as_arg(),
                        arg(&mut dmu), arg(&mut eps)])?;

                    let mut wi = 0;
                    for (w, dst) in [(&mut l.q,&mut qb),(&mut l.k,&mut kb),(&mut l.v,&mut vb)] {
                        let pi = li*3 + wi;
                        f_q4.launch_on(st_raw, (w.rows,1,1),(32,1,1),0, &mut [
                            w.w.as_arg(), w.s.as_arg(), w.b.as_arg(), xn.as_arg(),
                            tmp.as_arg(), arg(&mut qkv_params[pi])])?;
                        f_cast.launch_on(st_raw, (qn_dims[wi].div_ceil(256),1,1),(256,1,1),0,
                            &mut [tmp.as_arg(), dst.as_arg(), arg(&mut qn_dims[wi])])?;
                        wi += 1;
                    }

                    f_norm.launch_on(st_raw, (1,1,1),(256,1,1),0, &mut [
                        qb.as_arg(), l.q_norm.as_arg(), qn.as_arg(),
                        arg(&mut qd), arg(&mut eps)])?;
                    f_norm.launch_on(st_raw, (1,1,1),(256,1,1),0, &mut [
                        kb.as_arg(), l.k_norm.as_arg(), kn.as_arg(),
                        arg(&mut kvd), arg(&mut eps)])?;

                    f_rope.launch_on(st_raw,
                        (((cfg.n_heads*hd/2) as u32).div_ceil(256),1,1),(256,1,1),0,
                        &mut [qn.as_arg(), arg(&mut nh), arg(&mut hdu),
                              d_pos.as_arg(), arg(&mut theta)])?;
                    f_rope.launch_on(st_raw,
                        (((cfg.n_kv_heads*hd/2) as u32).div_ceil(256),1,1),(256,1,1),0,
                        &mut [kn.as_arg(), arg(&mut nkv), arg(&mut hdu),
                              d_pos.as_arg(), arg(&mut theta)])?;

                    f_kvw.launch_on(st_raw, ((kvdim as u32).div_ceil(256),1,1),(256,1,1),0,
                        &mut [kn.as_arg(), vb.as_arg(), kp[li].as_arg(), vp[li].as_arg(),
                              d_pos.as_arg(), arg(&mut pg), arg(&mut nkv), arg(&mut hdu)])?;

                    f_attn.launch_on(st_raw, (cfg.n_heads as u32, n_chunks, 1),(64,1,1),0,
                        &mut [qn.as_arg(), kp[li].as_arg(), vp[li].as_arg(), bt.as_arg(),
                              pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                              arg(&mut ap), arg(&mut nc), d_seqlen.as_arg()])?;
                    f_merge.launch_on(st_raw, (cfg.n_heads as u32,1,1),(1,1,1),0, &mut [
                        pacc.as_arg(), pm.as_arg(), pl.as_arg(), ao.as_arg(),
                        arg(&mut ap), arg(&mut nc)])?;

                    f_q4.launch_on(st_raw, (l.o.rows,1,1),(32,1,1),0, &mut [
                        l.o.w.as_arg(), l.o.s.as_arg(), l.o.b.as_arg(), ao.as_arg(),
                        proj.as_arg(), arg(&mut o_params[li])])?;
                    f_accum.launch_on(st_raw, ((dm as u32).div_ceil(256),1,1),(256,1,1),0,
                        &mut [x.as_arg(), proj.as_arg(), arg(&mut one), arg(&mut dmu)])?;

                    f_norm.launch_on(st_raw, (1,1,1),(256,1,1),0, &mut [
                        x.as_arg(), l.norm2.as_arg(), xn.as_arg(),
                        arg(&mut dmu), arg(&mut eps)])?;

                    f_q4.launch_on(st_raw, (l.router.rows,1,1),(32,1,1),0, &mut [
                        l.router.w.as_arg(), l.router.s.as_arg(), l.router.b.as_arg(),
                        xn.as_arg(), rlog.as_arg(), arg(&mut r_params[li])])?;
                    f_router.launch_on(st_raw, (1,1,1),(64,1,1),0, &mut [
                        rlog.as_arg(), sel.as_arg(), selw.as_arg(),
                        arg(&mut nex), arg(&mut ktop), arg(&mut normk)])?;

                    f_gu.launch_on(st_raw, ((ffn as u32).div_ceil(4), na as u32,1),(32,1,1),0,
                        &mut [l.e_gate.w.as_arg(), l.e_gate.s.as_arg(), l.e_gate.b.as_arg(),
                              l.e_up.w.as_arg(), l.e_up.s.as_arg(), l.e_up.b.as_arg(),
                              xn.as_arg(), sel.as_arg(), acts.as_arg(), arg(&mut mp)])?;
                    f_dn.launch_on(st_raw, ((dm as u32).div_ceil(2), na as u32,1),(32,1,1),0,
                        &mut [l.e_down.w.as_arg(), l.e_down.s.as_arg(), l.e_down.b.as_arg(),
                              acts.as_arg(), sel.as_arg(), parts.as_arg(), arg(&mut mp)])?;
                    f_rd.launch_on(st_raw, ((dm as u32).div_ceil(256),1,1),(256,1,1),0,
                        &mut [parts.as_arg(), selw.as_arg(), x.as_arg(), arg(&mut mp)])?;
                }

                f_norm.launch_on(st_raw, (1,1,1),(256,1,1),0, &mut [
                    x.as_arg(), final_norm.as_arg(), xn.as_arg(),
                    arg(&mut dmu), arg(&mut eps)])?;
                f_q4.launch_on(st_raw, (lm_head.rows,1,1),(32,1,1),0, &mut [
                    lm_head.w.as_arg(), lm_head.s.as_arg(), lm_head.b.as_arg(),
                    xn.as_arg(), logits.as_arg(), arg(&mut head_params)])?;
                f_argmax.launch_on(st_raw, (1,1,1),(1024,1,1),0, &mut [
                    logits.as_arg(), ntok.as_arg(), arg(&mut vs)])?;
                f_advance.launch_on(st_raw, (1,1,1),(1,1,1),0, &mut [
                    ntok.as_arg(), d_token.as_arg(), d_pos.as_arg(),
                    d_seqlen.as_arg(), d_hist.as_arg(), arg(&mut plen)])?;
            }
            Ok(())
            };
            body()
        }};
    }

    let graph = if use_graph {
        stream.begin_capture().expect("begin capture");
        record!().expect("record");
        let g = stream.end_capture().expect("end capture");
        eprintln!("decode step captured as a CUDA graph");
        Some(g)
    } else {
        eprintln!("graph disabled (ZERU_NO_GRAPH); launching per kernel");
        None
    };

    let total_steps = tokens.len() + n_new;
    let t0 = std::time::Instant::now();
    for _ in 0..total_steps {
        match &graph {
            Some(g) => { g.launch().unwrap(); g.sync().unwrap(); }
            None => { record!().unwrap(); stream.sync().unwrap(); }
        }
    }
    d.sync().unwrap();

    // The on-device history holds every token the loop consumed; the
    // generated ones start after the prompt.
    let hist: Vec<u32> = d_hist.download(total_steps + 1).unwrap();
    let out_tokens: Vec<u32> = hist[tokens.len()..total_steps].to_vec();
    let last: Vec<u32> = d_token.download(1).unwrap();
    let mut out_tokens = out_tokens;
    out_tokens.push(last[0]);

    let dt = t0.elapsed().as_secs_f64();
    eprintln!("\ngenerated {} tokens in {:.2}s = {:.1} tok/s",
              out_tokens.len(), dt, out_tokens.len() as f64 / dt);
    println!("{}", out_tokens.iter().map(|t| t.to_string())
             .collect::<Vec<_>>().join(","));
}
