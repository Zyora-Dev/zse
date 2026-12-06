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
    let mut pacc = d.alloc(cfg.n_heads * n_chunks as usize * hd * 4).unwrap();
    let mut pm = d.alloc(cfg.n_heads * n_chunks as usize * 4).unwrap();
    let mut pl = d.alloc(cfg.n_heads * n_chunks as usize * 4).unwrap();

    let kvel = pages as usize * page as usize * cfg.n_kv_heads * hd;
    let mut kp: Vec<DeviceBuffer> = (0..cfg.n_layers).map(|_| d.alloc(kvel*2).unwrap()).collect();
    let mut vp: Vec<DeviceBuffer> = (0..cfg.n_layers).map(|_| d.alloc(kvel*2).unwrap()).collect();
    let mut bt = d.upload(&(0..pages).collect::<Vec<u32>>()).unwrap();

    let mut out_tokens: Vec<u32> = Vec::new();
    let mut all = tokens.clone();
    let t0 = std::time::Instant::now();

    for step in 0..(tokens.len() + n_new) {
        let mut pos = step as u32;
        let mut tok = if step < tokens.len() { tokens[step] } else { *all.last().unwrap() };
        let mut ap = AttnParams {
            n_heads: cfg.n_heads as u32, n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: hd as u32, page_size: page, max_pages: pages,
            seq_len: pos + 1, scale: 1.0 / (hd as f32).sqrt(),
        };
        let mut mp = MoeParams {
            d_model: dm as u32, ffn_dim: ffn as u32,
            group_size: cfg.group_size as u32, n_active: na as u32,
        };
        let (mut dmu, mut gru) = (dm as u32, cfg.group_size as u32);
        let mut eps = cfg.rms_eps;

        // SAFETY (all launches below): each argument list matches the
        // corresponding kernel's parameter list in count, order and type.
        unsafe {
            f_embed.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                embed.w.as_arg(), embed.s.as_arg(), embed.b.as_arg(), x.as_arg(),
                arg(&mut tok), arg(&mut dmu), arg(&mut gru)]).unwrap();

            for (li, l) in layers.iter_mut().enumerate() {
                f_norm.launch((1,1,1),(256,1,1),0, &mut [
                    x.as_arg(), l.norm1.as_arg(), xn.as_arg(),
                    arg(&mut dmu), arg(&mut eps)]).unwrap();

                for (w, dst, n) in [(&mut l.q,&mut qb,qdim),(&mut l.k,&mut kb,kvdim),
                                    (&mut l.v,&mut vb,kvdim)] {
                    let mut p = Q4Params { n_rows: w.rows, n_cols: w.cols,
                                           group_size: cfg.group_size as u32 };
                    f_q4.launch((w.rows,1,1),(32,1,1),0, &mut [
                        w.w.as_arg(), w.s.as_arg(), w.b.as_arg(), xn.as_arg(),
                        tmp.as_arg(), arg(&mut p)]).unwrap();
                    let mut nn = n as u32;
                    f_cast.launch(((n as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                        tmp.as_arg(), dst.as_arg(), arg(&mut nn)]).unwrap();
                }

                let (mut qd, mut kvd) = (qdim as u32, kvdim as u32);
                f_norm.launch((1,1,1),(256,1,1),0, &mut [
                    qb.as_arg(), l.q_norm.as_arg(), qn.as_arg(),
                    arg(&mut qd), arg(&mut eps)]).unwrap();
                f_norm.launch((1,1,1),(256,1,1),0, &mut [
                    kb.as_arg(), l.k_norm.as_arg(), kn.as_arg(),
                    arg(&mut kvd), arg(&mut eps)]).unwrap();

                let (mut nh, mut nkv, mut hdu) =
                    (cfg.n_heads as u32, cfg.n_kv_heads as u32, hd as u32);
                let mut theta = cfg.rope_theta;
                f_rope.launch((((cfg.n_heads*hd/2) as u32).div_ceil(256),1,1),(256,1,1),0,
                    &mut [qn.as_arg(), arg(&mut nh), arg(&mut hdu),
                          arg(&mut pos), arg(&mut theta)]).unwrap();
                f_rope.launch((((cfg.n_kv_heads*hd/2) as u32).div_ceil(256),1,1),(256,1,1),0,
                    &mut [kn.as_arg(), arg(&mut nkv), arg(&mut hdu),
                          arg(&mut pos), arg(&mut theta)]).unwrap();

                let mut pg = page;
                f_kvw.launch(((kvdim as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    kn.as_arg(), vb.as_arg(), kp[li].as_arg(), vp[li].as_arg(),
                    arg(&mut pos), arg(&mut pg), arg(&mut nkv), arg(&mut hdu)]).unwrap();

                let mut nc = n_chunks;
                f_attn.launch((cfg.n_heads as u32, n_chunks, 1),(64,1,1),0, &mut [
                    qn.as_arg(), kp[li].as_arg(), vp[li].as_arg(), bt.as_arg(),
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                    arg(&mut ap), arg(&mut nc)]).unwrap();
                f_merge.launch((cfg.n_heads as u32,1,1),(1,1,1),0, &mut [
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(), ao.as_arg(),
                    arg(&mut ap), arg(&mut nc)]).unwrap();

                let mut po = Q4Params { n_rows: l.o.rows, n_cols: l.o.cols,
                                        group_size: cfg.group_size as u32 };
                f_q4.launch((l.o.rows,1,1),(32,1,1),0, &mut [
                    l.o.w.as_arg(), l.o.s.as_arg(), l.o.b.as_arg(), ao.as_arg(),
                    proj.as_arg(), arg(&mut po)]).unwrap();

                let mut one = 1.0f32;
                f_accum.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    x.as_arg(), proj.as_arg(), arg(&mut one), arg(&mut dmu)]).unwrap();

                f_norm.launch((1,1,1),(256,1,1),0, &mut [
                    x.as_arg(), l.norm2.as_arg(), xn.as_arg(),
                    arg(&mut dmu), arg(&mut eps)]).unwrap();

                let mut pr = Q4Params { n_rows: l.router.rows, n_cols: l.router.cols,
                                        group_size: cfg.group_size as u32 };
                f_q4.launch((l.router.rows,1,1),(32,1,1),0, &mut [
                    l.router.w.as_arg(), l.router.s.as_arg(), l.router.b.as_arg(),
                    xn.as_arg(), rlog.as_arg(), arg(&mut pr)]).unwrap();

                let (mut nex, mut k, mut normk) =
                    (cfg.n_experts as u32, na as u32, 0u32);
                f_router.launch((1,1,1),(64,1,1),0, &mut [
                    rlog.as_arg(), sel.as_arg(), selw.as_arg(),
                    arg(&mut nex), arg(&mut k), arg(&mut normk)]).unwrap();

                f_gu.launch(((ffn as u32).div_ceil(4), na as u32,1),(32,1,1),0, &mut [
                    l.e_gate.w.as_arg(), l.e_gate.s.as_arg(), l.e_gate.b.as_arg(),
                    l.e_up.w.as_arg(), l.e_up.s.as_arg(), l.e_up.b.as_arg(),
                    xn.as_arg(), sel.as_arg(), acts.as_arg(), arg(&mut mp)]).unwrap();
                f_dn.launch(((dm as u32).div_ceil(2), na as u32,1),(32,1,1),0, &mut [
                    l.e_down.w.as_arg(), l.e_down.s.as_arg(), l.e_down.b.as_arg(),
                    acts.as_arg(), sel.as_arg(), parts.as_arg(), arg(&mut mp)]).unwrap();
                f_rd.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
                    parts.as_arg(), selw.as_arg(), x.as_arg(), arg(&mut mp)]).unwrap();
            }

            f_norm.launch((1,1,1),(256,1,1),0, &mut [
                x.as_arg(), final_norm.as_arg(), xn.as_arg(),
                arg(&mut dmu), arg(&mut eps)]).unwrap();
            let mut ph = Q4Params { n_rows: lm_head.rows, n_cols: lm_head.cols,
                                    group_size: cfg.group_size as u32 };
            f_q4.launch((lm_head.rows,1,1),(32,1,1),0, &mut [
                lm_head.w.as_arg(), lm_head.s.as_arg(), lm_head.b.as_arg(),
                xn.as_arg(), logits.as_arg(), arg(&mut ph)]).unwrap();
            let mut vs = cfg.vocab_size as u32;
            f_argmax.launch((1,1,1),(1024,1,1),0, &mut [
                logits.as_arg(), ntok.as_arg(), arg(&mut vs)]).unwrap();
        }
        d.sync().unwrap();

        let nt: Vec<u32> = ntok.download(1).unwrap();
        if step + 1 >= tokens.len() {
            out_tokens.push(nt[0]);
            all.push(nt[0]);
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    eprintln!("\ngenerated {} tokens in {:.2}s = {:.1} tok/s",
              out_tokens.len(), dt, out_tokens.len() as f64 / dt);
    println!("{}", out_tokens.iter().map(|t| t.to_string())
             .collect::<Vec<_>>().join(","));
}
