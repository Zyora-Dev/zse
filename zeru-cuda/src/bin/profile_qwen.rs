//! Where does a Qwen3 token actually go?
//!
//! 19.2 ms measured against a 0.63 ms bandwidth floor is 30x. Guessing at
//! that gap has failed three times, so this times every kernel in the real
//! decode path with CUDA events, on the real artifact.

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
struct OffQ4 { w: u64, s: u64, b: u64, rows: u32, cols: u32, group: u32, _pad: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OffMoe {
    gw: u64, gs: u64, gb: u64, uw: u64, us: u64, ub: u64, dw: u64, ds: u64, db: u64,
    d_model: u32, ffn_dim: u32, group_size: u32, n_active: u32,
    e_rows: u32, d_rows: u32,
}

fn q4(t: &TensorDesc, group: u32) -> OffQ4 {
    OffQ4 { w: t.data_offset, s: t.scales_offset, b: t.biases_offset,
            rows: t.rows, cols: t.cols, group, _pad: 0 }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or("/tmp/qwen3.zeru".into());
    let d = Device::new(0).expect("device");
    let art = Artifact::open(&path, &d).expect("artifact");
    let h = *art.header();
    let s = h.shape;

    let dm = s.d_model as usize;
    let hd = s.head_dim as usize;
    let qdim = s.n_heads as usize * hd;
    let kvdim = s.n_kv_heads as usize * hd;
    let ffn = s.ffn_dim as usize;
    let na = s.n_experts_active as usize;
    let group = s.quant_group;
    let vocab = s.vocab_size as usize;
    let n_layers = s.n_layers as usize;

    // Pull one layer's bindings off the tape.
    let mut qb_t = OffQ4::default();
    let mut o_t = OffQ4::default();
    let mut router_t = OffQ4::default();
    let mut head_t = OffQ4::default();
    let mut moe = OffMoe::default();
    let mut norm_off = 0u64;
    for op in art.ops() {
        let t = |i: usize| art.tensor(op.tensors[i]);
        match op.kind {
            OpKind::AttnQkv if op.layer == 0 => {
                norm_off = t(0).unwrap().data_offset;
                qb_t = q4(t(1).unwrap(), group);
            }
            OpKind::AttnOut if op.layer == 0 => o_t = q4(t(0).unwrap(), group),
            OpKind::MoeRoute if op.layer == 0 => router_t = q4(t(1).unwrap(), group),
            OpKind::MoeExpert if op.layer == 0 => {
                let (g, u, dn) = (t(0).unwrap(), t(1).unwrap(), t(2).unwrap());
                moe = OffMoe {
                    gw: g.data_offset, gs: g.scales_offset, gb: g.biases_offset,
                    uw: u.data_offset, us: u.scales_offset, ub: u.biases_offset,
                    dw: dn.data_offset, ds: dn.scales_offset, db: dn.biases_offset,
                    d_model: dm as u32, ffn_dim: ffn as u32,
                    group_size: group, n_active: na as u32,
                    e_rows: g.rows, d_rows: dn.rows,
                };
            }
            OpKind::LmHead => head_t = q4(t(1).unwrap(), group),
            _ => {}
        }
    }

    let moff = d.load_module(PTX_OFF.as_bytes()).unwrap();
    let mmoe = d.load_module(PTX_MOE.as_bytes()).unwrap();
    let mdec = d.load_module(PTX_DEC.as_bytes()).unwrap();
    let f_q4 = moff.function("q4_matvec_off").unwrap();
    let f_q4h = moff.function("q4_matvec_off_h").unwrap();
    let f_qk = moff.function("rmsnorm_qk_off").unwrap();
    let f_norm = moff.function("rmsnorm_off").unwrap();
    let f_gu = moff.function("moe_gate_up_off").unwrap();
    let f_dn = moff.function("moe_down_off").unwrap();
    let f_rd = mmoe.function("moe_reduce").unwrap();
    let f_router = mdec.function("router_topk").unwrap();
    // Must measure the kernel the runtime actually launches.
    let f_attn = moff.function("paged_attention_fast").unwrap();
    let f_merge = moff.function("attention_merge_fast").unwrap();
    let f_cast = mdec.function("cast_f32_f16").unwrap();

    let ctx = 256u32;
    let page = 16u32;
    let pages = ctx.div_ceil(page);
    let n_chunks = 8u32;

    let mut x = d.alloc(dm*2).unwrap();
    let mut xn = d.alloc(dm*2).unwrap();
    let mut tmp = d.alloc(qdim.max(dm).max(vocab)*4).unwrap();
    let mut qbuf = d.alloc(qdim*2).unwrap();
    let mut acts = d.alloc(na*ffn*2).unwrap();
    let mut parts = d.alloc(na*dm*4).unwrap();
    let mut rlog = d.alloc(s.n_experts as usize*4).unwrap();
    let mut sel = d.upload(&(0..na as u32).collect::<Vec<_>>()).unwrap();
    let mut selw = d.upload(&vec![0.125f32; na]).unwrap();
    let mut logits = d.alloc(vocab*4).unwrap();
    let kvel = pages as usize*page as usize*s.n_kv_heads as usize*hd;
    let mut kp = d.alloc(kvel*2).unwrap();
    let mut vp = d.alloc(kvel*2).unwrap();
    let mut bt = d.upload(&(0..pages).collect::<Vec<u32>>()).unwrap();
    let mut pacc = d.alloc(s.n_heads as usize*n_chunks as usize*hd*4).unwrap();
    let mut pm = d.alloc(s.n_heads as usize*n_chunks as usize*4).unwrap();
    let mut pl = d.alloc(s.n_heads as usize*n_chunks as usize*4).unwrap();
    let mut d_seq = d.upload(&[ctx]).unwrap();

    let t = Timer::new().unwrap();
    let bench = |name: &str, count: usize, reps: usize,
                 f: &mut dyn FnMut()| -> (String, f64, usize) {
        let mut best = f64::MAX;
        for _ in 0..reps {
            t.tic();
            f();
            d.sync().unwrap();
            best = best.min(t.toc());
        }
        (name.to_string(), best, count)
    };

    println!("Qwen3-30B: {n_layers} layers, {}/{} experts, ffn {ffn}, d_model {dm}",
             na, s.n_experts);
    let measured_ms: f64 = std::env::var("ZERU_MS").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(10.53);
    println!("measured end to end: {measured_ms:.2} ms/token\n");
    println!("{:<20} {:>10} {:>7} {:>12} {:>8}",
             "kernel", "us each", "count", "ms/token", "% token");
    println!("{:-<20} {:->10} {:->7} {:->12} {:->8}", "", "", "", "", "");

    let mut rows: Vec<(String, f64, usize)> = Vec::new();
    let (mut dmu, mut eps) = (dm as u32, 1e-6f32);

    rows.push(bench("rmsnorm (n1,n2,final)", 2*n_layers+1, 200, &mut || {
        // SAFETY: matches rmsnorm_off.
        unsafe { f_norm.launch((1,1,1),(256,1,1),0, &mut [
            x.as_arg(), art.weights().ptr_arg(), xn.as_arg(),
            arg(&mut norm_off.clone()), arg(&mut dmu), arg(&mut eps)]).unwrap(); }
    }));

    // Production geometry, not the benchmark's own choice: measuring at a
    // different thread count than the runtime launches hid a 2x effect
    // once already.
    let q4t: u32 = std::env::var("ZERU_Q4T").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(128);
    let moet: u32 = std::env::var("ZERU_MOET").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(64);
    println!("geometry: q4 {q4t} threads, moe {moet} threads\n");

    // Dense projections split by shape: q is [4096 x 2048], k/v are
    // [512 x 2048], o is [2048 x 4096]. Lumping them hides which one costs.
    let mut qp = qb_t;
    rows.push(bench("  dense: q proj", n_layers, 100, &mut || {
        // SAFETY: matches q4_matvec_off_h.
        unsafe { f_q4h.launch((qp.rows,1,1),(q4t,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), qbuf.as_arg(), arg(&mut qp)]).unwrap(); }
    }));

    let mut kvp = OffQ4 { rows: (s.n_kv_heads*s.head_dim), ..qb_t };
    rows.push(bench("  dense: k/v proj", 2*n_layers, 200, &mut || {
        // SAFETY: matches q4_matvec_off_h (writes half, no separate cast).
        unsafe { f_q4h.launch((kvp.rows,1,1),(q4t,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), qbuf.as_arg(), arg(&mut kvp)]).unwrap(); }
    }));

    let mut op_ = o_t;
    rows.push(bench("  dense: o proj", n_layers, 100, &mut || {
        // SAFETY: matches q4_matvec_off.
        unsafe { f_q4.launch((op_.rows,1,1),(q4t,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), tmp.as_arg(), arg(&mut op_)]).unwrap(); }
    }));

    // q/k norm, batched into one launch per layer.
    let mut qn_b = d.alloc(qdim*2).unwrap();
    let mut kn_b = d.alloc(kvdim*2).unwrap();
    let mut kbuf = d.alloc(kvdim*2).unwrap();
    let (mut nhh, mut nkvh, mut hdd) = (s.n_heads, s.n_kv_heads, hd as u32);
    let (mut qo2, mut ko2) = (norm_off, norm_off);
    rows.push(bench("qk norm (batched)", n_layers, 200, &mut || {
        // SAFETY: matches rmsnorm_qk_off.
        unsafe { f_qk.launch((s.n_heads + s.n_kv_heads,1,1),(hd as u32,1,1),0, &mut [
            qbuf.as_arg(), kbuf.as_arg(), art.weights().ptr_arg(),
            qn_b.as_arg(), kn_b.as_arg(), arg(&mut qo2), arg(&mut ko2),
            arg(&mut nhh), arg(&mut nkvh), arg(&mut hdd), arg(&mut eps)]).unwrap(); }
    }));

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttnFastParams {
        n_heads: u32, n_kv_heads: u32, head_dim: u32,
        page_size: u32, max_pages: u32, scale: f32,
    }
    let mut ap = AttnFastParams {
        n_heads: s.n_heads, n_kv_heads: s.n_kv_heads, head_dim: hd as u32,
        page_size: page, max_pages: pages,
        scale: 1.0/(hd as f32).sqrt(),
    };
    let mut nc = n_chunks;
    let mut ao = d.alloc(qdim*2).unwrap();
    rows.push(bench("attention", n_layers, 100, &mut || {
        // SAFETY: matches paged_attention_fast then attention_merge_fast.
        unsafe {
            f_attn.launch((s.n_heads, n_chunks,1),(hd as u32,1,1),0, &mut [
                qbuf.as_arg(), kp.as_arg(), vp.as_arg(), bt.as_arg(),
                pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                arg(&mut ap), arg(&mut nc), d_seq.as_arg()]).unwrap();
            f_merge.launch((s.n_heads,1,1),(hd as u32,1,1),0, &mut [
                pacc.as_arg(), pm.as_arg(), pl.as_arg(), ao.as_arg(),
                arg(&mut ap), arg(&mut nc)]).unwrap();
        }
    }));

    let mut rp = router_t;
    rows.push(bench("  routed: router mv", n_layers, 200, &mut || {
        // SAFETY: matches q4_matvec_off.
        unsafe { f_q4.launch((rp.rows,1,1),(q4t,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), rlog.as_arg(), arg(&mut rp)]).unwrap(); }
    }));

    let (mut nex, mut kk, mut ntk) = (s.n_experts, na as u32, 1u32);
    rows.push(bench("  routed: topk", n_layers, 200, &mut || {
        // SAFETY: matches router_topk.
        unsafe { f_router.launch((1,1,1),(128,1,1),0, &mut [
            rlog.as_arg(), sel.as_arg(), selw.as_arg(),
            arg(&mut nex), arg(&mut kk), arg(&mut ntk)]).unwrap(); }
    }));

    let mut om = moe;
    rows.push(bench("  routed: gate+up", n_layers, 60, &mut || {
        // SAFETY: matches moe_gate_up_off.
        unsafe { f_gu.launch((ffn as u32, na as u32,1),(moet,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), sel.as_arg(),
            acts.as_arg(), arg(&mut om)]).unwrap(); }
    }));

    rows.push(bench("  routed: down", n_layers, 60, &mut || {
        // SAFETY: matches moe_down_off.
        unsafe { f_dn.launch(((dm as u32).div_ceil(2), na as u32,1),(moet,1,1),0, &mut [
            art.weights().ptr_arg(), acts.as_arg(), sel.as_arg(),
            parts.as_arg(), arg(&mut om)]).unwrap(); }
    }));

    let mut mpr = MoeParams { d_model: dm as u32, ffn_dim: ffn as u32,
                              group_size: group, n_active: na as u32 };
    rows.push(bench("  routed: reduce", n_layers, 300, &mut || {
        // SAFETY: matches moe_reduce.
        unsafe { f_rd.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0, &mut [
            parts.as_arg(), selw.as_arg(), x.as_arg(), arg(&mut mpr)]).unwrap(); }
    }));

    let mut hp = head_t;
    rows.push(bench("lm_head", 1, 60, &mut || {
        // SAFETY: matches q4_matvec_off.
        unsafe { f_q4.launch((hp.rows,1,1),(q4t,1,1),0, &mut [
            art.weights().ptr_arg(), xn.as_arg(), logits.as_arg(), arg(&mut hp)]).unwrap(); }
    }));

    let mut total = 0.0;
    for (n, each, c) in &rows {
        let ms = each * *c as f64 * 1e3;
        total += ms;
        println!("{:<20} {:>10.2} {:>7} {:>12.3} {:>7.1}%",
                 n, each*1e6, c, ms, ms/measured_ms*100.0);
    }
    println!("{:-<20} {:->10} {:->7} {:->12} {:->8}", "", "", "", "", "");
    let dense: f64 = rows.iter().filter(|(n,_,_)| n.contains("dense"))
        .map(|(_,e,c)| e * *c as f64 * 1e3).sum();
    let routed: f64 = rows.iter().filter(|(n,_,_)| n.contains("routed"))
        .map(|(_,e,c)| e * *c as f64 * 1e3).sum();
    let other = total - dense - routed;
    println!("{:<20} {:>10} {:>7} {:>12.3} {:>7.1}%",
             "DENSE total", "", "", dense, dense/measured_ms*100.0);
    println!("{:<20} {:>10} {:>7} {:>12.3} {:>7.1}%",
             "ROUTED total", "", "", routed, routed/measured_ms*100.0);
    println!("{:<20} {:>10} {:>7} {:>12.3} {:>7.1}%",
             "other", "", "", other, other/measured_ms*100.0);
    println!("{:<20} {:>10} {:>7} {:>12.3} {:>7.1}%",
             "SUM", "", "", total, total/measured_ms*100.0);
    println!("\nmeasured end to end: {measured_ms:.3} ms");
    println!("difference:          {:+.3} ms", measured_ms - total);
    println!("(isolated timing adds per-launch overhead that overlaps in a");
    println!(" real run, so the sum exceeds the total; ratios are the point)");
    let _ = &mut o_t;
}
