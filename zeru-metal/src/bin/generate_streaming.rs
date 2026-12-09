//! Generation with experts streamed from disk through the cache.
//!
//! `generate` uploads every expert to the GPU up front: 3.4 GB for OLMoE,
//! 15.9 GB for Qwen3-30B. This version keeps only `slots` experts per layer
//! resident and reads the rest on demand.
//!
//! The arena is one page-aligned allocation wrapped as a Metal buffer with
//! no copy -- on Apple Silicon the CPU and GPU share it, so a cache fill is
//! a `pread` into memory the kernels can already see.

use zeru_cache::io::ReadPool;
use zeru_cache::sys;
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

fn load_f16(d: &Device, st: &SafeTensors, n: &str) -> Buffer {
    d.buffer_from(&st.typed::<u16>(n, Dtype::F16).unwrap(), Storage::Shared)
        .unwrap()
}

struct LayerW {
    q: QW,
    k: QW,
    v: QW,
    o: QW,
    q_norm: Buffer,
    k_norm: Buffer,
    norm1: Buffer,
    norm2: Buffer,
    router: QW,
}

/// Page-aligned arena the cache fills and the GPU reads.
struct Arena {
    base: *mut u8,
    layout: std::alloc::Layout,
}

impl Arena {
    fn new(bytes: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes, 16384).unwrap();
        // SAFETY: non-zero size, valid alignment.
        let base = unsafe { std::alloc::alloc(layout) };
        assert!(!base.is_null(), "arena alloc of {bytes} failed");
        Arena { base, layout }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: base came from alloc with this layout.
        unsafe { std::alloc::dealloc(self.base, self.layout) };
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a
        .get(1)
        .map(String::as_str)
        .unwrap_or("/Users/a/Projects/aries/trace-capture/model-olmoe");
    let expert_file = a
        .get(2)
        .map(String::as_str)
        .unwrap_or("/tmp/olmoe-experts.bin");
    let tokens: Vec<u32> = a
        .get(3)
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![510, 5347, 273, 6181, 310]);
    let n_new: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);
    let slots: u32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);

    let cfg =
        ModelConfig::from_json(&std::fs::read_to_string(format!("{dir}/config.json")).unwrap())
            .unwrap();
    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).unwrap();
    let d = Device::new().unwrap();

    // Expert block geometry, matching pack_experts.
    let p0 = "model.layers.0.mlp.experts.0";
    let gw = st.info(&format!("{p0}.gate_proj.weight")).unwrap();
    let gs = st.info(&format!("{p0}.gate_proj.scales")).unwrap();
    let dw = st.info(&format!("{p0}.down_proj.weight")).unwrap();
    let ds = st.info(&format!("{p0}.down_proj.scales")).unwrap();
    let sz = ExpertSizes {
        gate_w: gw.numel() * 4,
        gate_sb: gs.numel(),
        up_w: gw.numel() * 4,
        up_sb: gs.numel(),
        down_w: dw.numel() * 4,
        down_sb: ds.numel(),
    };
    let block = sz.packed_bytes();
    let stride = (block + 16383) & !16383;

    assert!(
        slots as usize > cfg.n_active,
        "slots ({slots}) must exceed active experts ({})",
        cfg.n_active
    );

    let arena_bytes = cfg.n_layers * slots as usize * stride;
    println!(
        "streaming: {slots} slots/layer x {} layers x {:.2} MB = {:.2} GB resident",
        cfg.n_layers,
        stride as f64 / 1e6,
        arena_bytes as f64 / 1e9
    );
    println!(
        "  (full upload would be {:.2} GB)",
        (cfg.n_layers * cfg.n_experts * stride) as f64 / 1e9
    );

    let arena = Arena::new(arena_bytes);
    // SAFETY: arena.base is 16 KB aligned, valid for arena_bytes, and the
    // Arena outlives the Buffer (both live to the end of main).
    let expert_buf = unsafe { d.buffer_no_copy(arena.base as *mut core::ffi::c_void, arena_bytes) }
        .expect("wrap arena");

    // Open the packed file and start the reader pool.
    let mut cpath = [0u8; 4096];
    cpath[..expert_file.len()].copy_from_slice(expert_file.as_bytes());
    // SAFETY: NUL-terminated by the zeroed array.
    let fd = unsafe { sys::open(cpath.as_ptr() as *const _, sys::O_RDONLY) };
    assert!(fd >= 0, "open {expert_file}");
    let pool = ReadPool::new(fd, 8);

    let mut slotmap = SlotMap::new(cfg.n_layers, slots);

    // Non-expert weights, uploaded once.
    let embed = load_q(&d, &st, "model.embed_tokens");
    let lm_head = load_q(&d, &st, "lm_head");
    let final_norm = load_f16(&d, &st, "model.norm.weight");
    let layers: Vec<LayerW> = (0..cfg.n_layers)
        .map(|l| {
            let p = format!("model.layers.{l}");
            LayerW {
                q: load_q(&d, &st, &format!("{p}.self_attn.q_proj")),
                k: load_q(&d, &st, &format!("{p}.self_attn.k_proj")),
                v: load_q(&d, &st, &format!("{p}.self_attn.v_proj")),
                o: load_q(&d, &st, &format!("{p}.self_attn.o_proj")),
                q_norm: load_f16(&d, &st, &format!("{p}.self_attn.q_norm.weight")),
                k_norm: load_f16(&d, &st, &format!("{p}.self_attn.k_norm.weight")),
                norm1: load_f16(&d, &st, &format!("{p}.input_layernorm.weight")),
                norm2: load_f16(&d, &st, &format!("{p}.post_attention_layernorm.weight")),
                router: load_q(&d, &st, &format!("{p}.mlp.gate")),
            }
        })
        .collect();

    let lq = d.compile(Q4_MLX_MATMUL_SRC).unwrap();
    let ld = d.compile(DECODE_SRC).unwrap();
    let la = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let lmod = d.compile(MODEL_SRC).unwrap();
    let lmoe = d.compile(MOE_SLOTS_SRC).unwrap();
    let lmoe2 = d.compile(MOE_FUSED_SRC).unwrap();
    let p_q4 = d.pipeline(&lq, "q4_mlx_matvec").unwrap();
    let p_norm = d.pipeline(&ld, "rmsnorm").unwrap();
    let p_router = d.pipeline(&ld, "router_topk").unwrap();
    let p_cast = d.pipeline(&ld, "cast_f32_f16").unwrap();
    let p_accum = d.pipeline(&ld, "accum_scaled").unwrap();
    let p_attn = d.pipeline(&la, "paged_attention").unwrap();
    let p_rope = d.pipeline(&lmod, "rope_inplace").unwrap();
    let p_kvw = d.pipeline(&lmod, "kv_write").unwrap();
    let p_embed = d.pipeline(&lmod, "embed_lookup").unwrap();
    let p_argmax = d.pipeline(&lmod, "argmax").unwrap();
    let p_gu = d.pipeline(&lmoe, "moe_gate_up_slots").unwrap();
    let p_dn = d.pipeline(&lmoe, "moe_down_slots").unwrap();
    let p_rd = d.pipeline(&lmoe2, "moe_reduce").unwrap();

    let dm = cfg.d_model;
    let hd = cfg.head_dim;
    let qdim = cfg.n_heads * hd;
    let kvdim = cfg.n_kv_heads * hd;
    let ffn = cfg.ffn_dim;
    let na = cfg.n_active;
    let max_ctx = (tokens.len() + n_new + 16) as u32;
    let page = 16u32;
    let pages = max_ctx.div_ceil(page);

    let x = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let xn = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let tmp = d
        .new_buffer(qdim.max(dm).max(cfg.vocab_size) * 4, Storage::Shared)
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
    let rlog = d.new_buffer(cfg.n_experts * 4, Storage::Shared).unwrap();
    let sel = d.new_buffer(na * 4, Storage::Shared).unwrap();
    let selw = d.new_buffer(na * 4, Storage::Shared).unwrap();
    let slotbuf = d.new_buffer(na * 4, Storage::Shared).unwrap();
    let logits = d.new_buffer(cfg.vocab_size * 4, Storage::Shared).unwrap();
    let ntok = d.new_buffer(4, Storage::Shared).unwrap();

    let kvel = pages as usize * page as usize * cfg.n_kv_heads * hd;
    let kp: Vec<Buffer> = (0..cfg.n_layers)
        .map(|_| d.new_buffer(kvel * 2, Storage::Shared).unwrap())
        .collect();
    let vp: Vec<Buffer> = (0..cfg.n_layers)
        .map(|_| d.new_buffer(kvel * 2, Storage::Shared).unwrap())
        .collect();
    let bt = d
        .buffer_from(&(0..pages).collect::<Vec<_>>(), Storage::Shared)
        .unwrap();
    let bl = d.new_buffer(4, Storage::Shared).unwrap();

    let offs = sz.offsets();
    let mp = MoeSlotParams {
        d_model: dm as u32,
        ffn_dim: ffn as u32,
        group_size: cfg.group_size as u32,
        n_active: na as u32,
        slot_stride: stride as u32,
        slots_per_layer: slots,
        off_gate_w: offs[0] as u32,
        off_gate_s: offs[1] as u32,
        off_up_w: offs[2] as u32,
        off_up_s: offs[3] as u32,
        off_down_w: offs[4] as u32,
        off_down_s: offs[5] as u32,
        gate_sb: sz.gate_sb as u32,
        up_sb: sz.up_sb as u32,
        down_sb: sz.down_sb as u32,
    };

    let mut out_tokens = Vec::new();
    let mut all = tokens.clone();
    let mut tot_hits = 0usize;
    let mut tot_miss = 0usize;
    let t0 = std::time::Instant::now();

    for step in 0..(tokens.len() + n_new) {
        let pos = step as u32;
        let tok = if step < tokens.len() {
            tokens[step]
        } else {
            *all.last().unwrap()
        };
        // SAFETY: Shared buffer, no GPU work in flight.
        unsafe {
            *(bl.contents() as *mut u32) = pos + 1;
        }
        let ap = AttnParams::new(
            1,
            cfg.n_heads as u32,
            cfg.n_kv_heads as u32,
            hd as u32,
            page,
            pages,
        )
        .unwrap();

        // Phase 1: routers for every layer, so all cache misses are known
        // before any expert compute begins.
        let cb_r = d.command_buffer();
        let er = cb_r.encoder();
        er.set_pipeline(&p_embed);
        er.set_buffer(0, &embed.w);
        er.set_buffer(1, &embed.s);
        er.set_buffer(2, &embed.b);
        er.set_buffer(3, &x);
        er.set_bytes(4, &tok);
        er.set_bytes(5, &(dm as u32));
        er.set_bytes(6, &(cfg.group_size as u32));
        er.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
        er.end();
        cb_r.commit_and_wait();

        for (li, l) in layers.iter().enumerate() {
            let cb = d.command_buffer();
            let e = cb.encoder();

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
                e.set_buffer(4, &tmp);
                e.set_bytes(5, &p);
                e.dispatch((w.rows as usize, 1, 1), (Q4_T, 1, 1));
                e.set_pipeline(&p_cast);
                e.set_buffer(0, &tmp);
                e.set_buffer(1, dst);
                e.set_bytes(2, &(n as u32));
                e.dispatch((n.div_ceil(256), 1, 1), (256, 1, 1));
            }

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
            e.set_buffer(2, &kp[li]);
            e.set_buffer(3, &vp[li]);
            e.set_bytes(4, &pos);
            e.set_bytes(5, &page);
            e.set_bytes(6, &(cfg.n_kv_heads as u32));
            e.set_bytes(7, &(hd as u32));
            e.dispatch((kvdim.div_ceil(256), 1, 1), (256, 1, 1));

            e.set_pipeline(&p_attn);
            e.set_buffer(0, &qn);
            e.set_buffer(1, &kp[li]);
            e.set_buffer(2, &vp[li]);
            e.set_buffer(3, &bt);
            e.set_buffer(4, &bl);
            e.set_buffer(5, &ao);
            e.set_bytes(6, &ap);
            e.dispatch((1, cfg.n_heads, 1), (ATTN_T, 1, 1));

            let po = Q4MlxParams::new(l.o.rows, l.o.cols, cfg.group_size as u32).unwrap();
            e.set_pipeline(&p_q4);
            e.set_buffer(0, &l.o.w);
            e.set_buffer(1, &l.o.s);
            e.set_buffer(2, &l.o.b);
            e.set_buffer(3, &ao);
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
            e.set_buffer(4, &rlog);
            e.set_bytes(5, &pr);
            e.dispatch((cfg.n_experts, 1, 1), (Q4_T, 1, 1));

            e.set_pipeline(&p_router);
            e.set_buffer(0, &rlog);
            e.set_buffer(1, &sel);
            e.set_buffer(2, &selw);
            e.set_bytes(3, &(cfg.n_experts as u32));
            e.set_bytes(4, &(na as u32));
            e.set_bytes(5, &0u32);
            e.dispatch((1, 1, 1), (64, 1, 1));
            e.end();
            cb.commit_and_wait();

            // Router chosen: map to slots and fill any misses from disk.
            // SAFETY: Shared buffer, GPU work complete.
            let chosen: Vec<u32> = unsafe { sel.as_slice::<u32>() }[..na].to_vec();
            let (res, to_load) = slotmap.resolve(li, &chosen);
            tot_hits += res.hits;
            tot_miss += res.misses;

            for &(expert, slot) in &to_load {
                let src = ((li * cfg.n_experts + expert as usize) * stride) as u64;
                let dst_off = (li * slots as usize + slot as usize) * stride;
                // SAFETY: dst is inside the arena (slot < slots, li < layers),
                // the range is `block` bytes of a `stride`-sized slot, and no
                // other in-flight read targets this slot.
                unsafe {
                    pool.submit(src, block, arena.base.add(dst_off));
                }
            }
            pool.wait();

            // SAFETY: Shared buffer, no GPU work in flight.
            unsafe {
                let p = slotbuf.contents() as *mut u32;
                for (i, &s) in res.slots.iter().enumerate() {
                    *p.add(i) = (li * slots as usize) as u32 + s;
                }
            }

            let cb2 = d.command_buffer();
            let e2 = cb2.encoder();
            e2.set_pipeline(&p_gu);
            e2.set_buffer(0, &expert_buf);
            e2.set_buffer(1, &xn);
            e2.set_buffer(2, &slotbuf);
            e2.set_buffer(3, &acts);
            e2.set_bytes(4, &mp);
            e2.dispatch((ffn, na, 1), (64, 1, 1));

            e2.set_pipeline(&p_dn);
            e2.set_buffer(0, &expert_buf);
            e2.set_buffer(1, &acts);
            e2.set_buffer(2, &slotbuf);
            e2.set_buffer(3, &parts);
            e2.set_bytes(4, &mp);
            e2.dispatch((dm.div_ceil(2), na, 1), (32, 1, 1));

            e2.set_pipeline(&p_rd);
            let rp2 = MoeParams {
                d_model: dm as u32,
                ffn_dim: ffn as u32,
                group_size: cfg.group_size as u32,
                n_active: na as u32,
            };
            e2.set_buffer(0, &parts);
            e2.set_buffer(1, &selw);
            e2.set_buffer(2, &x);
            e2.set_bytes(3, &rp2);
            e2.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
            e2.end();
            cb2.commit_and_wait();
        }

        let cb3 = d.command_buffer();
        let e3 = cb3.encoder();
        e3.set_pipeline(&p_norm);
        e3.set_buffer(0, &x);
        e3.set_buffer(1, &final_norm);
        e3.set_buffer(2, &xn);
        e3.set_bytes(3, &(dm as u32));
        e3.set_bytes(4, &cfg.rms_eps);
        e3.dispatch((1, 1, 1), (256, 1, 1));
        let hp = Q4MlxParams::new(lm_head.rows, lm_head.cols, cfg.group_size as u32).unwrap();
        e3.set_pipeline(&p_q4);
        e3.set_buffer(0, &lm_head.w);
        e3.set_buffer(1, &lm_head.s);
        e3.set_buffer(2, &lm_head.b);
        e3.set_buffer(3, &xn);
        e3.set_buffer(4, &logits);
        e3.set_bytes(5, &hp);
        e3.dispatch((cfg.vocab_size, 1, 1), (Q4_T, 1, 1));
        e3.set_pipeline(&p_argmax);
        e3.set_buffer(0, &logits);
        e3.set_buffer(1, &ntok);
        e3.set_bytes(2, &(cfg.vocab_size as u32));
        e3.dispatch((1, 1, 1), (256, 1, 1));
        e3.end();
        cb3.commit_and_wait();

        // SAFETY: Shared buffer, GPU work complete.
        let nt: &[u32] = unsafe { ntok.as_slice() };
        if step + 1 >= tokens.len() {
            out_tokens.push(nt[0]);
            all.push(nt[0]);
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let (reads, bytes, _, errs) = pool.stats.snapshot();
    eprintln!(
        "\ngenerated {} tokens in {:.2}s = {:.1} tok/s",
        out_tokens.len(),
        dt,
        out_tokens.len() as f64 / dt
    );
    eprintln!(
        "cache: {:.1}% hit ({} hits, {} misses)",
        tot_hits as f64 / (tot_hits + tot_miss) as f64 * 100.0,
        tot_hits,
        tot_miss
    );
    eprintln!(
        "disk:  {reads} reads, {:.2} GB, {errs} errors",
        bytes as f64 / 1e9
    );
    println!(
        "{}",
        out_tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    // SAFETY: fd was opened by us; pool is dropped first by scope order.
    drop(pool);
    unsafe { sys::close(fd) };
}
