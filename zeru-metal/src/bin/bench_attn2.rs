//! Attention cost at the shapes `generate` actually runs.
//!
//! The earlier attention benchmark used the Qwen3-30B shape (32 heads /
//! 4 KV heads, GQA) and uniform synthetic KV. This measures OLMoE's shape
//! (16 heads / 16 KV heads -- full MHA, no GQA) with distinct KV data, at
//! the context lengths a real generation reaches.

use zeru_metal::attention::BEST_THREADS_PER_GROUP as ATTN_T;
use zeru_metal::*;

// Indices walk several parallel arrays, so the loop variable is the
// point rather than an accident.
#[allow(clippy::needless_range_loop)]
fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    // OLMoE: 16 heads, 16 kv heads (MHA), head_dim 128.
    let (n_heads, n_kv, hd, page) = (16u32, 16u32, 128u32, 16u32);
    let layers = 16usize;

    println!("OLMoE attention: {n_heads} heads / {n_kv} kv (MHA), head_dim {hd}");
    println!("current config: {ATTN_T} threads/group\n");
    println!(
        "{:>6} {:>10} {:>9} {:>9} {:>10} {:>12}",
        "ctx", "KV MB", "threads", "ms", "GB/s", "ms/token x16"
    );
    println!(
        "{:->6} {:->10} {:->9} {:->9} {:->10} {:->12}",
        "", "", "", "", "", ""
    );

    for &ctx in &[64u32, 256, 1024] {
        let pages = ctx.div_ceil(page);
        let ap = AttnParams::new(1, n_heads, n_kv, hd, page, pages).unwrap();
        let kv_elems = pages as usize * page as usize * n_kv as usize * hd as usize;

        // Distinct values, not a repeated constant: a uniform buffer is
        // cache-friendly and reports bandwidth the real model never sees.
        let kdata: Vec<u16> = (0..kv_elems)
            .map(|i| ((i * 2654435761) >> 13) as u16 & 0x7BFF)
            .collect();
        let vdata: Vec<u16> = (0..kv_elems)
            .map(|i| ((i * 40503) >> 7) as u16 & 0x7BFF)
            .collect();
        let q: Vec<u16> = (0..(n_heads * hd) as usize)
            .map(|i| (0x3000 + (i & 0xFF)) as u16)
            .collect();

        let bq = d.buffer_from(&q, Storage::Shared).unwrap();
        let bk = d.buffer_from(&kdata, Storage::Shared).unwrap();
        let bv = d.buffer_from(&vdata, Storage::Shared).unwrap();
        let bt = d
            .buffer_from(&(0..pages).collect::<Vec<_>>(), Storage::Shared)
            .unwrap();
        let bl = d.buffer_from(&[ctx], Storage::Shared).unwrap();
        let bo = d
            .new_buffer((n_heads * hd) as usize * 2, Storage::Shared)
            .unwrap();

        // Each query head reads its own KV head's cache (MHA: no sharing).
        let bytes = 2.0 * ctx as f64 * n_kv as f64 * hd as f64 * 2.0;

        for &t in &[32usize, 64, 128, 256] {
            let mut best = f64::MAX;
            for _ in 0..150 {
                let cb = d.command_buffer();
                let e = cb.encoder();
                e.set_pipeline(&pipe);
                e.set_buffer(0, &bq);
                e.set_buffer(1, &bk);
                e.set_buffer(2, &bv);
                e.set_buffer(3, &bt);
                e.set_buffer(4, &bl);
                e.set_buffer(5, &bo);
                e.set_bytes(6, &ap);
                e.dispatch((1, n_heads as usize, 1), (t, 1, 1));
                e.end();
                cb.commit_and_wait();
                best = best.min(cb.gpu_time());
            }
            let mark = if t == ATTN_T { " <- current" } else { "" };
            println!(
                "{:>6} {:>10.2} {:>9} {:>9.4} {:>10.1} {:>12.3}{}",
                ctx,
                bytes / 1e6,
                t,
                best * 1e3,
                bytes / best / 1e9,
                best * layers as f64 * 1e3,
                mark
            );
        }
        println!();
    }
    // --- split-sequence version ---
    println!("=== SPLIT-SEQUENCE KERNEL ===");
    let slib = d.compile(PAGED_ATTENTION_SPLIT_SRC).expect("split compile");
    let p_split = d.pipeline(&slib, "paged_attention_split").unwrap();
    let p_merge = d.pipeline(&slib, "attention_merge").unwrap();

    println!(
        "{:>6} {:>8} {:>9} {:>9} {:>10} {:>12}",
        "ctx", "chunks", "threads", "ms", "GB/s", "ms/token x16"
    );
    println!(
        "{:->6} {:->8} {:->9} {:->9} {:->10} {:->12}",
        "", "", "", "", "", ""
    );

    for &ctx in &[64u32, 256, 1024] {
        let pages = ctx.div_ceil(page);
        let ap = AttnParams::new(1, n_heads, n_kv, hd, page, pages).unwrap();
        let kv_elems = pages as usize * page as usize * n_kv as usize * hd as usize;
        let kdata: Vec<u16> = (0..kv_elems)
            .map(|i| ((i * 2654435761) >> 13) as u16 & 0x7BFF)
            .collect();
        let vdata: Vec<u16> = (0..kv_elems)
            .map(|i| ((i * 40503) >> 7) as u16 & 0x7BFF)
            .collect();
        let q: Vec<u16> = (0..(n_heads * hd) as usize)
            .map(|i| (0x3000 + (i & 0xFF)) as u16)
            .collect();
        let bq = d.buffer_from(&q, Storage::Shared).unwrap();
        let bk = d.buffer_from(&kdata, Storage::Shared).unwrap();
        let bv = d.buffer_from(&vdata, Storage::Shared).unwrap();
        let bt = d
            .buffer_from(&(0..pages).collect::<Vec<_>>(), Storage::Shared)
            .unwrap();
        let bl = d.buffer_from(&[ctx], Storage::Shared).unwrap();
        let bo = d
            .new_buffer((n_heads * hd) as usize * 2, Storage::Shared)
            .unwrap();
        let bytes = 2.0 * ctx as f64 * n_kv as f64 * hd as f64 * 2.0;

        for &nch in &[2u32, 4, 8, 16] {
            let sp = AttnSplitParams::new(ap, nch);
            let pa = d
                .new_buffer((n_heads * nch * hd) as usize * 4, Storage::Shared)
                .unwrap();
            let pm = d
                .new_buffer((n_heads * nch) as usize * 4, Storage::Shared)
                .unwrap();
            let pl = d
                .new_buffer((n_heads * nch) as usize * 4, Storage::Shared)
                .unwrap();
            for &t in &[32usize, 64] {
                let mut best = f64::MAX;
                for _ in 0..150 {
                    let cb = d.command_buffer();
                    let e = cb.encoder();
                    e.set_pipeline(&p_split);
                    e.set_buffer(0, &bq);
                    e.set_buffer(1, &bk);
                    e.set_buffer(2, &bv);
                    e.set_buffer(3, &bt);
                    e.set_buffer(4, &bl);
                    e.set_buffer(5, &pa);
                    e.set_buffer(6, &pm);
                    e.set_buffer(7, &pl);
                    e.set_bytes(8, &sp);
                    e.dispatch((n_heads as usize, nch as usize, 1), (t, 1, 1));
                    e.set_pipeline(&p_merge);
                    e.set_buffer(0, &pa);
                    e.set_buffer(1, &pm);
                    e.set_buffer(2, &pl);
                    e.set_buffer(3, &bo);
                    e.set_bytes(4, &sp);
                    e.dispatch((n_heads as usize, 1, 1), (1, 1, 1));
                    e.end();
                    cb.commit_and_wait();
                    best = best.min(cb.gpu_time());
                }
                println!(
                    "{:>6} {:>8} {:>9} {:>9.4} {:>10.1} {:>12.3}",
                    ctx,
                    nch,
                    t,
                    best * 1e3,
                    bytes / best / 1e9,
                    best * layers as f64 * 1e3
                );
            }
        }
        println!();
    }
    println!("roofline 129 GB/s. Anything above means the KV stayed in cache.");
}
