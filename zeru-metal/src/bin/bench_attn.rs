//! How fast is paged attention, and does it matter?
//!
//! Reports achieved bandwidth against the device roofline. Decode attention
//! is memory-bound: it reads the whole KV cache and does ~2 FLOP per byte,
//! so time is governed by how fast KV can be streamed, not by arithmetic.

use zeru_metal::*;

fn bytes_read(p: &AttnParams, total_len: u64) -> u64 {
    // K and V, f16, for every position, per KV head.
    2 * total_len * p.n_kv_heads as u64 * p.head_dim as u64 * 2
}

fn main() {
    let d = Device::new().expect("device");
    println!("device: {}  unified: {}", d.name(), d.has_unified_memory());

    let lib = d.compile(PAGED_ATTENTION_SRC).expect("compile");
    let pipe = d.pipeline(&lib, "paged_attention").expect("pipeline");
    println!(
        "simd width {}  max threads/group {}\n",
        pipe.thread_execution_width(),
        pipe.max_threads_per_group()
    );

    // Qwen3-30B-A3B attention shape.
    let (n_heads, n_kv_heads, head_dim, page_size) = (32u32, 4u32, 128u32, 16u32);

    println!(
        "{:>6} {:>5} {:>9} {:>10} {:>9} {:>10}",
        "seqs", "ctx", "KV MB", "time ms", "GB/s", "us/token"
    );
    println!(
        "{:->6} {:->5} {:->9} {:->10} {:->9} {:->10}",
        "", "", "", "", "", ""
    );

    for &(n_seqs, ctx) in &[
        (1u32, 512u32),
        (1, 2048),
        (1, 8192),
        (8, 2048),
        (32, 2048),
        (64, 2048),
    ] {
        let max_pages = ctx.div_ceil(page_size);
        let p = AttnParams::new(n_seqs, n_heads, n_kv_heads, head_dim, page_size, max_pages)
            .expect("params");

        let n_pages = (n_seqs * max_pages) as usize;
        let kv_elems = n_pages * page_size as usize * n_kv_heads as usize * head_dim as usize;

        let q = vec![0x3c00u16; (n_seqs * n_heads * head_dim) as usize]; // 1.0h
        let k = vec![0x3800u16; kv_elems]; // 0.5h
        let v = vec![0x3800u16; kv_elems];
        let bt: Vec<u32> = (0..n_pages as u32).collect();
        let lens = vec![ctx; n_seqs as usize];

        let bq = d.buffer_from(&q, Storage::Shared).unwrap();
        let bk = d.buffer_from(&k, Storage::Shared).unwrap();
        let bv = d.buffer_from(&v, Storage::Shared).unwrap();
        let bbt = d.buffer_from(&bt, Storage::Shared).unwrap();
        let bl = d.buffer_from(&lens, Storage::Shared).unwrap();
        let bo = d
            .new_buffer((n_seqs * n_heads * head_dim) as usize * 2, Storage::Shared)
            .unwrap();

        let threads: usize = std::env::var("ZERU_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(zeru_metal::attention::BEST_THREADS_PER_GROUP);
        let mut best = f64::MAX;
        for _ in 0..20 {
            let cb = d.command_buffer();
            let e = cb.encoder();
            e.set_pipeline(&pipe);
            e.set_buffer(0, &bq);
            e.set_buffer(1, &bk);
            e.set_buffer(2, &bv);
            e.set_buffer(3, &bbt);
            e.set_buffer(4, &bl);
            e.set_buffer(5, &bo);
            e.set_bytes(6, &p);
            e.dispatch((n_seqs as usize, n_heads as usize, 1), (threads, 1, 1));
            e.end();
            cb.commit_and_wait();
            best = best.min(cb.gpu_time());
        }

        let total_len = n_seqs as u64 * ctx as u64;
        let by = bytes_read(&p, total_len);
        // Each query head re-reads its KV group's cache.
        let group = (n_heads / n_kv_heads) as u64;
        let effective = by * group;
        println!(
            "{:>6} {:>5} {:>9.1} {:>10.3} {:>9.1} {:>10.1}",
            n_seqs,
            ctx,
            by as f64 / 1e6,
            best * 1e3,
            effective as f64 / best / 1e9,
            best * 1e6 / n_seqs as f64
        );
    }

    println!("\nNote: GB/s counts each query head's re-read of its KV group.");
    println!("M5 unified memory bandwidth is the ceiling to compare against.");
}
