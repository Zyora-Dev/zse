//! Replay a real routing trace through the cache against a real file.
//!
//! The simulator predicted hit rates from the same trace. This runs the
//! actual code path -- LRU plus threaded pread against bytes on disk -- so
//! the two can be compared. A gap means the implementation disagrees with
//! the model, and the implementation is what ships.

use std::io::Write;
use zeru_cache::{sys::now_ns, ExpertCache, ExpertLocation};

fn main() {
    // Which eviction policy to measure. LFU won on every real trace
    // captured so far; see the policy module header.
    let policy = std::env::var("ZERU_CACHE_POLICY")
        .ok()
        .and_then(|v| zeru_cache::policy::Policy::from_name(&v))
        .unwrap_or(zeru_cache::policy::Policy::Lfu);

    let args: Vec<String> = std::env::args().collect();
    let trace_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("../trace-capture/trace-olmoe.bin");
    let slots: u16 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let expert_bytes: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3_145_728); // OLMoE: ffn 1024 * hidden 2048 * 3 / 2

    let raw = std::fs::read(trace_path).expect("read trace");
    assert_eq!(&raw[0..4], b"ZTRC", "bad trace magic");
    let g = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as usize;
    let (n_layers, n_experts, n_active, n_tokens) = (g(4), g(8), g(12), g(16));

    println!("trace: {n_layers} layers, {n_active}/{n_experts} experts, {n_tokens} tokens");
    println!(
        "cache: {slots} slots/layer, {:.2} MB per expert",
        expert_bytes as f64 / 1e6
    );

    let experts: Vec<u16> = (0..n_tokens * n_layers * n_active)
        .map(|i| u16::from_le_bytes([raw[20 + i * 2], raw[21 + i * 2]]))
        .collect();

    // Build a backing file with real bytes: one tagged block per expert.
    // Platform temp dir, not /tmp: this binary builds on Windows too.
    let art_path = std::env::temp_dir().join("zeru_replay_artifact.bin");
    let art = art_path.to_string_lossy();
    let art = art.as_ref();
    let total = n_layers * n_experts * expert_bytes;
    println!("writing {:.2} GB artifact ...", total as f64 / 1e9);
    {
        let mut f = std::fs::File::create(art).expect("create");
        let mut block = vec![0u8; expert_bytes];
        for l in 0..n_layers {
            for e in 0..n_experts {
                block[0] = ((l * n_experts + e) % 251 + 1) as u8;
                f.write_all(&block).expect("write");
            }
        }
        f.sync_all().unwrap();
    }
    let locs: Vec<ExpertLocation> = (0..n_layers * n_experts)
        .map(|i| ExpertLocation {
            offset: (i * expert_bytes) as u64,
            len: expert_bytes as u32,
        })
        .collect();

    // Drop the page cache for this file as far as we can: reopen fresh.
    let mut cache = ExpertCache::open(
        art,
        n_layers,
        n_experts,
        slots,
        expert_bytes,
        locs,
        8,
        policy,
    )
    .expect("open cache");

    println!(
        "arena: {:.2} GB resident\n",
        cache.arena_bytes() as f64 / 1e9
    );

    let mut slot_out = Vec::with_capacity(n_active);
    let t0 = now_ns();
    for t in 0..n_tokens {
        for l in 0..n_layers {
            let base = (t * n_layers + l) * n_active;
            let ids = &experts[base..base + n_active];
            cache.request(l, ids, &mut slot_out);
            cache.wait();
        }
    }
    let dt = (now_ns() - t0) as f64 / 1e9;

    let hits = cache.stats.hits.load(std::sync::atomic::Ordering::Relaxed);
    let misses = cache
        .stats
        .misses
        .load(std::sync::atomic::Ordering::Relaxed);
    let (reads, bytes, short, errs) = cache.pool_stats();

    println!("MEASURED (real LRU + real pread against real bytes):");
    println!("  hit rate   {:>8.1}%", cache.stats.hit_rate() * 100.0);
    println!("  hits       {hits:>8}");
    println!("  misses     {misses:>8}");
    println!("  reads      {reads:>8}  ({short} short, {errs} errors)");
    println!("  read       {:>8.2} GB", bytes as f64 / 1e9);
    println!("  wall       {:>8.2} s", dt);
    println!("  throughput {:>8.2} GB/s", bytes as f64 / 1e9 / dt);
    println!(
        "  tokens/s   {:>8.1}  (I/O only, no compute)",
        n_tokens as f64 / dt
    );
    println!("  GB/token   {:>8.4}", bytes as f64 / 1e9 / n_tokens as f64);

    std::fs::remove_file(art).ok();
}
