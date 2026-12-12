//! Hit rate of the real cache policies against a captured routing trace.
//!
//! `replay` measures the whole I/O path and so must build a backing file
//! the size of the model -- 36 GB for Qwen3, which does not fit beside the
//! artifact. This measures only the policy decision, which is what chooses
//! between LRU and LFU, and needs no bytes at all.
//!
//! It exercises the SAME `CacheSet` the runtime will use, so unlike the
//! simulator's own LRU/LFU models these numbers come from the shipping
//! implementation.
//!
//!   hitrate <trace.ztrc> [slots,slots,...]

use zeru_cache::policy::{CacheSet, Lookup, Policy};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: hitrate <trace.ztrc> [slots,slots,...]");
        std::process::exit(2);
    };
    let budgets: Vec<u16> = args
        .get(2)
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![8, 16, 24, 32, 48, 64]);

    let raw = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("read {path}: {e}");
        std::process::exit(1)
    });
    if raw.len() < 20 || &raw[0..4] != b"ZTRC" {
        eprintln!("{path}: not a ZTRC trace");
        std::process::exit(1);
    }
    let g = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as usize;
    let (n_layers, n_experts, n_active, n_tokens) = (g(4), g(8), g(12), g(16));
    let experts: Vec<u16> = (0..n_tokens * n_layers * n_active)
        .map(|i| u16::from_le_bytes([raw[20 + i * 2], raw[21 + i * 2]]))
        .collect();

    println!("{path}");
    println!("  {n_layers} layers, {n_active}/{n_experts} experts, {n_tokens} tokens");
    println!();
    println!(
        "  {:>6}  {:>8}  {:>8}  {:>7}  {:>12}",
        "slots", "LRU", "LFU", "gain", "evict/token"
    );
    println!(
        "  {:->6}  {:->8}  {:->8}  {:->7}  {:->12}",
        "", "", "", "", ""
    );

    for &slots in &budgets {
        if slots as usize > n_experts {
            continue;
        }
        let run = |p: Policy| -> (f64, f64) {
            let mut sets: Vec<CacheSet> = (0..n_layers)
                .map(|_| CacheSet::new(p, slots, n_experts as u16))
                .collect();
            let (mut hits, mut total, mut evictions) = (0u64, 0u64, 0u64);
            for t in 0..n_tokens {
                // `l` indexes both `sets` and a computed offset into
                // `experts`, so iterating `sets` directly would still
                // need the counter.
                #[allow(clippy::needless_range_loop)]
                for l in 0..n_layers {
                    let base = (t * n_layers + l) * n_active;
                    for &e in &experts[base..base + n_active] {
                        total += 1;
                        match sets[l].access(e) {
                            Lookup::Hit { slot } => {
                                hits += 1;
                                sets[l].pin(slot);
                            }
                            Lookup::Miss { slot, evicted } => {
                                sets[l].pin(slot);
                                if evicted.is_some() {
                                    evictions += 1;
                                }
                            }
                            Lookup::Full => {}
                        }
                    }
                    // One token's experts are live together; the next
                    // token may evict any of them.
                    sets[l].release();
                }
            }
            (
                hits as f64 / total as f64 * 100.0,
                evictions as f64 / n_tokens as f64,
            )
        };
        let (lru, _) = run(Policy::Lru);
        let (lfu, ev) = run(Policy::Lfu);
        println!(
            "  {slots:>6}  {lru:>7.1}%  {lfu:>7.1}%  {:>+6.1}  {ev:>12.1}",
            lfu - lru
        );
    }

    // Throughput the measured transfer rate implies. 26.70 GB/s pinned,
    // and a Qwen3 token reads n_active * n_layers experts.
    println!();
    let mb = if n_experts == 128 { 2.36 } else { 3.15 };
    let gb_token = mb * 1e6 * n_active as f64 * n_layers as f64 / 1e9;
    println!(
        "  a token reads {:.2} GB of experts; at 26.70 GB/s a full miss costs {:.0} ms",
        gb_token,
        gb_token / 26.70 * 1e3
    );
}
