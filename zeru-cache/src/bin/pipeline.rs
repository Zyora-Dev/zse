//! Does overlapping I/O with compute actually help?
//!
//! Three modes, same trace, same cache, same bytes:
//!
//!   serial    request -> wait -> compute         (what replay.rs did)
//!   overlap   request -> compute -> wait         (use the router's window)
//!   spec      overlap + speculative prefetch of the previous token's set
//!
//! Compute is simulated by a fixed busy-wait, because the kernels do not
//! exist yet. That makes the ABSOLUTE times meaningless; the RATIO between
//! modes is the result.

use std::io::Write;
use zeru_cache::{sys::now_ns, ExpertCache, ExpertLocation};

fn busy_ns(ns: u64) {
    let end = now_ns() + ns;
    while now_ns() < end {
        std::hint::spin_loop();
    }
}

fn main() {
    // Which eviction policy to measure. LFU won on every real trace
    // captured so far; see the policy module header.
    let policy = std::env::var("ZERU_CACHE_POLICY")
        .ok()
        .and_then(|v| zeru_cache::policy::Policy::from_name(&v))
        .unwrap_or(zeru_cache::policy::Policy::Lfu);

    let a: Vec<String> = std::env::args().collect();
    let trace = a
        .get(1)
        .map(String::as_str)
        .unwrap_or("/Users/a/Projects/aries/trace-capture/trace-olmoe.bin");
    let slots: u16 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    // Per-layer compute time. Default 200us is a plausible order of
    // magnitude for one MoE layer's attention + expert matmuls on an M5.
    let compute_ns: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let expert_bytes: usize = 3_145_728;

    let raw = std::fs::read(trace).expect("trace");
    assert_eq!(&raw[0..4], b"ZTRC");
    let g = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as usize;
    let (nl, ne, na, nt_all) = (g(4), g(8), g(12), g(16));
    // Cap tokens so each mode runs in reasonable wall time.
    let nt = nt_all.min(300);

    let ids: Vec<u16> = (0..nt_all * nl * na)
        .map(|i| u16::from_le_bytes([raw[20 + i * 2], raw[21 + i * 2]]))
        .collect();
    let at = |t: usize, l: usize| -> &[u16] {
        let b = (t * nl + l) * na;
        &ids[b..b + na]
    };

    // Platform temp dir, not /tmp: this binary builds on Windows too.
    let art_path = std::env::temp_dir().join("zeru_pipeline_artifact.bin");
    let art = art_path.to_string_lossy();
    let art = art.as_ref();
    {
        let mut f = std::fs::File::create(art).unwrap();
        let block = vec![7u8; expert_bytes];
        for _ in 0..nl * ne {
            f.write_all(&block).unwrap();
        }
        f.sync_all().unwrap();
    }
    let locs: Vec<ExpertLocation> = (0..nl * ne)
        .map(|i| ExpertLocation {
            offset: (i * expert_bytes) as u64,
            len: expert_bytes as u32,
        })
        .collect();

    println!("trace {nl} layers, {na}/{ne} experts, {nt} tokens");
    println!(
        "cache {slots} slots/layer, simulated compute {}us/layer\n",
        compute_ns / 1000
    );

    let mut results = Vec::new();

    for mode in ["serial", "overlap", "spec"] {
        let mut c =
            ExpertCache::open(art, nl, ne, slots, expert_bytes, locs.clone(), 8, policy).unwrap();
        let mut out = Vec::with_capacity(na);
        let mut spec_already = 0usize;
        let mut spec_calls = 0usize;
        let t0 = now_ns();

        for t in 0..nt {
            for l in 0..nl {
                match mode {
                    "serial" => {
                        c.request(l, at(t, l), &mut out);
                        c.wait(); // block before computing
                        busy_ns(compute_ns);
                    }
                    "overlap" => {
                        c.request(l, at(t, l), &mut out);
                        busy_ns(compute_ns); // compute while reads fly
                        c.wait();
                    }
                    _ => {
                        c.request(l, at(t, l), &mut out);
                        // Speculation has nowhere useful to aim within a
                        // token: layer l+1 of token t-1 was processed one
                        // iteration ago and is still resident (measured
                        // 100% already-resident), so prefetching it is a
                        // no-op. Cross-layer routing is unpredictable
                        // (12.6% = chance).
                        //
                        // The only real target is the NEXT TOKEN's first
                        // layer, issued while the LAST layer computes.
                        // That is one prefetch per token, not per layer,
                        // so the ceiling is small by construction.
                        if l + 1 == nl && t > 0 {
                            let hit = c.prefetch(0, at(t - 1, 0));
                            spec_already += hit;
                            spec_calls += 1;
                        }
                        busy_ns(compute_ns);
                        c.wait();
                    }
                }
            }
        }
        let dt = (now_ns() - t0) as f64 / 1e9;
        let hr = c.stats.hit_rate() * 100.0;
        let (_, bytes, _, errs) = c.pool_stats();
        let spec = c
            .stats
            .speculative
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(errs, 0);
        println!(
            "{mode:>8}: {dt:>6.2}s  hit {hr:>5.1}%  read {:>6.2} GB  spec_reads {spec}",
            bytes as f64 / 1e9
        );
        if spec_calls > 0 {
            println!(
                "          {spec_calls} prefetch calls, {spec_already} of {} \
experts were already resident ({:.0}%)",
                spec_calls * na,
                spec_already as f64 / (spec_calls * na) as f64 * 100.0
            );
        }
        results.push((mode, dt));
    }

    let serial = results[0].1;
    println!("\nspeedup vs serial:");
    for (m, dt) in &results[1..] {
        println!(
            "  {m:>8}: {:.2}x  ({:.0} ms saved over {nt} tokens)",
            serial / dt,
            (serial - dt) * 1000.0
        );
    }
    std::fs::remove_file(art).ok();
}
