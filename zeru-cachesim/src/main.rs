//! Expert cache simulator.
//!
//! Question: on a 16 GB machine with ~0.74 GB/s page-fault bandwidth
//! (measured on this M5), what expert cache hit rate is reachable, and does
//! it make streaming a bigger-than-memory MoE viable?

mod cache;
mod trace;

use cache::{simulate, Policy};
use trace::Trace;

/// Measured on this M5, 2026-12-06, cold cache, scattered 2.36 MB reads.
///
/// Two paths, same access pattern, very different results:
///   mmap page faults, 1 thread : 0.46 GB/s
///   mmap page faults, 8 threads: 1.80 GB/s
///   pread, 1 thread            : 4.91 GB/s
///   pread, 8 threads           : 7.63 GB/s   <- what we design for
///
/// Sequential whole-file read tops out at 6.7 GB/s, so threaded pread is
/// already at device bandwidth. The page-fault path is the bottleneck,
/// not the SSD.
const FAULT_BW_GBPS: f64 = 7.63;

/// Qwen3-30B-A3B-like.
const N_LAYERS: u32 = 48;
const N_EXPERTS: u32 = 128;
const N_ACTIVE: u32 = 8;
/// Expert size at Q4: ffn_dim 768, d_model 2048, 3 matrices (gate/up/down).
const EXPERT_BYTES: f64 = (768.0 * 2048.0 * 3.0) / 2.0; // 4-bit = 0.5 B/param

fn main() {
    let arg1 = std::env::args().nth(1);
    // If arg1 is a path to a real trace, use it. Otherwise treat as token count.
    if let Some(ref a) = arg1 {
        if a.ends_with(".bin") || std::path::Path::new(a).exists() {
            run_real_trace(a);
            return;
        }
    }
    let n_tokens: u32 = arg1.and_then(|s| s.parse().ok()).unwrap_or(2000);

    println!("Expert cache simulation");
    println!("  model: {N_LAYERS} layers, {N_ACTIVE}/{N_EXPERTS} experts");
    println!("  expert size: {:.2} MB (Q4)", EXPERT_BYTES / 1e6);
    println!("  measured fault bandwidth: {FAULT_BW_GBPS} GB/s");
    println!("  tokens simulated: {n_tokens}");
    println!();

    // Skew/locality are MODELED, not measured. Sweep them so we see how much
    // the conclusion depends on assumptions we cannot yet verify.
    for &(skew, locality, label) in &[
        (0.4, 0.15, "weak skew, weak locality  (pessimistic)"),
        (0.8, 0.30, "moderate skew + locality  (plausible)"),
        (1.2, 0.50, "strong skew + locality    (optimistic)"),
    ] {
        let tr = Trace::synth(
            N_LAYERS, N_EXPERTS, N_ACTIVE, n_tokens, skew, locality, 0xABCDEF,
        );
        println!("=== {label} ===");
        println!(
            "  top-25% of experts take {:.0}% of activations (layer 0)",
            tr.top_quartile_share(0) * 100.0
        );
        println!();
        println!(
            "  {:>6}  {:>22}  {:>8}  {:>10}  {:>9}",
            "slots", "policy", "hit rate", "GB/token", "tok/s"
        );
        println!(
            "  {:->6}  {:->22}  {:->8}  {:->10}  {:->9}",
            "", "", "", "", ""
        );

        for &slots in &[8u32, 16, 32, 48, 64] {
            let ram_gb = slots as f64 * N_LAYERS as f64 * EXPERT_BYTES / 1e9;
            for policy in [
                Policy::None,
                Policy::Lru,
                Policy::Lfu,
                Policy::PinnedLru { pinned: slots / 2 },
                Policy::Belady,
            ] {
                if policy == Policy::None && slots != 8 {
                    continue;
                }
                let st = simulate(&tr, policy, slots);
                let hr = st.hit_rate();
                // Misses fault one expert each.
                let miss_per_token = (st.misses as f64) / (tr.n_tokens as f64);
                let gb_per_token = miss_per_token * EXPERT_BYTES / 1e9;
                let toks = if gb_per_token > 0.0 {
                    FAULT_BW_GBPS / gb_per_token
                } else {
                    f64::INFINITY
                };

                let name = match policy {
                    Policy::None => "none (floor)".to_string(),
                    Policy::Lru => "LRU".to_string(),
                    Policy::Lfu => "LFU".to_string(),
                    Policy::PinnedLru { pinned } => format!("pinned({pinned})+LRU"),
                    Policy::Belady => "Belady (upper bound)".to_string(),
                };
                println!(
                    "  {:>6}  {:>22}  {:>7.1}%  {:>10.3}  {:>9.1}",
                    if policy == Policy::None {
                        "-".to_string()
                    } else {
                        format!("{slots}")
                    },
                    name,
                    hr * 100.0,
                    gb_per_token,
                    toks
                );
            }
            if slots == 8 || slots == 64 {
                println!("  {:>6}  (cache RAM: {:.2} GB)", "", ram_gb);
            }
            println!();
        }
    }

    println!("NOTE: skew and locality are modeled, not measured. The ranking");
    println!("of policies is robust; absolute hit rates depend on real routing");
    println!("behaviour and must be re-checked against a real trace.");
}

/// Run the simulation against a trace captured from a real model.
/// This replaces the synthetic assumptions with measured routing.
fn run_real_trace(path: &str) {
    let tr = match Trace::from_file(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("failed to load trace: {e}");
            std::process::exit(1);
        }
    };

    // Expert size must match the model the trace came from, or the tok/s
    // column is meaningless. Passed as argv[2]; defaults to Qwen3-30B-A3B.
    //   Qwen3-30B-A3B: ffn 768,  hidden 2048 -> 2.36 MB at 4-bit
    //   OLMoE-1B-7B:   ffn 1024, hidden 2048 -> 3.15 MB at 4-bit
    let (ffn, hidden) = match std::env::args().nth(2).as_deref() {
        Some("olmoe") => (1024.0, 2048.0),
        Some("qwen3") | None => (768.0, 2048.0),
        Some(other) => {
            // "ffn:hidden" e.g. "1408:2048"
            let mut it = other.split(':');
            match (
                it.next().and_then(|v| v.parse().ok()),
                it.next().and_then(|v| v.parse().ok()),
            ) {
                (Some(f), Some(h)) => (f, h),
                _ => {
                    eprintln!("bad model spec '{other}', use olmoe|qwen3|ffn:hidden");
                    std::process::exit(1);
                }
            }
        }
    };
    let expert_bytes = (ffn * hidden * 3.0) / 2.0;
    println!(
        "  expert size: {:.2} MB (ffn {ffn}, hidden {hidden}, 4-bit)",
        expert_bytes / 1e6
    );

    println!("REAL TRACE: {path}");
    println!(
        "  {} layers, {}/{} experts, {} tokens",
        tr.n_layers, tr.n_active, tr.n_experts, tr.n_tokens
    );
    println!();
    println!("  MEASURED routing properties:");
    println!(
        "    skew:     top-25% of experts take {:.1}% of activations",
        tr.measured_skew() * 100.0
    );
    println!(
        "    locality: {:.1}% of activations reuse an expert from the previous token",
        tr.measured_locality() * 100.0
    );
    println!();
    println!("  for comparison, the synthetic 'plausible' case assumed");
    println!("    skew 60%, locality 30%");
    println!();

    println!(
        "  {:>6}  {:>22}  {:>8}  {:>10}  {:>9}  {:>9}",
        "slots", "policy", "hit rate", "GB/token", "tok/s", "cache GB"
    );
    println!(
        "  {:->6}  {:->22}  {:->8}  {:->10}  {:->9}  {:->9}",
        "", "", "", "", "", ""
    );

    for &slots in &[8u32, 16, 24, 32, 48, 64] {
        let cache_gb = slots as f64 * tr.n_layers as f64 * expert_bytes / 1e9;
        for policy in [
            Policy::Lru,
            Policy::Lfu,
            Policy::PinnedLru { pinned: slots / 2 },
            Policy::Belady,
        ] {
            let st = simulate(&tr, policy, slots);
            let hr = st.hit_rate();
            let miss_per_token = st.misses as f64 / tr.n_tokens as f64;
            let gb_per_token = miss_per_token * expert_bytes / 1e9;
            let toks = if gb_per_token > 0.0 {
                FAULT_BW_GBPS / gb_per_token
            } else {
                f64::INFINITY
            };
            let name = match policy {
                Policy::None => "none".to_string(),
                Policy::Lru => "LRU".to_string(),
                Policy::Lfu => "LFU".to_string(),
                Policy::PinnedLru { pinned } => format!("pinned({pinned})+LRU"),
                Policy::Belady => "Belady (bound)".to_string(),
            };
            println!(
                "  {:>6}  {:>22}  {:>7.1}%  {:>10.3}  {:>9.1}  {:>9.2}",
                slots,
                name,
                hr * 100.0,
                gb_per_token,
                toks,
                cache_gb
            );
        }
        println!();
    }
}

#[cfg(test)]
mod tests;
