//! Describe a model from its config alone, without the weights.
//!
//! Useful before downloading: says whether the compiler understands the
//! architecture and what it would cost to run.

use zeru_compile::Arch;

fn main() {
    let p = std::env::args()
        .nth(1)
        .expect("usage: describe <config.json>");
    let cfg = std::fs::read_to_string(&p).expect("read config");
    // No checkpoint, so q/k norm cannot be probed; assume absent and say so.
    let a = match Arch::from_config(&cfg, &|_| false) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("cannot compile: {e}");
            std::process::exit(1);
        }
    };
    println!("{} -- {} layers, d_model {}", a.name, a.n_layers, a.d_model);
    println!(
        "  attention {} heads / {} kv (head_dim {})",
        a.n_heads, a.n_kv_heads, a.head_dim
    );
    println!(
        "  MoE {}/{} experts, ffn {}",
        a.n_active, a.n_experts, a.ffn_dim
    );
    println!(
        "  quant {}-bit group {}, norm_topk_prob {}",
        a.bits, a.group_size, a.behaviour.norm_topk_prob
    );
    let b = a.expert_bytes_per_token();
    println!("\n  expert bytes/token {:.0} MB", b as f64 / 1e6);
    for (name, gbps) in [("M5 Metal", 130.0), ("A100 CUDA", 1607.0)] {
        println!(
            "    at {name} roofline ({gbps:.0} GB/s): {:.1} ms -> {:.0} tok/s ceiling",
            b as f64 / (gbps * 1e9) * 1e3,
            gbps * 1e9 / b as f64
        );
    }
    println!("\n  (q/k norm not probed: no checkpoint given)");
}
