//! `zeruc` -- compile a checkpoint into a .zeru artifact.

use zeru_compile::{Arch, Compiler};
use zeru_format::safetensors::SafeTensors;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: zeruc <model-dir> <out.zeru> [max_seq]");
        std::process::exit(2);
    }
    let dir = &a[1];
    let out = &a[2];
    let max_seq: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(8192);

    let cfg = std::fs::read_to_string(format!("{dir}/config.json")).unwrap_or_else(|e| {
        eprintln!("config.json: {e}");
        std::process::exit(1)
    });
    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).unwrap_or_else(|e| {
        eprintln!("checkpoint: {e}");
        std::process::exit(1)
    });

    let arch = Arch::from_config(&cfg, &|name| st.info(name).is_some()).unwrap_or_else(|e| {
        eprintln!("architecture: {e}");
        std::process::exit(1)
    });

    println!(
        "model: {} ({} layers, d_model {}, {}/{} experts, vocab {})",
        arch.name, arch.n_layers, arch.d_model, arch.n_active, arch.n_experts, arch.vocab_size
    );
    println!(
        "  attention: {} heads / {} kv, head_dim {}{}",
        arch.n_heads,
        arch.n_kv_heads,
        arch.head_dim,
        if arch.behaviour.qk_norm {
            ", q/k norm"
        } else {
            ""
        }
    );
    println!("  quant: {}-bit, group {}", arch.bits, arch.group_size);
    println!("  norm_topk_prob: {}", arch.behaviour.norm_topk_prob);

    let t0 = std::time::Instant::now();
    let mut c = Compiler::new(&arch, &st);
    let ops = c.build().unwrap_or_else(|e| {
        eprintln!("build failed: {e}");
        std::process::exit(1)
    });

    println!(
        "\ntape: {} ops, tensor table: {} entries",
        ops.len(),
        c.tensors().len()
    );
    println!("weights: {:.2} GB", c.weights_len() as f64 / 1e9);

    let h = c.write(out, &ops, max_seq).unwrap_or_else(|e| {
        eprintln!("write failed: {e}");
        std::process::exit(1)
    });

    let sz = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    println!(
        "\nwrote {out}: {:.2} GB in {:.1}s",
        sz as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  sections: plan@{} tape@{} table@{} weights@{}",
        h.memory_plan.offset, h.tape.offset, h.tensor_table.offset, h.weights.offset
    );
}
