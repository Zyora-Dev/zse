//! The Zeru compiler: checkpoint in, artifact out.
//!
//! Replaces what the engine currently hardcodes. `generate.rs` knows OLMoE
//! has 16 layers and 64 experts and where every tensor lives; the compiler
//! reads that from the checkpoint and writes it into an artifact both
//! backends can run.

pub mod arch;
pub mod emit;
pub mod quant;
pub mod store;
pub mod tokenizer;

pub use arch::{Arch, Behaviour};
pub use emit::Compiler;
pub use store::{Key, Resolved, Store};

/// Quantization settings as the compiler will read them.
///
/// Mirrors `Arch::from_config`'s defaults; the `debug_assert` on the miss
/// path is what keeps the two from drifting apart.
pub fn quant_from_config(cfg: &str) -> (usize, usize) {
    let num = |k: &str, d: usize| -> usize {
        cfg.find(&format!("\"{k}\""))
            .and_then(|i| {
                cfg[i + k.len() + 2..]
                    .find(':')
                    .map(|j| i + k.len() + 3 + j)
            })
            .map(|i| {
                cfg[i..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
            })
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    // ZERU_GROUP overrides, exactly as Arch::from_config does. Both
    // paths must agree: this one builds the cache-probe key, so a
    // disagreement means a group-32 request returns the group-64
    // artifact already in the store -- silently, because the file is
    // valid and the name says g64.
    let group = std::env::var("ZERU_GROUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| num("group_size", 64));
    (num("bits", 4), group)
}

/// `model_type` from config.json, which is what `Arch` names itself after.
pub fn arch_name_from_config(cfg: &str) -> String {
    cfg.find("\"model_type\"")
        .and_then(|i| cfg[i..].find(':').map(|j| i + j + 1))
        .and_then(|i| {
            let r = &cfg[i..];
            let a = r.find('"')? + 1;
            let b = r[a..].find('"')? + a;
            Some(r[a..b].to_string())
        })
        .unwrap_or_default()
}

#[doc(hidden)]
pub use self::{
    arch_name_from_config as arch_name_from_config_for_test,
    quant_from_config as quant_from_config_for_test,
};

#[cfg(test)]
mod tests;
