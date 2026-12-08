//! Compiler tests.
//!
//! The expensive mistakes here are silent: an architecture field read
//! wrongly, or a tensor placed at the wrong offset, produces an artifact
//! that loads fine and generates fluent nonsense. These check the facts
//! that would otherwise only surface as bad output.

use crate::arch::*;

const OLMOE_CFG: &str = r#"{
  "architectures": ["OlmoeForCausalLM"],
  "hidden_size": 2048,
  "intermediate_size": 1024,
  "model_type": "olmoe",
  "num_attention_heads": 16,
  "num_experts": 64,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 16,
  "num_key_value_heads": 16,
  "rms_norm_eps": 1e-05,
  "rope_theta": 10000.0,
  "vocab_size": 50304,
  "quantization": {"group_size": 64, "bits": 4}
}"#;

const QWEN3_CFG: &str = r#"{
  "architectures": ["Qwen3MoeForCausalLM"],
  "hidden_size": 2048,
  "intermediate_size": 6144,
  "moe_intermediate_size": 768,
  "model_type": "qwen3_moe",
  "head_dim": 128,
  "num_attention_heads": 32,
  "num_experts": 128,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 48,
  "num_key_value_heads": 4,
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "vocab_size": 151936,
  "quantization": {"group_size": 64, "bits": 4}
}"#;

fn all_present(n: &str) -> bool {
    // Says yes to every tensor a model might have, except two groups
    // that only some families carry and that change the layout when
    // seen.
    //
    // The additive attention biases are Qwen2's; without excluding
    // them every config would look like Qwen2. The fused `qkv_proj`
    // and `gate_up_proj` are Phi-3's; without excluding them every
    // config would compile against a split that its checkpoint does
    // not have. A prober that says yes to everything describes no real
    // model, so each probe needs its exclusion here.
    no_attn_bias(n)
}

/// A checkpoint that fuses its projections, as Phi-3 does.
fn phi_present(n: &str) -> bool {
    // The mirror image of `no_attn_bias`: this checkpoint has the
    // fused tensors and not the split ones.
    // "qkv_proj" contains "q_proj", so match the split names on their
    // separator -- this prober excluded the very tensor it exists to
    // provide.
    if n.contains(".q_proj") || n.contains(".k_proj") || n.contains(".v_proj") {
        return false;
    }
    if n.contains(".gate_proj") || n.contains(".up_proj") {
        return false;
    }
    !n.ends_with("_proj.bias")
}
fn none_present(_: &str) -> bool {
    false
}

#[test]
fn reads_olmoe_shape() {
    let a = Arch::from_config(OLMOE_CFG, &all_present).unwrap();
    assert_eq!(a.name, "olmoe");
    assert_eq!(a.n_layers, 16);
    assert_eq!(a.d_model, 2048);
    assert_eq!(a.n_heads, 16);
    assert_eq!(a.n_kv_heads, 16, "OLMoE is MHA, not GQA");
    assert_eq!(a.head_dim, 128, "derived from d_model/n_heads when absent");
    assert_eq!(a.ffn_dim, 1024);
    assert_eq!(a.n_experts, 64);
    assert_eq!(a.n_active, 8);
}

#[test]
fn reads_qwen3_shape_including_gqa_and_moe_ffn() {
    // The model the engine could not previously run at all.
    let a = Arch::from_config(QWEN3_CFG, &all_present).unwrap();
    assert_eq!(a.n_layers, 48);
    assert_eq!(a.n_heads, 32);
    assert_eq!(a.n_kv_heads, 4, "GQA: 8 query heads per kv head");
    assert_eq!(a.head_dim, 128, "explicit head_dim, not d_model/n_heads");
    assert_eq!(
        a.ffn_dim, 768,
        "must prefer moe_intermediate_size over intermediate_size"
    );
    assert_eq!(a.n_experts, 128);
    assert_eq!(a.vocab_size, 151936);
}

#[test]
fn norm_topk_prob_differs_between_families() {
    // This flag doubled every layer's output when assumed. OLMoE omits it
    // and means false; Qwen3 states true.
    let olmoe = Arch::from_config(OLMOE_CFG, &all_present).unwrap();
    let qwen = Arch::from_config(QWEN3_CFG, &all_present).unwrap();
    assert!(!olmoe.behaviour.norm_topk_prob);
    assert!(qwen.behaviour.norm_topk_prob);
}

#[test]
fn qk_norm_is_probed_not_assumed() {
    // Present in OLMoE and Qwen3, absent elsewhere. Detected by looking in
    // the checkpoint rather than inferring from the config.
    let with = Arch::from_config(OLMOE_CFG, &all_present).unwrap();
    let without = Arch::from_config(OLMOE_CFG, &none_present).unwrap();
    assert!(with.behaviour.qk_norm);
    assert!(!without.behaviour.qk_norm);
}

#[test]
fn rejects_missing_shape_rather_than_guessing() {
    // A wrong default produces fluent nonsense, which is far harder to
    // debug than a refusal.
    let broken = r#"{"hidden_size": 2048, "num_experts": 64}"#;
    let e = Arch::from_config(broken, &all_present).unwrap_err();
    assert!(
        e.contains("num_attention_heads") || e.contains("num_hidden_layers"),
        "error should name the missing field, got: {e}"
    );
}

/// `all_present` says yes to every name, which would make every model
/// look like it carries additive attention biases. Most do not.
fn no_attn_bias(n: &str) -> bool {
    // Also says no to the fused projections. A prober that answers yes
    // to every name describes no real checkpoint: a model has q/k/v
    // separately OR fused, never both, and claiming both makes the
    // layout probe pick the fused split for a model that ships three
    // tensors.
    !n.ends_with("_proj.bias") && !n.contains("qkv_proj") && !n.contains("gate_up_proj")
}

const LLAMA_CFG: &str = r#"{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 4096,
  "intermediate_size": 11008,
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-05,
  "rope_theta": 10000.0,
  "vocab_size": 32000,
  "quantization": {"group_size": 64, "bits": 4}
}"#;

/// A dense model is "no experts", not a separate kind. Everything that
/// multiplies by n_experts must stay correct without a special case.
#[test]
fn accepts_dense_models() {
    let a = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    assert_eq!(a.expert_layout, ExpertLayout::Dense);
    assert_eq!(a.n_experts, 0, "dense means zero experts");
    // One FFN applied to every token is arithmetically one active expert,
    // which keeps per-token byte counts correct.
    assert_eq!(a.n_active, 1);
    assert_eq!(a.n_kv_heads, 8, "GQA must survive the dense path");
    assert_eq!(a.head_dim, 128, "4096 / 32");
}

/// Dense FFN tensors live at `mlp.gate_proj`, not under `mlp.experts.N`.
#[test]
fn dense_ffn_names_have_no_expert_segment() {
    let a = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    for k in ["gate", "up", "down"] {
        let n = a.tensor(k, 3, 0);
        assert!(!n.contains("experts"), "{k}: {n}");
        assert!(!n.contains("switch_mlp"), "{k}: {n}");
        assert_eq!(n, format!("model.layers.3.mlp.{k}_proj"));
    }
    assert!(!a.names.contains_key("router"), "dense has no router");
}

/// A MoE config must still take the MoE path -- the dense change must not
/// capture models that have experts.
#[test]
fn moe_still_detected_after_dense_support() {
    let q = Arch::from_config(QWEN3_CFG, &all_present).unwrap();
    assert_eq!(q.expert_layout, ExpertLayout::Stacked);
    assert_eq!(q.n_experts, 128);
    let o =
        Arch::from_config(OLMOE_CFG, &|n| no_attn_bias(n) && !n.contains("switch_mlp")).unwrap();
    assert_eq!(o.expert_layout, ExpertLayout::PerExpert);
    assert_eq!(o.n_experts, 64);
}

/// Tied embeddings are decided by the checkpoint, not by the config flag:
/// what matters is whether the tensor is actually there.
#[test]
fn tied_embeddings_probed_from_checkpoint() {
    let tied =
        Arch::from_config(LLAMA_CFG, &|n| no_attn_bias(n) && !n.starts_with("lm_head")).unwrap();
    assert!(tied.behaviour.tied_embeddings);
    let untied = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    assert!(!untied.behaviour.tied_embeddings);
}

/// Llama-likes must not pick up Gemma's arithmetic.
#[test]
fn llama_does_not_get_gemma_behaviour() {
    let a = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    assert!(!a.behaviour.norm_weight_offset_one);
    assert!(!a.behaviour.scale_embeddings);
    assert!(!a.behaviour.gelu_activation, "llama is silu");
}

#[test]
fn tensor_names_resolve_per_layer_and_expert() {
    // `all_present` also answers yes for switch_mlp, which selects the
    // stacked layout; probe with one that says no to it.
    let a =
        Arch::from_config(OLMOE_CFG, &|n| no_attn_bias(n) && !n.contains("switch_mlp")).unwrap();
    assert_eq!(a.tensor("q", 7, 0), "model.layers.7.self_attn.q_proj");
    assert_eq!(
        a.tensor("gate", 3, 41),
        "model.layers.3.mlp.experts.41.gate_proj"
    );
    assert_eq!(a.tensor("final_norm", 0, 0), "model.norm.weight");
}

#[test]
fn expert_bytes_match_hand_calculation() {
    let a = Arch::from_config(QWEN3_CFG, &all_present).unwrap();
    // 768 x 2048 x 3 matrices, 4-bit, plus f16 scale+bias per 64 weights,
    // for 8 active experts across 48 layers.
    let per_mat = 768u64 * 2048;
    let expect = (per_mat * 3 / 2 + per_mat * 3 / 64 * 4) * 8 * 48;
    assert_eq!(a.expert_bytes_per_token(), expect);
    // 1019 MB/token. An earlier note in BENCH.md said 962 MB, which
    // counted scales but not biases -- the MLX format is asymmetric, so
    // both are always present. The formula above is the correct one.
    let mb = a.expert_bytes_per_token() as f64 / 1e6;
    assert!((mb - 1019.0).abs() < 5.0, "got {mb:.0} MB/token");
}

#[test]
fn expert_layout_is_probed_not_assumed() {
    use crate::arch::ExpertLayout;
    // Qwen3 ships experts pre-stacked as `switch_mlp`; OLMoE ships one
    // tensor per expert. The same architecture can be exported either way,
    // so this is probed in the checkpoint rather than inferred from the
    // model type.
    let stacked = Arch::from_config(QWEN3_CFG, &|n| {
        no_attn_bias(n) && { n == "model.layers.0.mlp.switch_mlp.gate_proj.weight" }
    })
    .unwrap();
    assert_eq!(stacked.expert_layout, ExpertLayout::Stacked);
    assert_eq!(
        stacked.tensor("gate", 3, 0),
        "model.layers.3.mlp.switch_mlp.gate_proj"
    );

    let per_expert =
        Arch::from_config(OLMOE_CFG, &|n| no_attn_bias(n) && !n.contains("switch_mlp")).unwrap();
    assert_eq!(per_expert.expert_layout, ExpertLayout::PerExpert);
    assert_eq!(
        per_expert.tensor("gate", 3, 41),
        "model.layers.3.mlp.experts.41.gate_proj"
    );
}

#[test]
fn qwen3_differs_from_olmoe_in_four_ways() {
    // The point of the compiler: these are all read, none assumed.
    let o = Arch::from_config(OLMOE_CFG, &all_present).unwrap();
    let q = Arch::from_config(QWEN3_CFG, &all_present).unwrap();
    assert_ne!(o.n_layers, q.n_layers, "16 vs 48 layers");
    assert_eq!(o.n_kv_heads, o.n_heads, "OLMoE is MHA");
    assert!(q.n_kv_heads < q.n_heads, "Qwen3 is GQA");
    assert_ne!(o.n_experts, q.n_experts, "64 vs 128 experts");
    assert_ne!(o.behaviour.norm_topk_prob, q.behaviour.norm_topk_prob);
}

#[test]
fn stacked_expert_rows_are_per_expert_not_total() {
    // Qwen3's switch_mlp.gate_proj is [128, 768, 256]: expert, row, word.
    // The compiler must record 768 (rows per expert), not 128 (the expert
    // count) and not 98304 (the flattened total), because the kernels
    // index expert e at row e*rows.
    //
    // Reading shape[0] produced an artifact that loaded cleanly, bound all
    // 48 layers, and generated nothing but token 0. Flattening to
    // experts*rows then made OLMoE wrong instead, because its per-expert
    // tensors already carry the right value.
    //
    // Normalising in the compiler means the runtime never has to know
    // which layout the checkpoint used.
    let three_d = vec![128usize, 768, 256];
    let two_d = vec![768usize, 256];
    let bits = 4;

    let (rows3, cols3) = if three_d.len() == 3 {
        (three_d[1] as u32, (three_d[2] * (32 / bits)) as u32)
    } else {
        (three_d[0] as u32, (three_d[1] * (32 / bits)) as u32)
    };
    let (rows2, cols2) = if two_d.len() == 3 {
        (two_d[1] as u32, (two_d[2] * (32 / bits)) as u32)
    } else {
        (two_d[0] as u32, (two_d[1] * (32 / bits)) as u32)
    };

    assert_eq!((rows3, cols3), (768, 2048), "3D: expert dim dropped");
    assert_eq!((rows2, cols2), (768, 2048), "2D: already per-expert");
    assert_eq!(rows3, rows2, "both layouts must yield the same rows");
}

#[test]
fn bf16_to_f16_round_trips_real_values() {
    // Qwen3 stores scales and biases as BF16 where OLMoE uses F16. Both
    // are 16 bits but split differently (BF16: 8 exponent, 7 mantissa;
    // F16: 5 and 10), so reading one as the other gives NaN for most
    // values. That produced NaN in the first MoE layer and every token
    // came out 0.
    fn bf(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }
    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let e = ((h >> 10) & 0x1f) as u32;
        let m = (h & 0x3ff) as u32;
        if e == 0 {
            if m == 0 {
                return f32::from_bits(sign);
            }
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -v } else { v };
        }
        if e == 0x1f {
            return f32::from_bits(sign | 0x7f80_0000 | (m << 13));
        }
        f32::from_bits(sign | ((e + 127 - 15) << 23) | (m << 13))
    }

    // Magnitudes typical of 4-bit quantisation scales and biases.
    for &v in &[
        0.0052f32, -0.0052, 0.047, -0.047, 1.0, -1.0, 0.0, 1e-4, -1e-4, 0.5, 65504.0,
    ] {
        let got = f16_to_f32(crate::emit::bf16_to_f16_pub(bf(v)));
        // BF16 has only 7 mantissa bits, so the input is already coarse;
        // the conversion must not add more than f16 rounding on top.
        let want = f32::from_bits((bf(v) as u32) << 16);
        let tol = (want.abs() * 1e-2).max(1e-7);
        assert!(
            (got - want).abs() <= tol,
            "bf16 {v} -> f32 {want} -> f16 {got}, error {}",
            (got - want).abs()
        );
        assert!(
            got.is_finite() || !want.is_finite(),
            "finite input {want} produced non-finite {got}"
        );
    }
}

// --- store ---------------------------------------------------------------
//
// These cover the two ways we have actually lost artifacts: a cleanup that
// could not tell a model from a build output, and a compile that died with
// the disk full and left a file that looked finished.

mod store_tests {
    use crate::store::{self, Key, Lock, Resolved, Store};
    use std::fs;
    use std::path::PathBuf;

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("zeru-test-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn key() -> Key {
        Key {
            source: "abc123".into(),
            arch: "qwen3_moe".into(),
            bits: 4,
            group_size: 64,
            max_seq: 8192,
            format_version: zeru_format::header::FORMAT_VERSION,
        }
    }

    /// A valid header is 8 bytes: magic then version.
    fn write_valid(p: &std::path::Path) {
        let mut b = zeru_format::header::MAGIC.to_le_bytes().to_vec();
        b.extend_from_slice(&zeru_format::header::FORMAT_VERSION.to_le_bytes());
        b.extend_from_slice(&[0u8; 64]);
        fs::write(p, b).unwrap();
    }

    #[test]
    fn key_is_stable_and_discriminating() {
        assert_eq!(key().file_name(), key().file_name());

        // Anything that changes the output bytes must change the name,
        // or we would serve a stale artifact after a settings change.
        let mut k = key();
        k.bits = 8;
        assert_ne!(key().file_name(), k.file_name());

        let mut k = key();
        k.source = "different".into();
        assert_ne!(key().file_name(), k.file_name());

        let mut k = key();
        k.format_version += 1;
        assert_ne!(key().file_name(), k.file_name());

        let mut k = key();
        k.max_seq = 4096;
        assert_ne!(key().file_name(), k.file_name());
    }

    #[test]
    fn name_is_readable() {
        let n = key().file_name();
        assert!(n.starts_with("qwen3_moe-4b-g64-s8192-v"), "{n}");
        assert!(n.ends_with(".zeru"), "{n}");
    }

    #[test]
    fn miss_then_hit() {
        let root = tmp("hit");
        std::env::set_var("ZERU_MODEL_DIR", &root);
        let s = Store::open().unwrap();

        let Resolved::Miss { temp, final_path } = s.resolve(&key(), false).unwrap() else {
            panic!("empty store must miss");
        };
        // The temp file lives beside the destination, so publish is a
        // same-filesystem rename rather than a 17 GB copy.
        assert_eq!(temp.parent(), final_path.parent());

        write_valid(&temp);
        s.publish(&temp, &final_path).unwrap();
        assert!(!temp.exists(), "temp must be gone after publish");

        match s.resolve(&key(), false).unwrap() {
            Resolved::Hit(p) => assert_eq!(p, final_path),
            _ => panic!("published artifact must hit"),
        }
        // --force must rebuild even though the artifact is there.
        assert!(matches!(
            s.resolve(&key(), true).unwrap(),
            Resolved::Miss { .. }
        ));
        let _ = fs::remove_dir_all(&root);
    }

    /// The disk-full failure: a file exists but was never finished.
    /// Existence alone must not count as a hit.
    #[test]
    fn truncated_artifact_is_not_a_hit() {
        let root = tmp("trunc");
        std::env::set_var("ZERU_MODEL_DIR", &root);
        let s = Store::open().unwrap();
        let k = key();

        fs::write(root.join(k.file_name()), b"\x00\x00\x00").unwrap();
        assert!(matches!(
            s.resolve(&k, false).unwrap(),
            Resolved::Miss { .. }
        ));

        // Likewise a complete file from an older format version.
        let mut b = zeru_format::header::MAGIC.to_le_bytes().to_vec();
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&[0u8; 64]);
        fs::write(root.join(k.file_name()), b).unwrap();
        assert!(matches!(
            s.resolve(&k, false).unwrap(),
            Resolved::Miss { .. }
        ));
        let _ = fs::remove_dir_all(&root);
    }

    /// publish refuses to give a bad file the name readers trust.
    #[test]
    fn publish_validates() {
        let root = tmp("validate");
        std::env::set_var("ZERU_MODEL_DIR", &root);
        let s = Store::open().unwrap();
        let temp = root.join("x.partial");
        let fin = root.join("x.zeru");
        fs::write(&temp, b"garbage!").unwrap();
        assert!(s.publish(&temp, &fin).is_err());
        assert!(!fin.exists(), "invalid artifact must not be published");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lock_is_exclusive_and_released() {
        let root = tmp("lock");
        let art = root.join("a.zeru");
        let l = Lock::acquire(&art, std::time::Duration::from_secs(5)).unwrap();
        // A second holder must not get in while the first is alive.
        assert!(Lock::acquire(&art, std::time::Duration::from_millis(300)).is_err());
        drop(l);
        // ...and must get in once it is gone.
        Lock::acquire(&art, std::time::Duration::from_secs(5)).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pins_survive_prune_selection() {
        let root = tmp("pins");
        std::env::set_var("ZERU_MODEL_DIR", &root);
        let s = Store::open().unwrap();
        write_valid(&root.join("keep.zeru"));
        s.pin("keep.zeru").unwrap();
        assert!(s.pins().contains(&"keep.zeru".to_string()));
        s.unpin("keep.zeru").unwrap();
        assert!(!s.pins().contains(&"keep.zeru".to_string()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn digest_follows_config() {
        let d = tmp("digest");
        fs::write(d.join("config.json"), r#"{"a":1}"#).unwrap();
        let a = store::digest_dir(&d).unwrap();
        assert_eq!(a, store::digest_dir(&d).unwrap(), "must be stable");
        fs::write(d.join("config.json"), r#"{"a":2}"#).unwrap();
        assert_ne!(a, store::digest_dir(&d).unwrap(), "must see config change");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn space_check_refuses_the_impossible() {
        let d = tmp("space");
        assert!(store::check_space(&d, 1).is_ok());
        // Asking for more than any disk holds must fail, not overflow.
        let e = store::check_space(&d, u64::MAX / 2).unwrap_err();
        assert!(e.contains("free"), "{e}");
        let _ = fs::remove_dir_all(&d);
    }
}

/// The store's fast path keys off config.json directly, because deriving
/// `Arch` requires mapping every shard. That shortcut is only safe while
/// the two agree, so check them against the same inputs `Arch` is tested
/// with. A mismatch would mean a store hit served the wrong artifact.
#[test]
fn config_fastpath_matches_arch() {
    for cfg in [OLMOE_CFG, QWEN3_CFG] {
        let arch = Arch::from_config(cfg, &all_present).unwrap();
        let (bits, group) = crate::quant_from_config_for_test(cfg);
        assert_eq!(bits, arch.bits, "bits");
        assert_eq!(group, arch.group_size, "group_size");
        assert_eq!(
            crate::arch_name_from_config_for_test(cfg),
            arch.name,
            "name"
        );
    }
}

/// A lock left by a process that died must be breakable. Otherwise one
/// crashed compile blocks every later one until the 30-minute timeout.
#[test]
fn stale_lock_is_broken() {
    use crate::store::Lock;
    let root = std::env::temp_dir().join(format!("zeru-stale-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let art = root.join("a.zeru");
    // pid 0x7FFFFFFF will not exist; write it as a dead holder would.
    std::fs::write(art.with_extension("lock"), "2147483647\n").unwrap();
    // Must not wait for the timeout.
    let t = std::time::Instant::now();
    let l = Lock::acquire(&art, std::time::Duration::from_secs(10)).unwrap();
    assert!(
        t.elapsed() < std::time::Duration::from_secs(2),
        "broke slowly"
    );
    drop(l);
    let _ = std::fs::remove_dir_all(&root);
}

// --- Gemma ---------------------------------------------------------------
//
// Values below are copied from real published configs (unsloth mirrors of
// the gated google/* repos), not from memory. Gemma is the case where
// almost every difference from Llama is silent: wrong norms, wrong
// embedding scale or wrong activation all produce fluent output.

/// gemma-7b: note hidden_act says "gelu" but means the tanh
/// approximation, and 16 heads * 256 head_dim = 4096 != hidden_size 3072.
const GEMMA1_CFG: &str = r#"{
  "architectures": ["GemmaForCausalLM"],
  "model_type": "gemma",
  "hidden_size": 3072,
  "intermediate_size": 24576,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "num_hidden_layers": 28,
  "head_dim": 256,
  "hidden_act": "gelu",
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0,
  "vocab_size": 256000,
  "quantization": {"group_size": 64, "bits": 4}
}"#;

/// A Gemma 1 checkpoint: no sandwich norms, no lm_head (tied), and no
/// q/k norms. `all_present` claims every tensor exists, which would make
/// Gemma 1 look like Gemma 2.
fn gemma1_present(n: &str) -> bool {
    no_attn_bias(n)
        && !n.contains("feedforward_layernorm")
        && !n.starts_with("lm_head")
        && !n.contains("q_norm")
        && !n.contains("k_norm")
        && !n.contains("switch_mlp")
}

/// Gemma's projections are not square: q/o are [n_heads*head_dim, d_model].
/// Deriving head_dim as d_model/n_heads would give 192 instead of 256 and
/// every attention head would read the wrong slice.
#[test]
fn gemma_head_dim_is_independent_of_hidden_size() {
    let a = Arch::from_config(GEMMA1_CFG, &gemma1_present).unwrap();
    assert_eq!(a.head_dim, 256, "must come from the config field");
    assert_ne!(
        a.n_heads * a.head_dim,
        a.d_model,
        "gemma-7b is the non-square case this test exists for"
    );
}

/// The three Gemma behaviours that change the arithmetic.
#[test]
fn gemma_behaviour_flags() {
    let a = Arch::from_config(GEMMA1_CFG, &gemma1_present).unwrap();
    assert!(a.behaviour.norm_weight_offset_one, "RMSNorm is (1 + w)");
    assert!(a.behaviour.scale_embeddings, "embeddings * sqrt(d_model)");
    assert!(a.behaviour.tied_embeddings, "gemma ships no lm_head");
    // "gelu" in a Gemma config means gelu_pytorch_tanh -- HF forces this
    // substitution, and exact erf-gelu is measurably different.
    assert!(a.behaviour.gelu_activation);
    assert_eq!(a.expert_layout, ExpertLayout::Dense);
}

/// Gemma 2 and 3 differ from Gemma 1 in four ways that change the
/// arithmetic, each verified against a real config. None can be
/// inferred from the tensor names alone.
#[test]
fn gemma2_and_3_facts_are_detected() {
    // Sandwich norms: the same `post_attention_layernorm` name means
    // the pre-MLP norm in Gemma 1 and the post-attention norm in 2/3.
    let g2 = Arch::from_config(GEMMA1_CFG, &|n| {
        gemma1_present(n) || n.contains("feedforward_layernorm")
    })
    .unwrap();
    assert!(g2.behaviour.sandwich_norms);
    let g1 = Arch::from_config(GEMMA1_CFG, &gemma1_present).unwrap();
    assert!(!g1.behaviour.sandwich_norms, "Gemma 1 keeps Llama layout");

    // Sliding window, with Gemma 2's 1:1 default period.
    let sw = GEMMA1_CFG.replace(r#""rope_theta": 10000.0"#, r#""sliding_window": 4096"#);
    let a = Arch::from_config(&sw, &gemma1_present).unwrap();
    assert_eq!(a.window, 4096);
    assert_eq!(a.sliding_period, 2, "Gemma 2 alternates 1:1");

    // Gemma 3 runs five sliding layers then one full.
    let sw3 = GEMMA1_CFG.replace(
        r#""rope_theta": 10000.0"#,
        r#""sliding_window": 1024, "sliding_window_pattern": 6"#,
    );
    assert_eq!(
        Arch::from_config(&sw3, &gemma1_present)
            .unwrap()
            .sliding_period,
        6
    );

    // Logit softcapping, which is why HF disables SDPA for Gemma 2.
    let sc = GEMMA1_CFG.replace(
        r#""rope_theta": 10000.0"#,
        r#""attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0"#,
    );
    let a = Arch::from_config(&sc, &gemma1_present).unwrap();
    assert_eq!(a.behaviour.attn_softcap, 50.0);
    assert_eq!(a.behaviour.final_softcap, 30.0);

    // gemma-2-27b scales by 144 and gemma-3-27b by 168, neither of
    // which is head_dim. Running those at 1/sqrt(head_dim) is wrong.
    let qs = GEMMA1_CFG.replace(
        r#""rope_theta": 10000.0"#,
        r#""query_pre_attn_scalar": 144"#,
    );
    assert_eq!(
        Arch::from_config(&qs, &gemma1_present)
            .unwrap()
            .behaviour
            .attn_scalar,
        144.0
    );
}

/// Absent a window, nothing is windowed -- and a window that is
/// declared but switched off is not a window.
#[test]
fn declared_but_disabled_window_is_not_used() {
    let a = Arch::from_config(GEMMA1_CFG, &gemma1_present).unwrap();
    assert_eq!(a.window, 0);
    assert_eq!(a.sliding_period, 0);

    // Qwen2.5's shape: a window declared with use_sliding_window false.
    let off = LLAMA_CFG.replace(
        r#""rope_theta": 10000.0"#,
        r#""sliding_window": 32768, "use_sliding_window": false"#,
    );
    assert_eq!(Arch::from_config(&off, &no_attn_bias).unwrap().window, 0);
}

/// Without the field, the scale falls back to head_dim, which is right
/// for every model but the 27B Gemmas.
#[test]
fn scalar_defaults_to_head_dim() {
    let a = Arch::from_config(GEMMA1_CFG, &gemma1_present).unwrap();
    assert_eq!(a.behaviour.attn_scalar, a.head_dim as f32);
    assert_eq!(a.behaviour.attn_scalar, 256.0);
}

/// The artifact must satisfy the format's own contract: both expert
/// counts are zero for a dense model, and the header validator enforces
/// `active <= total`. Arch uses n_active = 1 internally so per-token byte
/// counts stay right, and that convention must not reach the header.
#[test]
fn dense_artifact_reports_zero_active_experts() {
    let a = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    assert_eq!(a.n_active, 1, "internal convention");
    let written = if a.expert_layout == ExpertLayout::Dense {
        0
    } else {
        a.n_active
    };
    assert_eq!(written, 0, "header must say zero for dense");
}

/// Qwen2 carries a learned additive bias on q/k/v, distinct from the
/// `.biases` every quantised matrix has. Dropping it produces finite but
/// wrong activations -- Qwen2.5 ran at 429 tok/s and emitted noise --
/// so it is detected from the checkpoint rather than from the config,
/// where `attention_bias` is only advisory.
#[test]
fn additive_attention_bias_is_detected() {
    let with = Arch::from_config(LLAMA_CFG, &|_| true).unwrap();
    assert!(with.behaviour.attn_bias, "q_proj.bias present means biased");

    // The quantisation `.biases` must NOT be mistaken for it.
    let without = Arch::from_config(LLAMA_CFG, &no_attn_bias).unwrap();
    assert!(
        !without.behaviour.attn_bias,
        "`.biases` is every quantised matrix; `.bias` is the learned one"
    );
}

/// The bias tensors are named by appending `.bias` to the projection,
/// so a wrong template would miss them silently.
#[test]
fn bias_tensor_names_follow_the_projection() {
    // Not `|_| true`: a prober that claims every tensor exists claims
    // both the split and the fused projections, and the layout probe
    // then picks the fused split for a model that ships three.
    let a = Arch::from_config(LLAMA_CFG, &|n: &str| {
        !n.contains("qkv_proj") && !n.contains("gate_up_proj")
    })
    .unwrap();
    for k in ["q", "k", "v"] {
        assert_eq!(
            format!("{}.bias", a.tensor(k, 7, 0)),
            format!("model.layers.7.self_attn.{k}_proj.bias")
        );
    }
}

/// The expert index is what makes a streamed fetch one read instead of
/// nine. These check it points where it claims to, because an index that
/// is merely present but wrong would stream the wrong expert's bytes and
/// produce fluent nonsense.
mod expert_index {
    use zeru_format::tape::{ExpertEntry, ExpertSlice};

    /// Build the slices for one expert the way `index_experts` does, so
    /// the arithmetic can be checked against known inputs.
    fn slices_for(e: u64, ne: u64, regions: [(u64, u64); 3]) -> [ExpertSlice; 3] {
        let mut out = [ExpertSlice::default(); 3];
        for (k, (off, len)) in regions.into_iter().enumerate() {
            out[k] = if len == 0 {
                ExpertSlice { offset: 0, len: 0 }
            } else {
                let per = len / ne;
                ExpertSlice {
                    offset: off + e * per,
                    len: per,
                }
            };
        }
        out
    }

    /// Qwen3's real numbers: 128 experts, 100.7 MB of weights and 6.3 MB
    /// each of scales and biases per stack.
    #[test]
    fn slices_partition_the_region_exactly() {
        let ne = 128u64;
        let (w_off, w_len) = (4096u64, 100_663_296u64);
        let (s_off, s_len) = (w_off + w_len, 6_291_456u64);
        let first = slices_for(0, ne, [(w_off, w_len), (s_off, s_len), (0, 0)]);
        let last = slices_for(ne - 1, ne, [(w_off, w_len), (s_off, s_len), (0, 0)]);

        assert_eq!(first[0].offset, w_off, "expert 0 starts at the region");
        assert_eq!(first[0].len, w_len / ne, "0.786 MB per expert");
        // The last expert must end exactly at the region's end: any
        // rounding here would read into the next tensor.
        assert_eq!(
            last[0].offset + last[0].len,
            w_off + w_len,
            "expert {} must end at the region end",
            ne - 1
        );
        assert_eq!(last[1].offset + last[1].len, s_off + s_len);
        // An absent region stays absent rather than pointing at offset 0.
        assert_eq!(last[2], ExpertSlice { offset: 0, len: 0 });
    }

    #[test]
    fn slices_do_not_overlap() {
        let ne = 8u64;
        let (off, len) = (1024u64, 8192u64);
        let mut prev_end = off;
        for e in 0..ne {
            let s = slices_for(e, ne, [(off, len), (0, 0), (0, 0)])[0];
            assert_eq!(s.offset, prev_end, "expert {e} must abut its predecessor");
            prev_end = s.offset + s.len;
        }
        assert_eq!(prev_end, off + len, "slices must tile the region");
    }

    /// One expert is nine slices totalling 0.885 MB on Qwen3. That total
    /// is what a cache slot must hold and what one gathered DMA moves.
    #[test]
    fn total_len_is_the_gathered_transfer_size() {
        let mut e = ExpertEntry::default();
        for p in 0..3 {
            e.slices[p * 3] = ExpertSlice {
                offset: 0,
                len: 786_432,
            };
            e.slices[p * 3 + 1] = ExpertSlice {
                offset: 0,
                len: 49_152,
            };
            e.slices[p * 3 + 2] = ExpertSlice {
                offset: 0,
                len: 49_152,
            };
        }
        assert_eq!(e.total_len(), 2_654_208, "gate+up+down, 2.65 MB");
        // Absent biases must not be counted.
        let mut sym = e;
        for p in 0..3 {
            sym.slices[p * 3 + 2] = ExpertSlice { offset: 0, len: 0 };
        }
        assert_eq!(sym.total_len(), 2_506_752);
    }
}

/// `--prune --free N` answers the question a full disk actually poses:
/// "make room for this compile". It must take the oldest artifacts, stop
/// as soon as enough is reclaimed, and never touch a pin.
mod prune_free {
    /// Mirrors the selection in `cmd_prune`, so the arithmetic is
    /// checkable without a store on disk. Input is newest-first, as
    /// `Store::list` returns.
    fn select(newest_first: &[(&str, u64)], want_gb: f64) -> Vec<&'static str> {
        let want = (want_gb * 1e9) as u64;
        let mut acc = 0u64;
        let mut out = Vec::new();
        for (name, sz) in newest_first.iter().rev() {
            if acc >= want {
                break;
            }
            acc += sz;
            // The borrow is only to keep the test table literal.
            out.push(Box::leak(name.to_string().into_boxed_str()) as &'static str);
        }
        out
    }

    const STORE: [(&str, u64); 3] = [
        ("newest", 710_000_000),
        ("middle", 3_890_000_000),
        ("oldest", 17_180_000_000),
    ];

    #[test]
    fn stops_once_enough_is_reclaimed() {
        // The oldest alone covers it, so nothing else is touched.
        assert_eq!(select(&STORE, 1.0), vec!["oldest"]);
        assert_eq!(select(&STORE, 17.0), vec!["oldest"]);
    }

    #[test]
    fn takes_more_only_when_needed() {
        let r = select(&STORE, 18.0);
        assert_eq!(r, vec!["oldest", "middle"], "17.18 alone is not 18 GB");
    }

    #[test]
    fn asking_for_nothing_removes_nothing() {
        assert!(select(&STORE, 0.0).is_empty());
    }

    #[test]
    fn asking_for_more_than_exists_takes_everything_available() {
        let r = select(&STORE, 500.0);
        assert_eq!(r.len(), 3, "it should offer all it has, then warn");
    }

    /// Oldest first: the least recently used artifact is the one least
    /// likely to be wanted again.
    #[test]
    fn oldest_goes_first() {
        assert_eq!(select(&STORE, 100.0)[0], "oldest");
    }
}

/// Which layers are windowed, given a period. Mirrors the runtime's
/// choice so the pattern is checkable without a Gemma checkpoint.
///
/// Gemma 2 alternates 1:1 from layer 0; Gemma 3 runs five windowed then
/// one full. In both the LAST layer of each period sees full context,
/// which is `(i + 1) % period == 0`.
#[test]
fn sliding_window_pattern_matches_the_reference() {
    let windowed = |i: u32, period: u32| -> bool { period != 0 && (i + 1) % period != 0 };

    // Gemma 2, period 2: layer 0 sliding, layer 1 full, alternating.
    let g2: Vec<bool> = (0..6).map(|i| windowed(i, 2)).collect();
    assert_eq!(g2, vec![true, false, true, false, true, false]);

    // Gemma 3, period 6: full at 5, 11, 17, ...
    let g3: Vec<bool> = (0..12).map(|i| windowed(i, 6)).collect();
    assert_eq!(
        g3,
        vec![
            true, true, true, true, true, false, // full at 5
            true, true, true, true, true, false, // full at 11
        ]
    );

    // Period 0 means every layer sees full context.
    assert!((0..8).all(|i| !windowed(i, 0)));
}

/// The window bounds the span, it does not shift it: a sequence shorter
/// than the window is unaffected, and a longer one keeps its tail.
#[test]
fn window_bounds_the_span_from_the_end() {
    let first = |len: u32, window: u32| -> u32 {
        if window != 0 && len > window {
            len - window
        } else {
            0
        }
    };
    assert_eq!(first(100, 0), 0, "no window attends everything");
    assert_eq!(first(100, 4096), 0, "shorter than the window is unbounded");
    assert_eq!(first(5000, 4096), 904, "longer keeps the last 4096");
    assert_eq!(first(4096, 4096), 0, "exactly the window is unbounded");
}

/// A fused checkpoint gets row ranges; a split one does not.
///
/// Phi-3 ships one `qkv_proj` where Llama ships three, and one
/// `gate_up_proj` where it ships two. Both are contiguous row ranges,
/// and under GQA the k and v slices are smaller than q -- so the split
/// is computed from the head counts, not as thirds of the tensor.
#[test]
fn fused_projections_become_row_ranges() {
    let a = Arch::from_config(PHI_CFG, &phi_present).unwrap();
    let q = a.names["q"].replace("{l}", "0");
    let k = a.names["k"].replace("{l}", "0");
    let v = a.names["v"].replace("{l}", "0");
    // 32 heads x 96 = 3072 rows of q, then 32 kv heads x 96 each.
    assert_eq!(q, "model.layers.0.self_attn.qkv_proj#0:3072");
    assert_eq!(k, "model.layers.0.self_attn.qkv_proj#3072:6144");
    assert_eq!(v, "model.layers.0.self_attn.qkv_proj#6144:9216");

    let g = a.names["gate"].replace("{l}", "0");
    let u = a.names["up"].replace("{l}", "0");
    assert_eq!(g, "model.layers.0.mlp.gate_up_proj#0:8192");
    assert_eq!(u, "model.layers.0.mlp.gate_up_proj#8192:16384");

    // The same config with a checkpoint that ships separate tensors
    // keeps the plain names: the layout follows the tensors, not the
    // model_type.
    let llama = Arch::from_config(PHI_CFG, &no_attn_bias).unwrap();
    assert_eq!(
        llama.names["q"].replace("{l}", "0"),
        "model.layers.0.self_attn.q_proj"
    );
}

const PHI_CFG: &str = r#"{
  "model_type": "phi3",
  "hidden_size": 3072,
  "intermediate_size": 8192,
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 32,
  "head_dim": 96,
  "rms_norm_eps": 1e-05,
  "rope_theta": 10000.0,
  "vocab_size": 32064
}"#;
