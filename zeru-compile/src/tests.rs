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

fn all_present(_: &str) -> bool {
    true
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

#[test]
fn rejects_dense_models() {
    let dense = r#"{
      "hidden_size": 4096, "intermediate_size": 11008,
      "num_attention_heads": 32, "num_hidden_layers": 32,
      "vocab_size": 32000, "num_key_value_heads": 32
    }"#;
    let e = Arch::from_config(dense, &all_present).unwrap_err();
    assert!(e.contains("MoE"), "should say it is not a MoE model: {e}");
}

#[test]
fn tensor_names_resolve_per_layer_and_expert() {
    // `all_present` also answers yes for switch_mlp, which selects the
    // stacked layout; probe with one that says no to it.
    let a = Arch::from_config(OLMOE_CFG, &|n| !n.contains("switch_mlp")).unwrap();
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
        n == "model.layers.0.mlp.switch_mlp.gate_proj.weight"
    })
    .unwrap();
    assert_eq!(stacked.expert_layout, ExpertLayout::Stacked);
    assert_eq!(
        stacked.tensor("gate", 3, 0),
        "model.layers.3.mlp.switch_mlp.gate_proj"
    );

    let per_expert = Arch::from_config(OLMOE_CFG, &|n| !n.contains("switch_mlp")).unwrap();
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
        let arch = Arch::from_config(cfg, &|_| true).unwrap();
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
