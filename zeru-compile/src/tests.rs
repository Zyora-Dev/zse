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
    let a = Arch::from_config(OLMOE_CFG, &all_present).unwrap();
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
