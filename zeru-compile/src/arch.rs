//! Recognising a model architecture from its checkpoint.
//!
//! The engine currently hardcodes OLMoE: 16 layers, 64 experts, specific
//! tensor names, `norm_topk_prob = false`. Everything here exists to
//! replace that with something read from the file.
//!
//! A model is described by three things the runtime cannot guess:
//!   - its shape (layers, heads, dims), from config.json
//!   - where its weights live, by tensor name
//!   - the handful of behavioural flags that differ between families

use std::collections::BTreeMap;

/// How a checkpoint stores its expert weights.
///
/// Two layouts exist in the wild and they need different handling:
///
///   PerExpert   `mlp.experts.{e}.gate_proj` -- one tensor per expert, as
///               OLMoE ships. The compiler concatenates them so a single
///               kernel launch can cover every selected expert.
///   Stacked     `mlp.switch_mlp.gate_proj` -- already one tensor holding
///               all experts, as Qwen3 ships. Nothing to concatenate.
///
/// Detected by probing the checkpoint, not inferred from the model type,
/// because the same architecture can be exported either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLayout {
    PerExpert,
    Stacked,
    /// No experts at all: one FFN per layer, applied to every token.
    Dense,
}

/// Behavioural differences between MoE families that change the math.
///
/// These are the ones that produced wrong output when assumed rather than
/// read: `norm_topk_prob` is false for OLMoE and true for Qwen3, and
/// getting it wrong doubled every layer's output while still producing
/// fluent text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Behaviour {
    /// RoPE base frequency, from the checkpoint.
    pub rope_theta: f32,
    /// RMSNorm epsilon, from the checkpoint.
    pub rms_eps: f32,
    /// Divide the selected router weights by their sum.
    pub norm_topk_prob: bool,
    /// RMSNorm applied to the full Q/K projection before the head reshape.
    pub qk_norm: bool,
    /// RoPE pairs (i, i + head_dim/2) rather than (2i, 2i+1).
    pub rope_neox: bool,
    /// RMSNorm multiplies by `1 + weight` instead of `weight`.
    ///
    /// Gemma stores its norm weights centred on zero. Reading them the
    /// Llama way scales activations by roughly zero and the model emits
    /// noise, so this has to travel in the artifact.
    pub norm_weight_offset_one: bool,
    /// Multiply the token embedding by `sqrt(d_model)` after lookup.
    pub scale_embeddings: bool,
    /// `lm_head` is absent; the embedding matrix is reused to produce
    /// logits.
    pub tied_embeddings: bool,
    /// FFN activation is GeLU (tanh approximation) rather than SiLU.
    pub gelu_activation: bool,
    /// The q/k/v projections carry an additive learned bias. Qwen2 does;
    /// Llama, Qwen3 and OLMoE do not.
    pub attn_bias: bool,
    /// Gemma 2/3: `post_attention_layernorm` normalises the attention
    /// output rather than the MLP input, and two more norms bracket the
    /// MLP.
    pub sandwich_norms: bool,
    /// Softmax scale denominator. Equals head_dim except on the 27B
    /// Gemmas (144 and 168).
    pub attn_scalar: f32,
    /// tanh cap on attention logits, 0 when absent.
    pub attn_softcap: f32,
    /// tanh cap on final logits, 0 when absent.
    pub final_softcap: f32,
}

#[derive(Debug, Clone)]
pub struct Arch {
    pub name: String,
    pub expert_layout: ExpertLayout,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    /// Zero for a dense model. Dense is represented as "no experts"
    /// rather than a separate kind, so every shape calculation that
    /// multiplies by `n_experts` stays correct without a branch.
    pub n_experts: usize,
    pub n_active: usize,
    pub vocab_size: usize,
    pub group_size: usize,
    pub bits: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Sliding window size, 0 when every layer sees full context.
    pub window: u32,
    /// Layers repeat with this period; the last of each period is full
    /// attention, the rest are windowed. 0 when unwindowed.
    pub sliding_period: u32,
    pub behaviour: Behaviour,
    /// Tensor-name templates, with `{l}` for the layer and `{e}` for the
    /// expert. Keeping these as data rather than code is what lets a new
    /// architecture be added without touching the compiler.
    pub names: BTreeMap<&'static str, String>,
}

fn num(json: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let i = json.find(&pat)?;
    let rest = &json[i + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    let end = tail
        .find(|ch: char| !(ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == '+'))
        .unwrap_or(tail.len());
    tail[..end].parse::<f64>().ok()
}

fn flag(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let i = json.find(&pat)?;
    let rest = &json[i + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    if tail.starts_with("true") {
        Some(true)
    } else if tail.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn text(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let i = json.find(&pat)?;
    let rest = &json[i + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    if !tail.starts_with('"') {
        return None;
    }
    let end = tail[1..].find('"')?;
    Some(tail[1..1 + end].to_string())
}

/// Standard HuggingFace naming, used by OLMoE, Qwen3-MoE and most others.
fn hf_names() -> BTreeMap<&'static str, String> {
    let mut m = BTreeMap::new();
    m.insert("embed", "model.embed_tokens".into());
    m.insert("lm_head", "lm_head".into());
    m.insert("final_norm", "model.norm.weight".into());
    m.insert("norm1", "model.layers.{l}.input_layernorm.weight".into());
    m.insert(
        "norm2",
        "model.layers.{l}.post_attention_layernorm.weight".into(),
    );
    m.insert("q", "model.layers.{l}.self_attn.q_proj".into());
    m.insert("k", "model.layers.{l}.self_attn.k_proj".into());
    m.insert("v", "model.layers.{l}.self_attn.v_proj".into());
    m.insert("o", "model.layers.{l}.self_attn.o_proj".into());
    m.insert(
        "pre_ffn_norm",
        "model.layers.{l}.pre_feedforward_layernorm.weight".into(),
    );
    m.insert(
        "post_ffn_norm",
        "model.layers.{l}.post_feedforward_layernorm.weight".into(),
    );
    m.insert("q_norm", "model.layers.{l}.self_attn.q_norm.weight".into());
    m.insert("k_norm", "model.layers.{l}.self_attn.k_norm.weight".into());
    m.insert("router", "model.layers.{l}.mlp.gate".into());
    m.insert("gate", "model.layers.{l}.mlp.experts.{e}.gate_proj".into());
    m.insert("up", "model.layers.{l}.mlp.experts.{e}.up_proj".into());
    m.insert("down", "model.layers.{l}.mlp.experts.{e}.down_proj".into());
    m
}

/// A dense model has one FFN per layer instead of a stack of experts.
///
/// The three projections keep the keys `gate`/`up`/`down` so every
/// downstream placement path is shared with MoE; only the templates move
/// from `mlp.experts.{e}.*` to `mlp.*`, and `{e}` goes unused.
fn dense_ffn_names(m: &mut BTreeMap<&'static str, String>) {
    m.insert("gate", "model.layers.{l}.mlp.gate_proj".into());
    m.insert("up", "model.layers.{l}.mlp.up_proj".into());
    m.insert("down", "model.layers.{l}.mlp.down_proj".into());
    m.remove("router");
}

/// Names for checkpoints that already stack their experts.
fn stacked_expert_names(m: &mut BTreeMap<&'static str, String>) {
    m.insert("gate", "model.layers.{l}.mlp.switch_mlp.gate_proj".into());
    m.insert("up", "model.layers.{l}.mlp.switch_mlp.up_proj".into());
    m.insert("down", "model.layers.{l}.mlp.switch_mlp.down_proj".into());
}

impl Arch {
    /// Read an architecture from config.json.
    ///
    /// Returns an error rather than guessing when a required field is
    /// absent: a wrong default here produces fluent nonsense, which is far
    /// harder to debug than a refusal.
    pub fn from_config(json: &str, present: &dyn Fn(&str) -> bool) -> Result<Self, String> {
        let model_type = text(json, "model_type").unwrap_or_default();
        let need = |k: &str| {
            num(json, k).ok_or_else(|| {
                format!(
                    "config.json has no '{k}'; \
cannot compile a model whose shape is unknown"
                )
            })
        };

        let d_model = need("hidden_size")? as usize;
        let n_heads = need("num_attention_heads")? as usize;
        // Absent expert counts mean a dense model, not a bad config.
        let n_experts = num(json, "num_experts")
            .or_else(|| num(json, "num_local_experts"))
            .unwrap_or(0.0) as usize;

        // Hoisted: the fused-projection block below needs these to
        // compute row ranges, and under GQA k and v are smaller than
        // q -- so the split is not thirds of the tensor.
        let n_kv_heads = num(json, "num_key_value_heads").unwrap_or(n_heads as f64) as usize;
        let head_dim = num(json, "head_dim")
            .map(|v| v as usize)
            .unwrap_or(d_model / n_heads);
        let ffn_dim = num(json, "moe_intermediate_size")
            .or_else(|| num(json, "intermediate_size"))
            .ok_or("no 'moe_intermediate_size' or 'intermediate_size'")?
            as usize;

        let mut names = hf_names();

        // Probe for the expert layout. Qwen3 ships experts pre-stacked as
        // `switch_mlp`; OLMoE ships one tensor per expert. A dense model
        // has neither and uses `mlp.gate_proj` directly.
        let expert_layout = if n_experts == 0 {
            dense_ffn_names(&mut names);
            ExpertLayout::Dense
        } else if present("model.layers.0.mlp.switch_mlp.gate_proj.weight") {
            stacked_expert_names(&mut names);
            ExpertLayout::Stacked
        } else {
            ExpertLayout::PerExpert
        };

        // Fused projections. Phi-3 ships one `qkv_proj` where Llama
        // ships q/k/v separately, and one `gate_up_proj` where it ships
        // gate and up. The halves are contiguous row ranges, so the
        // names carry `#start:end` and everything downstream reads the
        // slice as a tensor of its own.
        //
        // Probed, not keyed off model_type: a family that fuses is a
        // fact about its tensors.
        if present("model.layers.0.self_attn.qkv_proj.weight") {
            // q is n_heads * head_dim rows, then k and v are each
            // n_kv_heads * head_dim. Reading these from the config
            // rather than thirds of the tensor is what makes it
            // correct under GQA, where k and v are smaller than q.
            let hd = head_dim;
            let (q_rows, kv_rows) = (n_heads * hd, n_kv_heads * hd);
            let p = "model.layers.{l}.self_attn.qkv_proj";
            names.insert("q", format!("{p}#0:{q_rows}"));
            names.insert("k", format!("{p}#{}:{}", q_rows, q_rows + kv_rows));
            names.insert(
                "v",
                format!("{p}#{}:{}", q_rows + kv_rows, q_rows + 2 * kv_rows),
            );
        }
        // Dense only: a MoE checkpoint keeps its per-expert or stacked
        // names, which the layout probe above already chose. Running
        // this unconditionally overwrote them, which the expert-layout
        // test caught.
        if expert_layout == ExpertLayout::Dense && present("model.layers.0.mlp.gate_up_proj.weight")
        {
            let p = "model.layers.{l}.mlp.gate_up_proj";
            names.insert("gate", format!("{p}#0:{ffn_dim}"));
            names.insert("up", format!("{p}#{ffn_dim}:{}", 2 * ffn_dim));
        }

        // q_norm/k_norm exist in OLMoE and Qwen3 but not every family;
        // probe the checkpoint rather than assuming.
        let qk_norm = present(&names["q_norm"].replace("{l}", "0"));

        // norm_topk_prob defaults differ by family. OLMoE omits it and
        // means false; Qwen3 sets it true explicitly.
        let norm_topk = flag(json, "norm_topk_prob").unwrap_or(false);

        // Activation: Gemma uses GeLU, Llama-likes use SiLU. Gemma spells
        // the field `hidden_activation`; most others use `hidden_act`.
        let act = text(json, "hidden_activation")
            .filter(|a| a != "null")
            .or_else(|| text(json, "hidden_act"))
            .unwrap_or_else(|| "silu".into());

        // Gemma's two scaling quirks travel together and are not
        // expressible in config.json, so they are keyed off the model
        // family. This is the one place a family name is load-bearing;
        // everything else is probed. `model_type` covers gemma, gemma2
        // and gemma3 alike.
        let gemma_like = model_type.starts_with("gemma");

        // Qwen2 adds a learned additive bias to the q/k/v projections.
        // These are `.bias` -- a different tensor from the `.biases` that
        // every quantised matrix carries -- and the tape has no slot for
        // them. Dropping them yields finite but wrong activations, so
        // refuse instead. Verified against mlx-community Qwen2.5-0.5B,
        // whose first attention block holds both `q_proj.bias` and
        // `q_proj.biases`.
        // Qwen2 adds a learned bias to the q/k/v projections. These are
        // `.bias` -- a different tensor from the `.biases` that every
        // quantised matrix carries -- and dropping them yields finite
        // but wrong activations. Probed rather than keyed off the model
        // type: `attention_bias` in config.json is advisory, the tensor
        // being there is the fact.
        let attn_bias = present("model.layers.0.self_attn.q_proj.bias");

        // Llama-3 style RoPE scaling rewrites the per-dimension
        // frequencies; plain theta is only correct below the original
        // training context. Short prompts would look fine and long ones
        // would degrade, so refuse rather than hide it.
        //
        // `rope_type` is nested inside `rope_scaling`, and a null value
        // means no scaling.
        if let Some(rt) = text(json, "rope_type") {
            if rt != "default" && rt != "null" {
                return Err(format!(
                    "rope_scaling type '{rt}' is not supported yet; \
only default RoPE works"
                ));
            }
        }

        // Gemma 2 and 3 are refused rather than mis-run. Each needs
        // machinery the tape has no way to express, and getting any of it
        // wrong yields fluent nonsense instead of a failure:
        //
        //   * sandwich norms -- Gemma 2/3 add pre/post_feedforward_layernorm
        //     and move post_attention_layernorm onto the attention OUTPUT,
        //     so the same tensor name means a different position than in
        //     Gemma 1 and Llama
        //   * alternating sliding-window attention (1:1 in Gemma 2, 5:1 in
        //     Gemma 3), with a per-layer-type RoPE theta in Gemma 3
        //   * tanh logit softcapping on both attention and final logits
        //     (Gemma 2), which is why HF disables SDPA for it
        //
        // Verified against unsloth/gemma-2-9b and unsloth/gemma-3-1b-it.
        // Gemma 2 and 3 wrap each sublayer in norms. The same
        // `post_attention_layernorm` name means the pre-MLP norm in
        // Gemma 1 and Llama, but in Gemma 2/3 it normalises the
        // attention OUTPUT before the residual add, and two further
        // norms bracket the MLP. The names do not distinguish the two
        // layouts, so the extra tensors are probed.
        let sandwich_norms =
            gemma_like && present("model.layers.0.pre_feedforward_layernorm.weight");
        // A declared window is not a used one: Qwen2.5 ships
        // `sliding_window: 32768` with `use_sliding_window: false` and is
        // plain full attention. Refuse only when it is actually enabled.
        // A declared window is not a used one: Qwen2.5 ships
        // `sliding_window: 32768` with `use_sliding_window: false` and
        // is plain full attention.
        let window = num(json, "sliding_window")
            .filter(|_| flag(json, "use_sliding_window").unwrap_or(gemma_like))
            .map(|v| v as u32)
            .unwrap_or(0);
        // Gemma 2 alternates 1:1 starting with a sliding layer; Gemma 3
        // runs 5 sliding then 1 full, full where (i+1) % 6 == 0. Both
        // verified against unsloth/gemma-2-9b and gemma-3-1b-it.
        let sliding_period = if window == 0 {
            0
        } else {
            num(json, "sliding_window_pattern")
                .map(|v| v as u32)
                .unwrap_or(2)
        };
        // Gemma 2 caps attention and final logits with
        // x/c -> tanh -> x*c. Gemma 3 declares both fields as null.
        let attn_softcap = num(json, "attn_logit_softcapping").unwrap_or(0.0) as f32;
        let final_softcap = num(json, "final_logit_softcapping").unwrap_or(0.0) as f32;
        // Gemma 2/3 scale attention by query_pre_attn_scalar, which is not
        // head_dim for the 27B models (144 and 168). Running those with
        // 1/sqrt(head_dim) is silently wrong, so refuse the mismatch.
        // The softmax scale is 1/sqrt(query_pre_attn_scalar), which
        // equals head_dim for most models but not for gemma-2-27b (144)
        // or gemma-3-27b (168).
        let attn_scalar = num(json, "query_pre_attn_scalar")
            .map(|v| v as f32)
            .unwrap_or_else(|| num(json, "head_dim").unwrap_or((d_model / n_heads) as f64) as f32);

        // RoPE base and norm epsilon, from the checkpoint. Qwen2.5 and
        // Qwen3 use rope_theta 1e6 where Llama and Gemma use 1e4, and
        // three of the five models here want eps 1e-6 rather than
        // 1e-5. Assuming either rotates or normalises by the wrong
        // constant -- output stays fluent, which is what makes it
        // dangerous to hardcode.
        let rope_theta = num(json, "rope_theta").unwrap_or(10_000.0) as f32;
        let rms_eps = num(json, "rms_norm_eps").unwrap_or(1e-5) as f32;

        Ok(Arch {
            expert_layout,
            name: if model_type.is_empty() {
                "unknown".into()
            } else {
                model_type
            },
            n_layers: need("num_hidden_layers")? as usize,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            n_experts,
            // Dense applies its single FFN unconditionally, which is the
            // same arithmetic as "one active expert".
            n_active: if n_experts == 0 {
                1
            } else {
                need("num_experts_per_tok")? as usize
            },
            vocab_size: need("vocab_size")? as usize,
            // From the checkpoint when it is already quantised,
            // otherwise chosen. ZERU_GROUP overrides both, which is
            // how the accuracy/size tradeoff gets measured rather than
            // assumed: a smaller group costs more scale and bias
            // storage and quantises more tightly.
            group_size: std::env::var("ZERU_GROUP")
                .ok()
                .and_then(|v| v.parse().ok())
                .or_else(|| num(json, "group_size").map(|v| v as usize))
                .unwrap_or(64),
            bits: num(json, "bits").unwrap_or(4.0) as usize,
            rms_eps: num(json, "rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: num(json, "rope_theta").unwrap_or(10000.0) as f32,
            window,
            sliding_period,
            behaviour: Behaviour {
                rope_theta,
                rms_eps,
                norm_topk_prob: norm_topk,
                qk_norm,
                rope_neox: !flag(json, "rope_traditional").unwrap_or(false),
                // These four are the differences that silently corrupt
                // output rather than failing loudly, so each is decided
                // from evidence in the checkpoint or config -- never from
                // the family name.
                norm_weight_offset_one: gemma_like,
                scale_embeddings: gemma_like,
                // Probed, not assumed: `tie_word_embeddings` is advisory,
                // the absence of the tensor is the fact that matters.
                tied_embeddings: !present("lm_head.weight") && !present("lm_head.scales"),
                gelu_activation: act.contains("gelu"),
                attn_bias,
                sandwich_norms,
                attn_scalar,
                attn_softcap,
                final_softcap,
            },
            names,
        })
    }

    /// Resolve a name template for a given layer and expert.
    pub fn tensor(&self, key: &str, layer: usize, expert: usize) -> String {
        self.names
            .get(key)
            .unwrap_or_else(|| panic!("unknown tensor key '{key}'"))
            .replace("{l}", &layer.to_string())
            .replace("{e}", &expert.to_string())
    }

    /// Bytes of expert weight read per token, across all layers.
    pub fn expert_bytes_per_token(&self) -> u64 {
        let per_matrix = self.ffn_dim as u64 * self.d_model as u64;
        let w = per_matrix * 3 * self.bits as u64 / 8;
        let sb = per_matrix * 3 / self.group_size as u64 * 4;
        (w + sb) * self.n_active as u64 * self.n_layers as u64
    }
}
