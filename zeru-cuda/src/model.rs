//! Model config and param structs for the CUDA decode path.
//!
//! These mirror `zeru_metal::model` so both backends read the same
//! checkpoints and agree on kernel parameters.

/// Must match `AttnParams` in decode.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnParams {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub max_pages: u32,
    pub seq_len: u32,
    pub scale: f32,
}

/// Must match `Q4Params` in q4_mlx.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4Params {
    pub n_rows: u32,
    pub n_cols: u32,
    pub group_size: u32,
}

/// Must match `MoeParams` in moe.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeParams {
    pub d_model: u32,
    pub ffn_dim: u32,
    pub group_size: u32,
    pub n_active: u32,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub n_experts: usize,
    pub n_active: usize,
    pub vocab_size: usize,
    pub group_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ModelConfig {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let num = |key: &str| -> Option<f64> {
            let pat = format!("\"{key}\"");
            let i = json.find(&pat)?;
            let rest = &json[i + pat.len()..];
            let c = rest.find(':')? + 1;
            let tail = rest[c..].trim_start();
            let end = tail
                .find(|ch: char| {
                    !(ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == '+')
                })
                .unwrap_or(tail.len());
            tail[..end].parse::<f64>().ok()
        };
        let need = |k: &str| num(k).ok_or_else(|| format!("config.json missing '{k}'"));
        let d_model = need("hidden_size")? as usize;
        let n_heads = need("num_attention_heads")? as usize;
        Ok(ModelConfig {
            n_layers: need("num_hidden_layers")? as usize,
            d_model,
            n_heads,
            n_kv_heads: need("num_key_value_heads")? as usize,
            head_dim: num("head_dim").map(|v| v as usize).unwrap_or(d_model / n_heads),
            ffn_dim: need("intermediate_size")? as usize,
            n_experts: need("num_experts")? as usize,
            n_active: need("num_experts_per_tok")? as usize,
            vocab_size: need("vocab_size")? as usize,
            group_size: num("group_size").map(|v| v as usize).unwrap_or(64),
            rms_eps: num("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: num("rope_theta").unwrap_or(10000.0) as f32,
        })
    }
}
