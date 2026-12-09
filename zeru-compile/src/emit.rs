//! Emitting a .zeru artifact.
//!
//! Takes an architecture and a checkpoint and writes the file the runtime
//! mmaps. Everything a conventional engine does at startup -- resolving
//! tensor names, computing offsets, planning memory, deciding op order --
//! happens here instead, once.
//!
//! Layout follows `zeru_format`: a fixed header, then page-aligned
//! sections for the memory plan, tape, tensor table, weights and tokeniser.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};

use zeru_format::header::*;
use zeru_format::plan::*;
use zeru_format::safetensors::{Dtype, SafeTensors};
use zeru_format::tape::*;

use crate::arch::{Arch, ExpertLayout};

/// Convert BF16 bits to F16 bits.
///
/// Both are 16 bits but split differently: BF16 is a truncated f32 (8
/// exponent bits, 7 mantissa), F16 has 5 exponent and 10 mantissa. Reading
/// one as the other gives values whose exponent field is often all ones,
/// i.e. NaN.
///
/// Qwen3 stores its scales and biases as BF16 where OLMoE uses F16. The
/// kernels read `__half`, so a BF16 checkpoint produced NaN in the first
/// MoE layer and every token came out 0. Converting here keeps the runtime
/// and the kernels single-format.
#[cfg(test)]
pub(crate) fn bf16_to_f16_pub(b: u16) -> u16 {
    bf16_to_f16(b)
}

fn bf16_to_f16(b: u16) -> u16 {
    // BF16 -> f32 is a left shift; then f32 -> f16 with round-to-nearest.
    let f = f32::from_bits((b as u32) << 16);
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        // Subnormal in f16, or underflow to zero.
        let scaled = f.abs() * 16_777_216.0; // 2^24
        let m = scaled.round() as u32;
        if m == 0 {
            return sign;
        }
        if m > 0x3FF {
            return sign | (1 << 10);
        }
        return sign | m as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to infinity
    }
    let mut m = (mant >> 13) as u16;
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp as u16) << 10) | m
}

/// What to write at a destination offset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// Copy the source tensor's bytes, converting BF16 to F16.
    Copy,
    /// Quantise the source and write the packed nibbles.
    QuantWeight,
    /// Quantise the source and write the per-group scales.
    QuantScales,
    /// ...and the biases.
    QuantBiases,
}

pub struct Compiler<'a> {
    arch: &'a Arch,
    st: &'a SafeTensors,
    tensors: Vec<TensorDesc>,
    /// Name -> index, so ops can reference tensors without string lookups
    /// at runtime.
    index: HashMap<String, TensorId>,
    /// Flat list of (source name, destination offset, what to write).
    ///
    /// Most entries are a straight copy. A checkpoint that ships full
    /// precision gets `Quantise`, which reads the source and produces
    /// the 4-bit triple the kernels expect -- so Zeru compiles a raw
    /// HuggingFace model without MLX in the pipeline.
    copies: Vec<(String, u64, Part)>,
    cursor: u64,
    /// Per-(layer, expert) byte ranges, flat: layer * n_experts + e.
    /// Empty for a dense model.
    expert_index: Vec<ExpertEntry>,
    /// The `ZTOK` section, empty when the checkpoint had no
    /// tokenizer.json or it used a scheme we refuse.
    tokenizer: Vec<u8>,
}

impl<'a> Compiler<'a> {
    pub fn new(arch: &'a Arch, st: &'a SafeTensors) -> Self {
        Compiler {
            arch,
            st,
            tensors: Vec::new(),
            index: HashMap::new(),
            copies: Vec::new(),
            cursor: 0,
            expert_index: Vec::new(),
            tokenizer: Vec::new(),
        }
    }

    fn align(&mut self) {
        // Keep every tensor on a 64-byte boundary so vector loads are
        // aligned on both backends.
        self.cursor = (self.cursor + 63) & !63;
    }

    /// Tensor metadata, honouring a `#start:end` row range.
    ///
    /// A fused checkpoint ships one `qkv_proj` where Llama ships
    /// three. The slices are contiguous row ranges, so this returns
    /// the slice's own shape and byte range -- which makes every
    /// caller that asks for a shape, a size or a dtype work on a
    /// fused tensor without knowing it is one. Resolving it in one
    /// place is what keeps eleven call sites from each needing to
    /// remember.
    fn info_of(&self, name: &str) -> Option<zeru_format::safetensors::TensorInfo> {
        let (base, range) = split_range(name);
        let t = self.st.info(&base)?;
        let Some((a, b)) = range else {
            return Some(t.clone());
        };
        let cols: usize = t.shape.iter().skip(1).product::<usize>().max(1);
        let width = t.dtype.size();
        let mut out = t.clone();
        out.shape = core::iter::once(b.saturating_sub(a))
            .chain(t.shape.iter().skip(1).copied())
            .collect();
        out.start = t.start + a * cols * width;
        out.end = (t.start + b * cols * width).min(t.end);
        Some(out)
    }

    fn size_of(&self, name: &str) -> Result<u64, String> {
        let t = self
            .info_of(name)
            .ok_or_else(|| format!("checkpoint has no tensor '{name}'"))?;
        Ok((t.end - t.start) as u64)
    }

    /// Place a quantised tensor (weights + scales + biases) and record it.
    fn place_quant(&mut self, key: &str, base: &str, role: TensorRole) -> Result<TensorId, String> {
        if let Some(&id) = self.index.get(base) {
            return Ok(id);
        }
        let wi = self
            .info_of(&format!("{base}.weight"))
            .ok_or_else(|| format!("missing '{base}.weight'"))?;

        // Some MLX checkpoints quantise most matrices but leave one in
        // full precision -- TinyLlama-1.1B ships a BF16 `embed_tokens`
        // beside 4-bit everything else. Every kernel here reads the
        // quantised layout, so say what is actually wrong rather than
        // failing later on a missing `.scales`.
        // Some MLX checkpoints quantise most matrices but leave one in
        // full precision. Only the embedding is supported that way: its
        // lookup is a row copy, whereas an unquantised matmul weight
        // would need a different kernel entirely.
        // A checkpoint that ships full precision is quantised here
        // rather than refused: Zeru makes the 4-bit layout its kernels
        // read, so a raw HuggingFace model compiles without MLX in the
        // pipeline.
        //
        // The embedding is the exception that stays full precision:
        // its lookup is a row copy, so quantising it buys size at the
        // cost of accuracy on every token with no speed to show for
        // it. `run` has the f16 lookup for exactly that case.
        let unquantised = self.info_of(&format!("{base}.scales")).is_none();
        // The embedding alone may stay full precision: its lookup is a
        // row copy, so quantising costs accuracy on every token and
        // buys only size. That exception does not survive tied
        // embeddings, where the lm_head IS this tensor and its matvec
        // unpacks nibbles -- leaving it f16 there produced a model that
        // ran at full speed and emitted garbage.
        let embed_is_also_head = self.arch.behaviour.tied_embeddings;
        let quantise_here = unquantised && (key != "embed" || embed_is_also_head);
        if quantise_here && !matches!(wi.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
            return Err(format!(
                "'{base}.weight' is {:?}; cannot quantise it",
                wi.dtype
            ));
        }
        if quantise_here && wi.shape.len() != 2 {
            return Err(format!(
                "'{base}.weight' has {} dimensions; quantising needs 2",
                wi.shape.len()
            ));
        }
        if quantise_here && wi.shape[1] % self.arch.group_size != 0 {
            return Err(format!(
                "'{base}.weight' has {} columns, not a multiple of group {}",
                wi.shape[1], self.arch.group_size
            ));
        }

        // Shape is [rows, words] for a plain matrix, but [experts, rows,
        // words] for a pre-stacked expert tensor. Qwen3's
        // `switch_mlp.gate_proj` is [128, 768, 256]; reading shape[0] as
        // the row count there gives 128 (the expert count) and a column
        // count of 6144, which produced an artifact that loaded cleanly
        // and generated nothing but token 0.
        //
        // For an ExpertStack the recorded `rows` is always ROWS PER EXPERT,
        // whichever layout the checkpoint used. A 3D tensor's leading
        // dimension is the expert count and is dropped; a per-expert
        // tensor already has the right value. The runtime then indexes
        // expert e at row e*rows with no knowledge of the source layout.
        let (rows, cols) = if unquantised && !quantise_here {
            // Full precision, kept that way: shape is already
            // [rows, cols] with no nibble packing to undo.
            (wi.shape[0] as u32, wi.shape[1] as u32)
        } else if quantise_here {
            // Quantising: the source is [rows, cols] and the packed
            // result addresses the same columns.
            (wi.shape[0] as u32, wi.shape[1] as u32)
        } else if wi.shape.len() == 3 {
            (
                wi.shape[1] as u32,
                (wi.shape[2] * (32 / self.arch.bits)) as u32,
            )
        } else {
            (
                wi.shape[0] as u32,
                (wi.shape[1] * (32 / self.arch.bits)) as u32,
            )
        };

        self.align();
        let w_off = self.cursor;
        let (w_len, part) = if quantise_here {
            // 4 bits per weight, eight to a u32.
            let n = (wi.shape[0] * wi.shape[1]) as u64;
            (n / 2, Part::QuantWeight)
        } else {
            (self.size_of(&format!("{base}.weight"))?, Part::Copy)
        };
        self.copies.push((format!("{base}.weight"), w_off, part));
        self.cursor += w_len;

        // An unquantised tensor has neither scales nor biases. Zero
        // lengths are how the runtime recognises it.
        let groups_total = (wi.shape[0] * wi.shape[1] / self.arch.group_size) as u64;
        let (s_off, s_len) = if quantise_here {
            self.align();
            let o = self.cursor;
            let l = groups_total * 2; // one f16 per group
            self.copies
                .push((format!("{base}.weight"), o, Part::QuantScales));
            self.cursor += l;
            (o, l)
        } else if unquantised {
            (0, 0)
        } else {
            self.align();
            let o = self.cursor;
            let l = self.size_of(&format!("{base}.scales"))?;
            self.copies.push((format!("{base}.scales"), o, Part::Copy));
            self.cursor += l;
            (o, l)
        };

        // Biases are absent for symmetric schemes; record len 0 then.
        if quantise_here {
            self.align();
            let o = self.cursor;
            let l = groups_total * 2;
            self.copies
                .push((format!("{base}.weight"), o, Part::QuantBiases));
            self.cursor += l;
            let id = self.tensors.len() as TensorId;
            self.tensors.push(TensorDesc {
                data_offset: w_off,
                data_len: w_len,
                scales_offset: s_off,
                scales_len: s_len,
                biases_offset: o,
                biases_len: l,
                rows,
                cols,
                role,
                _pad: [0; 3],
            });
            self.index.insert(base.to_string(), id);
            return Ok(id);
        }

        let (b_off, b_len) = match self
            .info_of(&format!("{base}.biases"))
            .filter(|_| !unquantised)
        {
            Some(_) => {
                self.align();
                let o = self.cursor;
                let l = self.size_of(&format!("{base}.biases"))?;
                self.copies.push((format!("{base}.biases"), o, Part::Copy));
                self.cursor += l;
                (o, l)
            }
            None => (0, 0),
        };

        let id = self.tensors.len() as TensorId;
        self.tensors.push(TensorDesc {
            data_offset: w_off,
            data_len: w_len,
            scales_offset: s_off,
            scales_len: s_len,
            biases_offset: b_off,
            biases_len: b_len,
            rows,
            cols,
            role,
            _pad: [0; 3],
        });
        self.index.insert(base.to_string(), id);
        let _ = key;
        Ok(id)
    }

    /// Place an f16 vector, e.g. a norm weight.
    fn place_norm(&mut self, name: &str) -> Result<TensorId, String> {
        if let Some(&id) = self.index.get(name) {
            return Ok(id);
        }
        let t = self
            .st
            .info(name)
            .ok_or_else(|| format!("missing norm tensor '{name}'"))?;
        self.align();
        let off = self.cursor;
        let len = (t.end - t.start) as u64;
        self.copies.push((name.to_string(), off, Part::Copy));
        self.cursor += len;

        let id = self.tensors.len() as TensorId;
        self.tensors.push(TensorDesc {
            data_offset: off,
            data_len: len,
            scales_offset: 0,
            scales_len: 0,
            biases_offset: 0,
            biases_len: 0,
            rows: t.shape[0] as u32,
            cols: 1,
            role: TensorRole::Norm,
            _pad: [0; 3],
        });
        self.index.insert(name.to_string(), id);
        Ok(id)
    }

    /// Place every expert of one layer as one stacked tensor.
    ///
    /// Stacking at compile time is what lets a single kernel launch cover
    /// all selected experts: the runtime indexes expert e at row e*rows
    /// rather than binding a different buffer per expert.
    fn place_expert_stack(&mut self, layer: usize, proj: &str) -> Result<TensorId, String> {
        // A checkpoint that already stacks its experts needs no
        // concatenation: the tensor is placed as-is, and the row count is
        // experts * rows_per_expert, which the kernels divide out.
        // A dense FFN is shaped exactly like one stacked expert, so it
        // takes the same path and the kernels need no dense variant:
        // `e_rows` simply equals the full row count.
        if self.arch.expert_layout == ExpertLayout::Stacked
            || self.arch.expert_layout == ExpertLayout::Dense
        {
            let base = self.arch.tensor(proj, layer, 0);
            return self.place_quant(proj, &base, TensorRole::ExpertStack);
        }

        let key = format!("__stack.{layer}.{proj}");
        if let Some(&id) = self.index.get(&key) {
            return Ok(id);
        }
        let first = self.arch.tensor(proj, layer, 0);
        let wi = self
            .info_of(&format!("{first}.weight"))
            .ok_or_else(|| format!("missing '{first}.weight'"))?;
        let rows = wi.shape[0] as u32;
        let cols = (wi.shape[1] * (32 / self.arch.bits)) as u32;

        self.align();
        let w_off = self.cursor;
        for e in 0..self.arch.n_experts {
            let n = format!("{}.weight", self.arch.tensor(proj, layer, e));
            let len = self.size_of(&n)?;
            self.copies.push((n, self.cursor, Part::Copy));
            self.cursor += len;
        }
        let w_len = self.cursor - w_off;

        self.align();
        let s_off = self.cursor;
        for e in 0..self.arch.n_experts {
            let n = format!("{}.scales", self.arch.tensor(proj, layer, e));
            let len = self.size_of(&n)?;
            self.copies.push((n, self.cursor, Part::Copy));
            self.cursor += len;
        }
        let s_len = self.cursor - s_off;

        self.align();
        let b_off = self.cursor;
        let mut b_len = 0u64;
        if self.info_of(&format!("{first}.biases")).is_some() {
            for e in 0..self.arch.n_experts {
                let n = format!("{}.biases", self.arch.tensor(proj, layer, e));
                let len = self.size_of(&n)?;
                self.copies.push((n, self.cursor, Part::Copy));
                self.cursor += len;
            }
            b_len = self.cursor - b_off;
        }

        let id = self.tensors.len() as TensorId;
        self.tensors.push(TensorDesc {
            data_offset: w_off,
            data_len: w_len,
            scales_offset: s_off,
            scales_len: s_len,
            biases_offset: if b_len > 0 { b_off } else { 0 },
            biases_len: b_len,
            rows,
            cols,
            role: TensorRole::ExpertStack,
            _pad: [0; 3],
        });
        self.index.insert(key, id);
        Ok(id)
    }

    /// Build the tape: the ordered op list for one decode step.
    pub fn build(&mut self) -> Result<Vec<Op>, String> {
        let a = self.arch;
        let mut ops = Vec::new();
        let t = |x: TensorId| [x, INVALID_TENSOR, INVALID_TENSOR];

        let embed = self.place_quant("embed", &a.names["embed"].clone(), TensorRole::QuantTable)?;
        ops.push(Op {
            kind: OpKind::Embed,
            layer: 0,
            kernel: 0,
            inputs: [INVALID_BUFFER; 4],
            outputs: [0, INVALID_BUFFER],
            imm: 0,
            tensors: t(embed),
            grid: [0, 1, 1],
        });

        for l in 0..a.n_layers {
            let n1 = self.place_norm(&a.tensor("norm1", l, 0))?;
            let q = self.place_quant("q", &a.tensor("q", l, 0), TensorRole::QuantMatrix)?;
            let k = self.place_quant("k", &a.tensor("k", l, 0), TensorRole::QuantMatrix)?;
            let v = self.place_quant("v", &a.tensor("v", l, 0), TensorRole::QuantMatrix)?;
            let o = self.place_quant("o", &a.tensor("o", l, 0), TensorRole::QuantMatrix)?;

            // q/k norm, when the family has it. An earlier version set
            // the flag but never PLACED the tensors, so a runtime reading
            // the artifact could not apply them -- the model still emitted
            // tokens, just the wrong ones.
            let (qn, kn) = if a.behaviour.qk_norm {
                (
                    self.place_norm(&a.tensor("q_norm", l, 0))?,
                    self.place_norm(&a.tensor("k_norm", l, 0))?,
                )
            } else {
                (INVALID_TENSOR, INVALID_TENSOR)
            };

            ops.push(Op {
                kind: OpKind::AttnQkv,
                layer: l as u16,
                kernel: 0,
                inputs: [0, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                outputs: [1, INVALID_BUFFER],
                imm: a.behaviour.qk_norm as u32,
                tensors: [n1, q, k],
                grid: [0, 1, 1],
            });
            // Three tensor slots per op is not enough for n1/q/k/v/o plus
            // two norms, so the q/k norms ride on a Prefetch op.
            ops.push(Op {
                kind: OpKind::Prefetch,
                layer: l as u16,
                kernel: 0,
                inputs: [INVALID_BUFFER; 4],
                outputs: [INVALID_BUFFER; 2],
                imm: 0,
                tensors: [qn, kn, INVALID_TENSOR],
                grid: [0, 1, 1],
            });

            // Qwen2 adds a learned bias to q, k and v. Three more
            // tensors than AttnQkv's slots allow, so they ride on their
            // own Prefetch, marked imm=2 to distinguish it from the
            // q/k-norm carrier above and the dense `down` carrier below.
            if a.behaviour.attn_bias {
                let qb = self.place_norm(&format!("{}.bias", a.tensor("q", l, 0)))?;
                let kb = self.place_norm(&format!("{}.bias", a.tensor("k", l, 0)))?;
                let vb = self.place_norm(&format!("{}.bias", a.tensor("v", l, 0)))?;
                ops.push(Op {
                    kind: OpKind::Prefetch,
                    layer: l as u16,
                    kernel: 0,
                    inputs: [INVALID_BUFFER; 4],
                    outputs: [INVALID_BUFFER; 2],
                    imm: 2,
                    tensors: [qb, kb, vb],
                    grid: [0, 1, 1],
                });
            }

            ops.push(Op {
                kind: OpKind::AttnCore,
                layer: l as u16,
                kernel: 0,
                inputs: [1, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                outputs: [2, INVALID_BUFFER],
                imm: 0,
                tensors: t(v),
                grid: [0, 1, 1],
            });
            ops.push(Op {
                kind: OpKind::AttnOut,
                layer: l as u16,
                kernel: 0,
                inputs: [2, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                outputs: [0, INVALID_BUFFER],
                imm: 0,
                tensors: t(o),
                grid: [0, 1, 1],
            });

            let n2 = self.place_norm(&a.tensor("norm2", l, 0))?;

            // Gemma 2/3 bracket the MLP with two more norms, and treat
            // norm2 as a post-attention norm rather than a pre-MLP one.
            // Three more tensors than any op has room for, so they ride
            // on a Prefetch marked imm=3.
            if a.behaviour.sandwich_norms {
                let pre = self.place_norm(&a.tensor("pre_ffn_norm", l, 0))?;
                let post = self.place_norm(&a.tensor("post_ffn_norm", l, 0))?;
                ops.push(Op {
                    kind: OpKind::Prefetch,
                    layer: l as u16,
                    kernel: 0,
                    inputs: [INVALID_BUFFER; 4],
                    outputs: [INVALID_BUFFER; 2],
                    imm: 3,
                    tensors: [pre, post, INVALID_TENSOR],
                    grid: [0, 1, 1],
                });
            }

            // Dense: one FFN over every token, so there is nothing to
            // route. The gate/up/down tensors are placed identically, so
            // the runtime difference is only that no expert ids are read.
            if a.expert_layout == ExpertLayout::Dense {
                let g = self.place_expert_stack(l, "gate")?;
                let u = self.place_expert_stack(l, "up")?;
                let dn = self.place_expert_stack(l, "down")?;
                ops.push(Op {
                    kind: OpKind::FfnDense,
                    layer: l as u16,
                    kernel: 0,
                    inputs: [0, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                    outputs: [0, INVALID_BUFFER],
                    // The activation, since GeLU vs SiLU changes the math
                    // and must not be inferred at run time.
                    imm: a.behaviour.gelu_activation as u32,
                    tensors: [n2, g, u],
                    grid: [0, 1, 1],
                });
                // A fourth tensor does not fit in one op's three slots, so
                // `down` rides on a Prefetch the way q/k norms do.
                ops.push(Op {
                    kind: OpKind::Prefetch,
                    layer: l as u16,
                    kernel: 0,
                    inputs: [INVALID_BUFFER; 4],
                    outputs: [INVALID_BUFFER; 2],
                    imm: 1,
                    tensors: [dn, INVALID_TENSOR, INVALID_TENSOR],
                    grid: [0, 1, 1],
                });
                continue;
            }

            let router =
                self.place_quant("router", &a.tensor("router", l, 0), TensorRole::QuantMatrix)?;
            ops.push(Op {
                kind: OpKind::MoeRoute,
                layer: l as u16,
                kernel: 0,
                inputs: [0, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                outputs: [3, INVALID_BUFFER],
                // The flag that changes the math, carried in the artifact
                // rather than assumed by the runtime.
                imm: a.behaviour.norm_topk_prob as u32,
                tensors: [n2, router, INVALID_TENSOR],
                grid: [0, 1, 1],
            });

            let g = self.place_expert_stack(l, "gate")?;
            let u = self.place_expert_stack(l, "up")?;
            let dn = self.place_expert_stack(l, "down")?;
            // Record where each expert's nine slices live, so streaming
            // can gather one expert in a single read instead of
            // recomputing three strides per fetch.
            self.index_experts(l, [g, u, dn]);
            ops.push(Op {
                kind: OpKind::MoeExpert,
                layer: l as u16,
                kernel: 0,
                inputs: [3, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
                outputs: [0, INVALID_BUFFER],
                imm: a.n_active as u32,
                tensors: [g, u, dn],
                grid: [0, 1, 1],
            });
        }

        let fnorm = self.place_norm(&a.names["final_norm"].clone())?;
        // Gemma and others tie the output projection to the embedding
        // matrix and ship no `lm_head`. Placing the embedding again under
        // the lm_head key would duplicate it on disk -- for Gemma-2B that
        // is an extra 500 MB -- so the same tensor is referenced twice
        // and `place_quant` deduplicates by name.
        let head_name = if a.behaviour.tied_embeddings {
            a.names["embed"].clone()
        } else {
            a.names["lm_head"].clone()
        };
        let head = self.place_quant("lm_head", &head_name, TensorRole::QuantTable)?;
        ops.push(Op {
            kind: OpKind::LmHead,
            layer: 0,
            kernel: 0,
            inputs: [0, INVALID_BUFFER, INVALID_BUFFER, INVALID_BUFFER],
            outputs: [4, INVALID_BUFFER],
            imm: 0,
            tensors: [fnorm, head, INVALID_TENSOR],
            grid: [0, 1, 1],
        });

        Ok(ops)
    }

    /// Record the per-expert byte ranges for one layer.
    ///
    /// An ExpertStack packs every expert of one projection contiguously,
    /// so expert `e` occupies a uniform slice of each of the three
    /// regions. Dividing by `n_experts` is exact: the compiler always
    /// records rows-per-expert, whichever layout the checkpoint used.
    fn index_experts(&mut self, layer: usize, stacks: [TensorId; 3]) {
        let ne = self.arch.n_experts as u64;
        if ne == 0 {
            return; // dense: nothing to stream per expert
        }
        if self.expert_index.len() < (layer + 1) * ne as usize {
            self.expert_index
                .resize((layer + 1) * ne as usize, ExpertEntry::default());
        }
        for e in 0..ne {
            let mut entry = ExpertEntry::default();
            for (p, &tid) in stacks.iter().enumerate() {
                let t = &self.tensors[tid as usize];
                // Each region divides evenly across experts; a region
                // that is absent (len 0) stays absent.
                for (k, (off, len)) in [
                    (t.data_offset, t.data_len),
                    (t.scales_offset, t.scales_len),
                    (t.biases_offset, t.biases_len),
                ]
                .into_iter()
                .enumerate()
                {
                    entry.slices[p * 3 + k] = if len == 0 {
                        ExpertSlice { offset: 0, len: 0 }
                    } else {
                        let per = len / ne;
                        ExpertSlice {
                            offset: off + e * per,
                            len: per,
                        }
                    };
                }
            }
            self.expert_index[layer * ne as usize + e as usize] = entry;
        }
    }

    /// Attach a compiled tokenizer section.
    pub fn set_tokenizer(&mut self, t: Vec<u8>) {
        self.tokenizer = t;
    }

    /// The per-expert index, empty for a dense model.
    pub fn expert_index(&self) -> &[ExpertEntry] {
        &self.expert_index
    }

    pub fn weights_len(&self) -> u64 {
        self.cursor
    }
    pub fn tensors(&self) -> &[TensorDesc] {
        &self.tensors
    }

    /// Write the artifact.
    pub fn write(&self, path: &str, ops: &[Op], max_seq: u32) -> Result<Header, String> {
        let a = self.arch;
        let mut f = std::fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;

        let mut cursor = SECTION_ALIGN;
        let sec = |len: u64, cursor: &mut u64| -> SectionRef {
            let r = SectionRef {
                offset: *cursor,
                len,
            };
            *cursor += len.div_ceil(SECTION_ALIGN).max(1) * SECTION_ALIGN;
            r
        };

        // Memory plan, computed here so the runtime allocates once.
        let kv_elem = 2u64;
        let shape = ModelShape {
            n_layers: a.n_layers as u32,
            d_model: a.d_model as u32,
            n_heads: a.n_heads as u32,
            n_kv_heads: a.n_kv_heads as u32,
            head_dim: a.head_dim as u32,
            ffn_dim: a.ffn_dim as u32,
            vocab_size: a.vocab_size as u32,
            max_seq_len: max_seq,
            window: a.window,
            sliding_period: a.sliding_period,
            attn_scalar: a.behaviour.attn_scalar,
            attn_softcap: a.behaviour.attn_softcap,
            final_softcap: a.behaviour.final_softcap,
            quant_group: a.group_size as u32,
            n_experts: a.n_experts as u32,
            n_experts_active: if a.expert_layout == ExpertLayout::Dense {
                0
            } else {
                a.n_active as u32
            },
            rope_theta: a.behaviour.rope_theta,
            rms_eps: a.behaviour.rms_eps,
        };
        let kv_bytes = shape.kv_bytes_per_token(kv_elem) * max_seq as u64;
        let activation_bytes = (a.d_model * 8 + a.ffn_dim * 8 + a.vocab_size * 4) as u64;
        let arena = kv_bytes + activation_bytes;
        let plan = MemoryPlan {
            arena_bytes: arena,
            kv_bytes,
            mapped_weight_bytes: self.cursor,
            // Only the active experts need to be resident, which is the
            // whole reason a model can exceed memory.
            peak_resident_bytes: arena + a.expert_bytes_per_token() / a.n_layers as u64 * 2,
            n_buffers: 0,
            n_arenas: MemoryPlan::arenas_needed(self.cursor + arena, DEFAULT_MAX_BUFFER_BYTES)
                .max(1),
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
        };

        let plan_bytes = core::mem::size_of::<MemoryPlan>() as u64;
        let tape_bytes = (core::mem::size_of::<TapeHeader>() + std::mem::size_of_val(ops)) as u64;
        let table_bytes = (self.tensors.len() * core::mem::size_of::<TensorDesc>()) as u64;

        let s_plan = sec(plan_bytes, &mut cursor);
        let s_tape = sec(tape_bytes, &mut cursor);
        let s_table = sec(table_bytes, &mut cursor);
        // The expert index comes before the weights so a reader can map
        // it without pulling in 17 GB.
        let index_bytes = (self.expert_index.len() * core::mem::size_of::<ExpertEntry>()) as u64;
        let s_index = sec(index_bytes, &mut cursor);
        let s_tok = sec(self.tokenizer.len() as u64, &mut cursor);
        let s_weights = sec(self.cursor, &mut cursor);

        let header = Header {
            magic: MAGIC,
            format_version: FORMAT_VERSION,
            attn: if a.n_kv_heads < a.n_heads {
                AttnKind::Gqa
            } else {
                AttnKind::Mha
            },
            quant: QuantScheme::Q4Outlier, // MLX affine: nibble*scale + bias
            shape,
            memory_plan: s_plan,
            tape: s_tape,
            tensor_table: s_table,
            weights: s_weights,
            expert_index: s_index,
            tokenizer: s_tok,
            metadata: SectionRef { offset: 0, len: 0 },
            content_digest: [0u8; 32],
            // Behavioural facts that change the arithmetic. Recorded
            // here so the runtime never has to ask what family a model
            // belongs to.
            flags: {
                use zeru_format::header::flags as f;
                let b = &self.arch.behaviour;
                (if b.norm_weight_offset_one {
                    f::NORM_OFFSET_ONE
                } else {
                    0
                }) | (if b.scale_embeddings {
                    f::SCALE_EMBEDDINGS
                } else {
                    0
                }) | (if b.tied_embeddings {
                    f::TIED_EMBEDDINGS
                } else {
                    0
                }) | (if b.gelu_activation {
                    f::GELU_ACTIVATION
                } else {
                    0
                }) | (if b.attn_bias { f::ATTN_BIAS } else { 0 })
                    | (if b.sandwich_norms {
                        f::SANDWICH_NORMS
                    } else {
                        0
                    })
            },
            _reserved: [0u8; 12],
        };

        let wr = |f: &mut std::fs::File, at: u64, bytes: &[u8]| -> Result<(), String> {
            f.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
            f.write_all(bytes).map_err(|e| e.to_string())
        };

        // SAFETY: MemoryPlan is repr(C) and entirely POD.
        let pb: [u8; core::mem::size_of::<MemoryPlan>()] =
            unsafe { core::mem::transmute_copy(&plan) };
        wr(&mut f, s_plan.offset, &pb)?;

        let th = TapeHeader {
            n_ops: ops.len() as u32,
            decode_entry: 1,
        };
        // SAFETY: TapeHeader is repr(C) POD.
        let thb: [u8; core::mem::size_of::<TapeHeader>()] =
            unsafe { core::mem::transmute_copy(&th) };
        wr(&mut f, s_tape.offset, &thb)?;
        let mut tape_blob = Vec::with_capacity(std::mem::size_of_val(ops));
        for op in ops {
            // SAFETY: Op is repr(C) POD.
            let b: [u8; core::mem::size_of::<Op>()] = unsafe { core::mem::transmute_copy(op) };
            tape_blob.extend_from_slice(&b);
        }
        wr(&mut f, s_tape.offset + thb.len() as u64, &tape_blob)?;

        let mut table_blob = Vec::with_capacity(table_bytes as usize);
        for td in &self.tensors {
            // SAFETY: TensorDesc is repr(C) POD.
            let b: [u8; core::mem::size_of::<TensorDesc>()] =
                unsafe { core::mem::transmute_copy(td) };
            table_blob.extend_from_slice(&b);
        }
        wr(&mut f, s_table.offset, &table_blob)?;

        // The tokenizer, so a server needs no Python and no checkpoint
        // directory beside the artifact.
        if !self.tokenizer.is_empty() {
            wr(&mut f, s_tok.offset, &self.tokenizer)?;
        }

        // Per-expert byte ranges, so streaming gathers an expert in one
        // read rather than recomputing strides per fetch.
        if !self.expert_index.is_empty() {
            let mut idx_blob = Vec::with_capacity(index_bytes as usize);
            for ee in &self.expert_index {
                // SAFETY: ExpertEntry is repr(C) POD.
                let b: [u8; core::mem::size_of::<ExpertEntry>()] =
                    unsafe { core::mem::transmute_copy(ee) };
                idx_blob.extend_from_slice(&b);
            }
            wr(&mut f, s_index.offset, &idx_blob)?;
        }

        // Weights, copied in the order the compiler placed them.
        //
        // BF16 scales and biases are converted to F16 on the way: the
        // kernels read `__half`, and a BF16 tensor read as F16 is NaN for
        // most values.
        // Quantising a tensor produces three parts from one source, so
        // the result is cached rather than computed three times: a
        // 32000x2048 embedding is 65M values.
        let mut quantised: Option<(String, crate::quant::Quantised)> = None;

        for (name, off, part) in &self.copies {
            // info_of, so a `#start:end` name yields the slice's own
            // shape and byte range -- the quantiser below reads
            // `shape[0]` as the row count and the plain copy reads
            // start..end, and both must see the slice rather than the
            // fused tensor it came from.
            let info = self
                .info_of(name)
                .ok_or_else(|| format!("missing tensor '{name}' at write time"))?;

            if *part != Part::Copy {
                if quantised.as_ref().map(|(n, _)| n != name).unwrap_or(true) {
                    let vals = read_as_f32(self.st, name)?;
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    let q = crate::quant::quantise(
                        &vals,
                        rows,
                        cols,
                        crate::quant::Scheme {
                            bits: self.arch.bits as u32,
                            group_size: self.arch.group_size,
                        },
                    )?;
                    quantised = Some((name.clone(), q));
                }
                let (_, q) = quantised.as_ref().expect("just computed");
                let bytes: &[u8] = match part {
                    Part::QuantWeight => unsafe {
                        core::slice::from_raw_parts(
                            q.weight.as_ptr() as *const u8,
                            q.weight.len() * 4,
                        )
                    },
                    Part::QuantScales => unsafe {
                        core::slice::from_raw_parts(
                            q.scales.as_ptr() as *const u8,
                            q.scales.len() * 2,
                        )
                    },
                    _ => unsafe {
                        core::slice::from_raw_parts(
                            q.biases.as_ptr() as *const u8,
                            q.biases.len() * 2,
                        )
                    },
                };
                wr(&mut f, s_weights.offset + off, bytes)?;
                continue;
            }

            // A fused name copies only its own rows. `info` already
            // holds the slice's byte range, so the offsets below are
            // relative to the tensor the name resolves to.
            let (base, range) = split_range(name);
            let whole = self.st.info(&base).expect("resolved above");
            let (lo, hi) = (info.start - whole.start, info.end - whole.start);
            let sliced = |b: &[u8]| -> Vec<u8> {
                if range.is_some() {
                    b[lo.min(b.len())..hi.min(b.len())].to_vec()
                } else {
                    b.to_vec()
                }
            };

            if info.dtype == Dtype::BF16 {
                let src: Vec<u16> = self.st.typed(&base, Dtype::BF16)?;
                let conv: Vec<u16> = src.into_iter().map(bf16_to_f16).collect();
                let all: &[u8] = unsafe {
                    core::slice::from_raw_parts(conv.as_ptr() as *const u8, conv.len() * 2)
                };
                wr(&mut f, s_weights.offset + off, &sliced(all))?;
            } else {
                let src = self.st.bytes(&base)?;
                wr(&mut f, s_weights.offset + off, &sliced(src))?;
            }
        }

        // Pad so the last section is fully backed.
        f.seek(SeekFrom::Start(cursor.saturating_sub(1)))
            .map_err(|e| e.to_string())?;
        f.write_all(&[0u8]).map_err(|e| e.to_string())?;

        // Header last: a torn write then leaves a bad magic rather than a
        // valid header pointing at absent data.
        // SAFETY: Header is repr(C) POD.
        let hb: [u8; core::mem::size_of::<Header>()] =
            unsafe { core::mem::transmute_copy(&header) };
        wr(&mut f, 0, &hb)?;
        f.write_all(&vec![0u8; HEADER_SIZE - hb.len()])
            .map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;

        Ok(header)
    }
}

/// Dtype helper so callers do not need the safetensors module directly.
pub fn is_quantised(st: &SafeTensors, base: &str) -> bool {
    st.info(&format!("{base}.scales")).is_some()
        && st
            .info(&format!("{base}.weight"))
            .map(|t| t.dtype == Dtype::U32)
            .unwrap_or(false)
}

/// Read a tensor as f32, whatever it is stored as.
/// Split a possibly-fused name into the tensor and a row range.
///
/// Phi-3 and several other families ship one `qkv_proj` where Llama
/// ships three, and one `gate_up_proj` where it ships two. The halves
/// are contiguous row ranges of the fused tensor, so a name may carry
/// `#start:end` and everything downstream reads that slice as if it
/// were a tensor of its own.
pub fn split_range(name: &str) -> (String, Option<(usize, usize)>) {
    let Some((base, rest)) = name.split_once('#') else {
        return (name.to_string(), None);
    };
    // Callers append `.weight`, `.scales` and `.biases` to a base
    // name, so the range sits in the middle: `qkv_proj#0:3072.weight`.
    // The suffix goes back onto the base, which is what the checkpoint
    // actually holds.
    let (range, suffix) = match rest.find('.') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let base = format!("{base}{suffix}");
    match range.split_once(':') {
        Some((a, b)) => match (a.parse(), b.parse()) {
            (Ok(x), Ok(y)) => (base, Some((x, y))),
            _ => (base, None),
        },
        None => (base, None),
    }
}

fn read_as_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>, String> {
    let (name, range) = split_range(name);
    let name = name.as_str();
    let info = st.info(name).ok_or_else(|| format!("missing '{name}'"))?;
    let all: Vec<f32> = match info.dtype {
        Dtype::BF16 => st
            .typed::<u16>(name, Dtype::BF16)?
            .iter()
            .map(|&b| crate::quant::bf16_to_f32(b))
            .collect(),
        Dtype::F16 => st
            .typed::<u16>(name, Dtype::F16)?
            .iter()
            .map(|&b| crate::quant::f16_to_f32(b))
            .collect(),
        Dtype::F32 => st.typed::<f32>(name, Dtype::F32)?,
        d => return Err(format!("'{name}' is {d:?}; cannot quantise it")),
    };
    let cols = info.shape.last().copied().unwrap_or(1);
    Ok(match range {
        Some((a, b)) => {
            let (lo, hi) = (a * cols, (b * cols).min(all.len()));
            if lo < hi {
                all[lo..hi].to_vec()
            } else {
                return Err(format!("'{name}' has no rows {a}..{b}"));
            }
        }
        None => all,
    })
}
