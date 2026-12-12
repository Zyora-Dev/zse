//! Loading an artifact and running a decode step on the CPU.

use crate::kernels::*;
use zeru_format::tape::{OpKind, TensorDesc};
use zeru_format::Header;
use zeru_runtime::map::Artifact;

/// One quantised matrix, resolved to slices of the mapped weights.
struct Mat<'a> {
    words: &'a [u32],
    scales: &'a [u16],
    biases: &'a [u16],
    rows: usize,
    cols: usize,
}

impl<'a> Mat<'a> {
    /// Multiply by one activation vector: `out[r] = row_r . x`.
    /// Multiply by one activation vector: `out[r] = row_r . x`.
    ///
    /// Rows are independent, so the work splits across cores with no
    /// coordination: each thread owns a contiguous slice of `out` and
    /// reads the same mapped weights. `std::thread::scope` lets those
    /// threads borrow `self` and `x` without an Arc, and without a
    /// dependency -- a thread pool would be faster for the very small
    /// matrices, but spawning is cheap next to a 10 MB weight read and
    /// this keeps the crate at zero dependencies.
    fn matvec(
        &self,
        x: &[f32],
        group: usize,
        out: &mut [f32],
        pool: &crate::pool::Pool,
        // Only the aarch64 path reads this; x86 has no vdotq_s32
        // equivalent wired yet and takes the float route regardless.
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] int8: bool,
    ) {
        let wpr = self.cols / 8;
        let gpr = self.cols / group;

        // Below this the coordination costs more than it saves.
        let threads = pool.workers();
        if threads <= 1 || self.rows < 64 {
            for r in 0..self.rows {
                out[r] = q4_dot(
                    &self.words[r * wpr..(r + 1) * wpr],
                    &self.scales[r * gpr..(r + 1) * gpr],
                    &self.biases[r * gpr..(r + 1) * gpr],
                    x,
                    group,
                );
            }
            return;
        }

        // The output is split by worker index. Each writes a disjoint
        // slice, so the raw pointer below is never aliased -- which is
        // what lets the pool take a plain Fn rather than a FnMut.
        let rows = self.rows;
        let per = rows.div_ceil(threads);
        let (words, scales, biases) = (self.words, self.scales, self.biases);
        let out_ptr = out.as_mut_ptr() as usize;

        // Quantise the activation once per matvec when the integer
        // path is on. It costs O(cols) against the matvec's
        // O(rows*cols), so it disappears.
        #[cfg(target_arch = "aarch64")]
        let xq = if int8 { Some(quantise_act(x)) } else { None };

        pool.run(|wi, n| {
            let per = rows.div_ceil(n);
            let lo = wi * per;
            let hi = (lo + per).min(rows);
            // Four rows per pass where the target has a kernel for
            // it: the activation is loaded once for all four rather
            // than once each. Eight was measured too -- 14.5 tok/s
            // against four's 16.0 -- so the eight accumulators plus
            // the activation and masks spill AVX2's sixteen ymm
            // registers.
            let mut r = lo;
            while r + 4 <= hi {
                let rows = [
                    (
                        &words[r * wpr..(r + 1) * wpr],
                        &scales[r * gpr..(r + 1) * gpr],
                        &biases[r * gpr..(r + 1) * gpr],
                    ),
                    (
                        &words[(r + 1) * wpr..(r + 2) * wpr],
                        &scales[(r + 1) * gpr..(r + 2) * gpr],
                        &biases[(r + 1) * gpr..(r + 2) * gpr],
                    ),
                    (
                        &words[(r + 2) * wpr..(r + 3) * wpr],
                        &scales[(r + 2) * gpr..(r + 3) * gpr],
                        &biases[(r + 2) * gpr..(r + 3) * gpr],
                    ),
                    (
                        &words[(r + 3) * wpr..(r + 4) * wpr],
                        &scales[(r + 3) * gpr..(r + 4) * gpr],
                        &biases[(r + 3) * gpr..(r + 4) * gpr],
                    ),
                ];
                match q4_dot4(rows, x, group) {
                    Some(v) => {
                        for (k, val) in v.iter().enumerate() {
                            // SAFETY: r+k < hi <= rows <= out.len(),
                            // and worker wi owns rows lo..hi alone.
                            unsafe { *(out_ptr as *mut f32).add(r + k) = *val };
                        }
                        r += 4;
                    }
                    None => break,
                }
            }

            for r in r..hi {
                #[cfg(target_arch = "aarch64")]
                if let Some(qa) = xq.as_ref() {
                    let v = q4_dot_i8(
                        &words[r * wpr..(r + 1) * wpr],
                        &scales[r * gpr..(r + 1) * gpr],
                        &biases[r * gpr..(r + 1) * gpr],
                        qa,
                        group,
                    );
                    // SAFETY: as below -- worker wi owns rows lo..hi.
                    unsafe { *(out_ptr as *mut f32).add(r) = v };
                    continue;
                }
                let v = q4_dot(
                    &words[r * wpr..(r + 1) * wpr],
                    &scales[r * gpr..(r + 1) * gpr],
                    &biases[r * gpr..(r + 1) * gpr],
                    x,
                    group,
                );
                // SAFETY: worker wi owns rows lo..hi exclusively, and
                // hi <= rows <= out.len(), so no two workers write the
                // same element and none writes past the end.
                unsafe { *(out_ptr as *mut f32).add(r) = v };
            }
        });
        let _ = per;
    }
}

/// Per-layer weight handles, resolved once at load.
struct Layer {
    norm1: usize,
    norm2: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    gate: usize,
    up: usize,
    down: usize,
    /// Gemma norms the attention and FFN outputs as well as the inputs.
    post_attn: Option<usize>,
    /// Gemma's pre- and post-feedforward norms. They arrive on a
    /// Prefetch with imm==3 and are separate from norm2, which stays
    /// the attention-output norm under sandwich norms.
    pre_ffn: Option<usize>,
    post_ffn: Option<usize>,
    /// Learned additive biases on q/k/v. Qwen2 has them; most families
    /// do not. They ride on a Prefetch with imm==2 because AttnQkv's
    /// three tensor slots are already spent on norm1, q and k.
    bias_q: Option<usize>,
    bias_k: Option<usize>,
    bias_v: Option<usize>,
}

pub struct Model {
    art: Artifact,
    layers: Vec<Layer>,
    embed: usize,
    final_norm: usize,
    head: usize,
    /// KV cache, [layer][pos][kv_head * head_dim], f32 for simplicity:
    /// the GPU backends page f16, but a CPU run is small enough that
    /// the memory is not the constraint and f32 avoids a conversion in
    /// the inner loop.
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pos: usize,
    /// Worker threads for the row split.
    ///
    /// Measured on an M5, qwen2-0.5B: 9.6 tok/s at 1 thread, 17.7 at
    /// 2, 27.1 at 4, 27.9 at 8. It stops scaling at 4 because threads
    /// are spawned per matvec -- 24 layers x ~6 matmuls is 144 spawns
    /// a token -- and past that the spawn cost dominates the work.
    /// gemma2, whose matrices are larger, keeps scaling: 1.9 -> 6.0 ->
    /// 7.4. A persistent pool would lift the small-matrix case; this
    /// does not have one yet.
    ///
    /// ZERU_CPU_THREADS overrides; 1 disables the split entirely.
    pool: crate::pool::Pool,
    /// Integer dot product: nibbles against int8 activations, which
    /// lets vdotq_s32 do sixteen multiply-accumulates per instruction.
    /// Off by default -- it trades a little accuracy for speed, and
    /// the float path matches the GPU backends exactly.
    int8: bool,
}

impl Model {
    pub fn open(path: &str) -> Result<Self, String> {
        let art = Artifact::open(path).map_err(|e| format!("{e:?}"))?;
        let h = *art.header();
        let s = h.shape;

        let table = art
            .section(h.tensor_table)
            .ok_or("tensor table out of range")?;
        let n_tensors = table.len() / core::mem::size_of::<TensorDesc>();

        // Walk the tape, following the same structure binding.rs uses
        // on Metal: AttnQkv carries norm1/q/k, AttnCore carries v,
        // AttnOut carries o and the post-attention norm, FfnDense
        // carries norm2/gate/up, and a Prefetch with imm==1 carries
        // the dense down projection because no op has a spare slot.
        //
        // Writing this from scratch is how the first attempt read a
        // 24-layer model as 169 layers: the tape is the authority and
        // there is exactly one correct way to read it.
        let mut layers: Vec<Layer> = Vec::new();
        let (mut embed, mut final_norm, mut head) = (usize::MAX, usize::MAX, usize::MAX);
        let mut pending: Vec<(usize, usize, usize)> = Vec::new(); // norm1, q, k
        let mut cur_v: usize = usize::MAX;
        let mut pend_ffn_norms: (Option<usize>, Option<usize>) = (None, None);
        let mut pend_bias: (Option<usize>, Option<usize>, Option<usize>) = (None, None, None);

        let id = |raw: u32| -> Option<usize> {
            if raw == zeru_format::tape::INVALID_TENSOR {
                None
            } else {
                let i = raw as usize;
                if i < n_tensors {
                    Some(i)
                } else {
                    None
                }
            }
        };

        for op in art.ops() {
            match op.kind {
                OpKind::Embed => embed = id(op.tensors[0]).unwrap_or(usize::MAX),
                OpKind::AttnQkv => pending.push((
                    id(op.tensors[0]).unwrap_or(usize::MAX),
                    id(op.tensors[1]).unwrap_or(usize::MAX),
                    id(op.tensors[2]).unwrap_or(usize::MAX),
                )),
                OpKind::AttnCore => cur_v = id(op.tensors[0]).unwrap_or(usize::MAX),
                OpKind::AttnOut => {
                    if let Some((n1, q, k)) = pending.pop() {
                        layers.push(Layer {
                            norm1: n1,
                            q,
                            k,
                            v: cur_v,
                            o: id(op.tensors[0]).unwrap_or(usize::MAX),
                            norm2: usize::MAX,
                            gate: usize::MAX,
                            up: usize::MAX,
                            down: usize::MAX,
                            post_attn: id(op.tensors[1]),
                            pre_ffn: None,
                            post_ffn: None,
                            bias_q: pend_bias.0,
                            bias_k: pend_bias.1,
                            bias_v: pend_bias.2,
                        });
                        pend_bias = (None, None, None);
                    }
                }
                OpKind::FfnDense => {
                    if let Some(l) = layers.last_mut() {
                        l.norm2 = id(op.tensors[0]).unwrap_or(usize::MAX);
                        l.gate = id(op.tensors[1]).unwrap_or(usize::MAX);
                        l.up = id(op.tensors[2]).unwrap_or(usize::MAX);
                        // These are separate from norm2: under
                        // sandwich norms norm2 norms the ATTENTION
                        // output, and pre_ffn norms the residual that
                        // feeds the MLP. Overwriting norm2 with
                        // pre_ffn made gemma2 fluent and wrong.
                        l.pre_ffn = pend_ffn_norms.0;
                        l.post_ffn = pend_ffn_norms.1;
                        pend_ffn_norms = (None, None);
                    }
                }
                OpKind::Prefetch if op.imm == 2 => {
                    pend_bias = (id(op.tensors[0]), id(op.tensors[1]), id(op.tensors[2]));
                }
                OpKind::Prefetch if op.imm == 3 => {
                    pend_ffn_norms = (id(op.tensors[0]), id(op.tensors[1]));
                }
                OpKind::Prefetch if op.imm == 1 => {
                    if let Some(l) = layers.last_mut() {
                        l.down = id(op.tensors[0]).unwrap_or(usize::MAX);
                    }
                }
                OpKind::LmHead => {
                    final_norm = id(op.tensors[0]).unwrap_or(usize::MAX);
                    head = id(op.tensors[1]).unwrap_or(usize::MAX);
                }
                _ => {}
            }
        }

        // MoE needs a router and per-expert weights, which this
        // backend does not implement yet. Refusing is better than the
        // panic a missing expert tensor produces deep in a kernel.
        if s.n_experts > 0 {
            return Err(format!(
                "this model is MoE ({} experts) and the CPU backend is dense-only",
                s.n_experts
            ));
        }
        if layers.len() != s.n_layers as usize {
            return Err(format!(
                "tape has {} layers, header says {}",
                layers.len(),
                s.n_layers
            ));
        }

        let kvdim = s.n_kv_heads as usize * s.head_dim as usize;
        let ctx = s.max_seq_len as usize;
        let k_cache = (0..s.n_layers).map(|_| vec![0.0f32; ctx * kvdim]).collect();
        let v_cache = (0..s.n_layers).map(|_| vec![0.0f32; ctx * kvdim]).collect();

        Ok(Model {
            art,
            layers,
            embed,
            final_norm,
            head,
            k_cache,
            v_cache,
            pos: 0,
            pool: crate::pool::Pool::new(
                std::env::var("ZERU_CPU_THREADS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .or_else(|| {
                        // Capped at 8. Threads are spawned per matvec, so
                        // on a small model the spawn cost overtakes the
                        // work past that: qwen2-0.5B measures 52.1 tok/s
                        // at 4 threads, 43.1 at 6 and 45.1 at 8, while
                        // gemma2-2b still climbs to 14.0 at 8 because its
                        // matrices are larger. 8 is the compromise until
                        // there is a persistent pool.
                        std::thread::available_parallelism()
                            .ok()
                            .map(|n| n.get().min(8))
                    })
                    .unwrap_or(1)
                    .max(1),
            ),
            int8: std::env::var("ZERU_CPU_INT8").is_ok(),
        })
    }

    pub fn header(&self) -> &Header {
        self.art.header()
    }

    fn desc(&self, id: usize) -> TensorDesc {
        let table = self
            .art
            .section(self.art.header().tensor_table)
            .expect("table");
        // SAFETY: id was range-checked at load against the table length.
        unsafe {
            core::ptr::read_unaligned(
                table.as_ptr().add(id * core::mem::size_of::<TensorDesc>()) as *const TensorDesc
            )
        }
    }

    /// Resolve a tensor id to typed slices of the mapped weights.
    fn mat(&self, id: usize) -> Mat<'_> {
        let d = self.desc(id);
        let w = self
            .art
            .section(self.art.header().weights)
            .expect("weights");
        // SAFETY: offsets and lengths were validated when the artifact
        // was opened; the mapping outlives the returned slices.
        unsafe {
            Mat {
                words: core::slice::from_raw_parts(
                    w.as_ptr().add(d.data_offset as usize) as *const u32,
                    d.data_len as usize / 4,
                ),
                scales: core::slice::from_raw_parts(
                    w.as_ptr().add(d.scales_offset as usize) as *const u16,
                    d.scales_len as usize / 2,
                ),
                biases: core::slice::from_raw_parts(
                    w.as_ptr().add(d.biases_offset as usize) as *const u16,
                    d.biases_len as usize / 2,
                ),
                rows: d.rows as usize,
                cols: d.cols as usize,
            }
        }
    }

    /// An f16 vector of weights, for norms.
    fn vecf16(&self, id: usize) -> &[u16] {
        let d = self.desc(id);
        let w = self
            .art
            .section(self.art.header().weights)
            .expect("weights");
        // SAFETY: as above.
        unsafe {
            core::slice::from_raw_parts(
                w.as_ptr().add(d.data_offset as usize) as *const u16,
                d.data_len as usize / 2,
            )
        }
    }
}

impl Model {
    /// One decode step: token in, logits out.
    ///
    /// Mirrors the Metal and CUDA step exactly -- norm, qkv, rope, kv
    /// append, attention, o_proj, residual, norm, ffn, residual -- so
    /// the three backends agree token for token on the same artifact.
    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let h = *self.art.header();
        let s = h.shape;
        let (dm, hd) = (s.d_model as usize, s.head_dim as usize);
        let (nh, nkv) = (s.n_heads as usize, s.n_kv_heads as usize);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let ffn = s.ffn_dim as usize;
        let group = s.quant_group.max(1) as usize;
        let eps = s.rms_eps;
        let offset_one = h.flags & zeru_format::header::flags::NORM_OFFSET_ONE != 0;
        let gelu = h.flags & zeru_format::header::flags::GELU_ACTIVATION != 0;
        let sandwich = h.flags & zeru_format::header::flags::SANDWICH_NORMS != 0;
        let pos = self.pos;

        // --- embedding -------------------------------------------
        let mut x = vec![0.0f32; dm];
        {
            let e = self.mat(self.embed);
            let wpr = e.cols / 8;
            let gpr = e.cols / group;
            let row = token as usize;
            let words = &e.words[row * wpr..(row + 1) * wpr];
            let sc = &e.scales[row * gpr..(row + 1) * gpr];
            let bi = &e.biases[row * gpr..(row + 1) * gpr];
            for (g, chunk) in words.chunks(group / 8).enumerate() {
                let sv = f16_to_f32(sc[g]);
                let bv = f16_to_f32(bi[g]);
                for (wi, &w) in chunk.iter().enumerate() {
                    let base = (g * (group / 8) + wi) * 8;
                    for k in 0..8 {
                        x[base + k] = ((w >> (4 * k)) & 0xF) as f32 * sv + bv;
                    }
                }
            }
            // Gemma scales the embedding by sqrt(d_model); the flag
            // says whether to, since the value is derivable but the
            // decision is not.
            if h.flags & zeru_format::header::flags::SCALE_EMBEDDINGS != 0 {
                // Rounded to bf16 before use, as both GPU backends do:
                // the reference implementation stores this constant at
                // bf16 precision and the full-precision sqrt drifts.
                let sc = {
                    let v = (dm as f32).sqrt();
                    let b = v.to_bits();
                    let lsb = (b >> 16) & 1;
                    f32::from_bits((b + 0x7fff + lsb) & 0xffff_0000)
                };
                for v in x.iter_mut() {
                    *v *= sc;
                }
            }
        }

        let mut xn = vec![0.0f32; dm];
        let mut qb = vec![0.0f32; qdim];
        let mut kb = vec![0.0f32; kvdim];
        let mut vb = vec![0.0f32; kvdim];
        let mut ao = vec![0.0f32; qdim];
        let mut proj = vec![0.0f32; dm];
        let mut gate = vec![0.0f32; ffn];
        let mut up = vec![0.0f32; ffn];
        let mut act = vec![0.0f32; ffn];

        // ZERU_CPU_STAGE=<name> prints the first eight values of a
        // layer-0 buffer and exits, matching ZERU_SERVE_STAGE on the
        // Metal side so the two can be diffed stage by stage.
        let stage = std::env::var("ZERU_CPU_STAGE").unwrap_or_default();
        macro_rules! dump {
            ($nm:literal, $buf:expr) => {
                if stage == $nm {
                    let n = $buf.len().min(8);
                    eprintln!("  {:<10} {:?}", $nm, &$buf[..n]);
                    std::process::exit(0);
                }
            };
        }
        dump!("embed", x);

        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            let (norm1, q, k, v, o) = (l.norm1, l.q, l.k, l.v, l.o);
            let (norm2, gt, upi, dn) = (l.norm2, l.gate, l.up, l.down);
            let (post_attn, pre_ffn, post_ffn) = (l.post_attn, l.pre_ffn, l.post_ffn);

            rmsnorm(&x, self.vecf16(norm1), eps, offset_one, &mut xn);

            if li == 0 {
                dump!("norm1", xn);
            }
            self.mat(q)
                .matvec(&xn, group, &mut qb, &self.pool, self.int8);
            self.mat(k)
                .matvec(&xn, group, &mut kb, &self.pool, self.int8);
            self.mat(v)
                .matvec(&xn, group, &mut vb, &self.pool, self.int8);
            // Additive bias, where the family has one.
            for (bid, buf) in [
                (self.layers[li].bias_q, &mut qb),
                (self.layers[li].bias_k, &mut kb),
                (self.layers[li].bias_v, &mut vb),
            ] {
                if let Some(b) = bid {
                    let bv = self.vecf16(b);
                    for (i, v) in buf.iter_mut().enumerate() {
                        *v += f16_to_f32(bv[i]);
                    }
                }
            }
            if li == 0 {
                dump!("q", qb);
                dump!("k", kb);
                dump!("v", vb);
            }

            for hh in 0..nh {
                rope(&mut qb[hh * hd..(hh + 1) * hd], hd, pos, s.rope_theta);
            }
            for hh in 0..nkv {
                rope(&mut kb[hh * hd..(hh + 1) * hd], hd, pos, s.rope_theta);
            }

            if li == 0 {
                dump!("rope_q", qb);
                dump!("rope_k", kb);
            }
            self.k_cache[li][pos * kvdim..(pos + 1) * kvdim].copy_from_slice(&kb);
            self.v_cache[li][pos * kvdim..(pos + 1) * kvdim].copy_from_slice(&vb);

            // --- attention ---------------------------------------
            let window = if s.sliding_period == 0 {
                0
            } else if (li as u32 + 1) % s.sliding_period == 0 {
                0
            } else {
                s.window as usize
            };
            let first = if window != 0 && pos + 1 > window {
                pos + 1 - window
            } else {
                0
            };
            let scale = 1.0 / (s.attn_scalar).sqrt();
            let kvgroup = nh / nkv;
            let mut scores = vec![0.0f32; pos + 1 - first];

            for hh in 0..nh {
                let kvh = hh / kvgroup;
                let qh = &qb[hh * hd..(hh + 1) * hd];
                for (si, p) in (first..=pos).enumerate() {
                    let kv = &self.k_cache[li][p * kvdim + kvh * hd..p * kvdim + (kvh + 1) * hd];
                    let mut d = 0.0f32;
                    for i in 0..hd {
                        d += qh[i] * kv[i];
                    }
                    d *= scale;
                    if s.attn_softcap != 0.0 {
                        d = s.attn_softcap * (d / s.attn_softcap).tanh();
                    }
                    scores[si] = d;
                }
                softmax(&mut scores);
                let out = &mut ao[hh * hd..(hh + 1) * hd];
                for o in out.iter_mut() {
                    *o = 0.0;
                }
                for (si, p) in (first..=pos).enumerate() {
                    let vv = &self.v_cache[li][p * kvdim + kvh * hd..p * kvdim + (kvh + 1) * hd];
                    let w = scores[si];
                    for i in 0..hd {
                        out[i] += w * vv[i];
                    }
                }
            }

            if li == 0 {
                dump!("attn", ao);
            }
            self.mat(o)
                .matvec(&ao, group, &mut proj, &self.pool, self.int8);
            if sandwich {
                // Gemma norms the attention OUTPUT and adds that to the
                // residual, rather than norming the residual after. The
                // weight is norm2, not post_attn -- post_attn and
                // post_ffn carry the pre/post feedforward pair.
                let mut tmp = vec![0.0f32; dm];
                rmsnorm(&proj, self.vecf16(norm2), eps, offset_one, &mut tmp);
                for i in 0..dm {
                    x[i] += tmp[i];
                }
            } else {
                if let Some(pa) = post_attn {
                    let mut tmp = vec![0.0f32; dm];
                    rmsnorm(&proj, self.vecf16(pa), eps, offset_one, &mut tmp);
                    proj.copy_from_slice(&tmp);
                }
                for i in 0..dm {
                    x[i] += proj[i];
                }
            }

            // --- ffn ---------------------------------------------
            // Under sandwich norms the pre-feedforward weight is the
            // one carried in post_attn; otherwise norm2 is the FFN's
            // input norm and was not used above.
            let ffn_in_norm = if sandwich {
                pre_ffn.unwrap_or(norm2)
            } else {
                norm2
            };
            rmsnorm(&x, self.vecf16(ffn_in_norm), eps, offset_one, &mut xn);
            self.mat(gt)
                .matvec(&xn, group, &mut gate, &self.pool, self.int8);
            self.mat(upi)
                .matvec(&xn, group, &mut up, &self.pool, self.int8);
            act_mul(&gate, &up, gelu, &mut act);
            self.mat(dn)
                .matvec(&act, group, &mut proj, &self.pool, self.int8);
            if let Some(pf) = post_ffn {
                let mut tmp = vec![0.0f32; dm];
                rmsnorm(&proj, self.vecf16(pf), eps, offset_one, &mut tmp);
                proj.copy_from_slice(&tmp);
            }
            for i in 0..dm {
                x[i] += proj[i];
            }
        }

        rmsnorm(&x, self.vecf16(self.final_norm), eps, offset_one, &mut xn);
        let hm = self.mat(self.head);
        let mut logits = vec![0.0f32; hm.rows];
        hm.matvec(&xn, group, &mut logits, &self.pool, self.int8);
        if s.final_softcap != 0.0 {
            for v in logits.iter_mut() {
                *v = s.final_softcap * (*v / s.final_softcap).tanh();
            }
        }

        self.pos += 1;
        logits
    }

    /// Greedy decode: the argmax of the logits.
    pub fn greedy(&mut self, token: u32) -> u32 {
        let logits = self.step(token);
        let mut best = 0usize;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        best as u32
    }
}
