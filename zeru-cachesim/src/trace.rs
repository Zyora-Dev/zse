//! Routing traces: which experts each token activates, per layer.
//!
//! IMPORTANT: the generator here is a MODEL of MoE routing, not measured
//! data. It reproduces three properties the literature reports, because
//! those are what determine cache behaviour:
//!
//!   1. Skew. Expert selection is far from uniform; a minority of experts
//!      take a large share of tokens. Reported hit rates of ~42% from
//!      pinning top-N per layer only make sense under strong skew.
//!   2. Temporal locality. Consecutive tokens in one sequence reuse experts
//!      more than chance, since they share topic/context.
//!   3. Per-layer independence. Routing in layer 7 tells you little about
//!      layer 8; each layer has its own distribution.
//!
//! Swap `Trace::from_file` in once you have real traces from a real model.
//! Treat every number this produces as a prediction to be checked, not a
//! measurement.

/// One token's routing decision: the experts chosen at each layer.
pub struct Trace {
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_active: u32,
    /// Flat: token t, layer l -> experts[(t * n_layers + l) * n_active ..][..n_active]
    pub experts: Vec<u16>,
    pub n_tokens: u32,
}

impl Trace {
    pub fn experts_at(&self, token: u32, layer: u32) -> &[u16] {
        let base =
            ((token as usize * self.n_layers as usize) + layer as usize) * self.n_active as usize;
        &self.experts[base..base + self.n_active as usize]
    }

    /// Generate a synthetic trace with the stated properties.
    ///
    /// `skew`: Zipf exponent. 0.0 = uniform, 1.0 = strongly skewed.
    /// `locality`: probability a token reuses the previous token's expert
    ///             at a given layer rather than sampling fresh.
    pub fn synth(
        n_layers: u32,
        n_experts: u32,
        n_active: u32,
        n_tokens: u32,
        skew: f64,
        locality: f64,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);

        // Per-layer Zipf-ish popularity, with a different expert ordering per
        // layer so layers are independent.
        let mut layer_perm: Vec<Vec<u16>> = Vec::with_capacity(n_layers as usize);
        for l in 0..n_layers {
            let mut p: Vec<u16> = (0..n_experts as u16).collect();
            // Fisher-Yates with a layer-specific stream.
            let mut r = Rng::new(seed ^ (0x9E3779B97F4A7C15u64.wrapping_mul(l as u64 + 1)));
            for i in (1..p.len()).rev() {
                let j = (r.next_u64() % (i as u64 + 1)) as usize;
                p.swap(i, j);
            }
            layer_perm.push(p);
        }

        // Zipf weights over rank, shared across layers (permuted per layer).
        let weights: Vec<f64> = (0..n_experts)
            .map(|i| 1.0 / ((i + 1) as f64).powf(skew))
            .collect();
        let total: f64 = weights.iter().sum();
        let cdf: Vec<f64> = weights
            .iter()
            .scan(0.0, |acc, w| {
                *acc += w / total;
                Some(*acc)
            })
            .collect();

        let mut experts =
            Vec::with_capacity(n_tokens as usize * n_layers as usize * n_active as usize);
        let mut prev: Vec<Vec<u16>> = vec![Vec::new(); n_layers as usize];

        for _t in 0..n_tokens {
            for l in 0..n_layers as usize {
                let mut chosen: Vec<u16> = Vec::with_capacity(n_active as usize);

                // Carry forward some of the previous token's experts.
                if !prev[l].is_empty() {
                    for &e in &prev[l] {
                        if chosen.len() < n_active as usize
                            && rng.next_f64() < locality
                            && !chosen.contains(&e)
                        {
                            chosen.push(e);
                        }
                    }
                }

                // Fill the rest by sampling the skewed distribution.
                let mut guard = 0;
                while chosen.len() < n_active as usize && guard < 1000 {
                    guard += 1;
                    let u = rng.next_f64();
                    let rank = cdf.partition_point(|&c| c < u).min(n_experts as usize - 1);
                    let e = layer_perm[l][rank];
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                // Degenerate fallback, should not trigger with sane params.
                while chosen.len() < n_active as usize {
                    let e = (rng.next_u64() % n_experts as u64) as u16;
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }

                experts.extend_from_slice(&chosen);
                prev[l] = chosen;
            }
        }

        Trace {
            n_layers,
            n_experts,
            n_active,
            experts,
            n_tokens,
        }
    }

    /// Measured skew of the generated trace, as the share of activations
    /// taken by the top 25% of experts. Sanity-checks the generator.
    pub fn top_quartile_share(&self, layer: u32) -> f64 {
        let mut counts = vec![0u64; self.n_experts as usize];
        for t in 0..self.n_tokens {
            for &e in self.experts_at(t, layer) {
                counts[e as usize] += 1;
            }
        }
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let q = (self.n_experts as usize / 4).max(1);
        let top: u64 = counts[..q].iter().sum();
        let all: u64 = counts.iter().sum();
        top as f64 / all as f64
    }
}

/// xorshift64*. Deterministic, no dependencies, adequate for simulation.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------
// Real trace loading
// ---------------------------------------------------------------------------

impl Trace {
    /// Load a trace captured from a real model.
    ///
    /// Format (little-endian), written by trace-capture/capture.py:
    ///   magic "ZTRC" (4 bytes)
    ///   n_layers u32, n_experts u32, n_active u32, n_tokens u32
    ///   then n_tokens * n_layers * n_active u16 expert ids
    pub fn from_file(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if bytes.len() < 20 {
            return Err("file too short for header".into());
        }
        if &bytes[0..4] != b"ZTRC" {
            return Err(format!("bad magic: {:?}", &bytes[0..4]));
        }
        let u32_at = |o: usize| -> u32 {
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let n_layers = u32_at(4);
        let n_experts = u32_at(8);
        let n_active = u32_at(12);
        let n_tokens = u32_at(16);

        let need = n_tokens as usize * n_layers as usize * n_active as usize;
        let have = (bytes.len() - 20) / 2;
        if have < need {
            return Err(format!(
                "truncated: header says {need} entries, file holds {have}"
            ));
        }

        let mut experts = Vec::with_capacity(need);
        for i in 0..need {
            let o = 20 + i * 2;
            let e = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
            if e as u32 >= n_experts {
                return Err(format!("expert id {e} out of range at entry {i}"));
            }
            experts.push(e);
        }

        Ok(Trace {
            n_layers,
            n_experts,
            n_active,
            experts,
            n_tokens,
        })
    }

    /// Fraction of consecutive token pairs that reuse an expert, averaged
    /// over layers. This is the `locality` the synthetic generator models,
    /// measured on real data.
    pub fn measured_locality(&self) -> f64 {
        if self.n_tokens < 2 {
            return 0.0;
        }
        let mut reused = 0u64;
        let mut total = 0u64;
        for t in 1..self.n_tokens {
            for l in 0..self.n_layers {
                let prev = self.experts_at(t - 1, l);
                let cur = self.experts_at(t, l);
                for &e in cur {
                    if prev.contains(&e) {
                        reused += 1;
                    }
                    total += 1;
                }
            }
        }
        reused as f64 / total as f64
    }

    /// Mean top-quartile share across all layers: the measured skew.
    pub fn measured_skew(&self) -> f64 {
        let s: f64 = (0..self.n_layers).map(|l| self.top_quartile_share(l)).sum();
        s / self.n_layers as f64
    }
}
