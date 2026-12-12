//! The arithmetic, in portable Rust.
//!
//! Every kernel here mirrors one on the GPU backends and must agree
//! with it: the same artifact has to produce the same tokens whether a
//! Mac runs it on Metal, a server on CUDA, or a Windows laptop with
//! integrated graphics on these functions.
//!
//! Accumulation is f32 throughout, as on both GPUs. f64 would be more
//! accurate and would disagree with them, which is worse than being a
//! little loose: a backend that quietly differs is harder to trust
//! than one that is uniformly approximate.

/// f16 bits to f32. The artifact stores scales, biases and activations
/// as f16; x86 before F16C and most ARM in scalar code have no
/// instruction for this, so it is done in integer arithmetic.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: renormalise by shifting the mantissa up until the
        // implicit bit appears, then adjusting the exponent to match.
        let mut m = mant;
        let mut e: i32 = -1;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let exp32 = (e + 127 - 15 + 1) as u32;
        return f32::from_bits(sign | (exp32 << 23) | (m << 13));
    }
    if exp == 0x1f {
        // inf or NaN; the mantissa distinguishes them and carries over.
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

/// f32 to f16 bits, round to nearest even -- matching the compiler's
/// rounding so a value written by the quantiser reads back identically.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - e) as u32;
        let rounded = (m + 0x1000) >> 13;
        return sign | rounded as u16;
    }
    let mut m = (mant >> 13) as u16;
    // Ties to even: round up when the dropped bits exceed half, or are
    // exactly half and the kept bit is odd.
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            return sign | (((e + 1) as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | m
}

/// One row of a q4 matrix against one activation vector.
///
/// `value = nibble * scale + bias`, eight nibbles to a u32, one scale
/// and bias per group. Expanding the sum lets the scale and bias leave
/// the inner loop:
///
/// ```text
///   sum_i (n_i*s + b) * x_i  =  s * sum(n_i * x_i)  +  b * sum(x_i)
/// ```
#[inline]
pub fn q4_dot(words: &[u32], scales: &[u16], biases: &[u16], x: &[f32], group: usize) -> f32 {
    let words_per_group = group / 8;
    let mut acc = 0.0f32;
    for (g, chunk) in words.chunks(words_per_group).enumerate() {
        let s = f16_to_f32(scales[g]);
        let b = f16_to_f32(biases[g]);
        let mut nx = 0.0f32;
        let mut sx = 0.0f32;
        for (wi, &w) in chunk.iter().enumerate() {
            let base = (g * words_per_group + wi) * 8;
            // Eight nibbles, low to high. Unrolled: the bounds check
            // and the shift are both constant-folded this way.
            let xs = &x[base..base + 8];
            nx += ((w) & 0xF) as f32 * xs[0]
                + ((w >> 4) & 0xF) as f32 * xs[1]
                + ((w >> 8) & 0xF) as f32 * xs[2]
                + ((w >> 12) & 0xF) as f32 * xs[3]
                + ((w >> 16) & 0xF) as f32 * xs[4]
                + ((w >> 20) & 0xF) as f32 * xs[5]
                + ((w >> 24) & 0xF) as f32 * xs[6]
                + ((w >> 28) & 0xF) as f32 * xs[7];
            sx += xs[0] + xs[1] + xs[2] + xs[3] + xs[4] + xs[5] + xs[6] + xs[7];
        }
        acc += s * nx + b * sx;
    }
    acc
}

/// RMSNorm. `out = x / rms(x) * weight`, with the Gemma convention of
/// `(1 + weight)` behind a flag -- reading it the Llama way leaves the
/// model fluent and wrong, which is the hardest failure to notice.
pub fn rmsnorm(x: &[f32], weight: &[u16], eps: f32, offset_one: bool, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        let w = f16_to_f32(weight[i]);
        let w = if offset_one { 1.0 + w } else { w };
        out[i] = x[i] * scale * w;
    }
}

/// Rotary embedding, in place, over one head's slice.
pub fn rope(v: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0f32 / theta.powf(2.0 * i as f32 / head_dim as f32);
        let ang = pos as f32 * freq;
        let (s, c) = (ang.sin(), ang.cos());
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// SiLU, or GELU behind the flag: `gate` is activated and multiplied
/// into `up`, which the down projection then consumes.
pub fn act_mul(gate: &[f32], up: &[f32], gelu: bool, out: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i];
        let a = if gelu {
            // tanh approximation, matching both GPU backends.
            let c = 0.797_884_6 * (g + 0.044_715 * g * g * g);
            0.5 * g * (1.0 + c.tanh())
        } else {
            g / (1.0 + (-g).exp())
        };
        out[i] = a * up[i];
    }
}

/// Softmax in place, shifted by the max for numerical stability.
pub fn softmax(v: &mut [f32]) {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        sum += *x;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}
