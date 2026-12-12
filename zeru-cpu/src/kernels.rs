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
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is baseline on aarch64 -- no runtime check needed, and
        // every Apple Silicon and ARM64 Windows machine has it.
        // SAFETY: the slices are the lengths the scalar path requires,
        // and the intrinsics below read within them.
        return unsafe { q4_dot_neon(words, scales, biases, x, group) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // AVX2 is not baseline on x86_64 -- a 2010 Nehalem has none --
        // so it is detected once and cached. Without this path x86
        // runs plain scalar: measured 4.0 tok/s against llama.cpp's
        // 26.6 on the same EC2 box and model, which was the single
        // largest gap anywhere in the engine.
        if has_avx2() {
            // SAFETY: has_avx2() just confirmed the instructions, and
            // the slices are the lengths the scalar path requires.
            return unsafe { q4_dot_avx2(words, scales, biases, x, group) };
        }
    }
    #[allow(unreachable_code)]
    q4_dot_scalar(words, scales, biases, x, group)
}

/// The portable version. Also the reference the SIMD paths must match.
#[inline]
pub fn q4_dot_scalar(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    x: &[f32],
    group: usize,
) -> f32 {
    let words_per_group = group / 8;
    let mut acc = 0.0f32;
    for (g, chunk) in words.chunks(words_per_group).enumerate() {
        let s = f16_to_f32(scales[g]);
        let b = f16_to_f32(biases[g]);
        let mut nx = 0.0f32;
        let mut sx = 0.0f32;
        for (wi, &w) in chunk.iter().enumerate() {
            let base = (g * words_per_group + wi) * 8;
            let xs = &x[base..base + 8];
            nx += (w & 0xF) as f32 * xs[0]
                + ((w >> 4) & 0xF) as f32 * xs[1]
                + ((w >> 8) & 0xF) as f32 * xs[2]
                + ((w >> 12) & 0xF) as f32 * xs[3]
                + ((w >> 16) & 0xF) as f32 * xs[4]
                + ((w >> 20) & 0xF) as f32 * xs[5]
                + ((w >> 24) & 0xF) as f32 * xs[6]
                + ((w >> 28) & 0xF) as f32 * xs[7];
            sx += xs[0] + xs[1] + xs[2] + xs[3] + xs[4] + xs[5] + xs[6] + xs[7];
        }
        acc += s * nxs_fold(nx) + b * nxs_fold(sx);
    }
    acc
}

/// Identity, kept so the scalar path reads the same shape as the NEON
/// one without an extra branch.
#[inline(always)]
fn nxs_fold(v: f32) -> f32 {
    v
}

/// NEON: eight nibbles become two float32x4 vectors, multiplied into
/// four-wide accumulators.
///
/// The win over the scalar loop is not the multiply -- it is that the
/// eight adds per word become two vector adds, so the dependency chain
/// is a quarter as long.
///
/// # Safety
/// `words`, `scales` and `biases` must be sized as the scalar path
/// requires, and `x` must hold `words.len() * 8` floats.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q4_dot_neon(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    x: &[f32],
    group: usize,
) -> f32 {
    use core::arch::aarch64::*;

    let words_per_group = group / 8;
    let mut acc = 0.0f32;

    for (g, chunk) in words.chunks(words_per_group).enumerate() {
        let s = f16_to_f32(scales[g]);
        let b = f16_to_f32(biases[g]);
        // SAFETY: NEON is baseline on this target.
        let mut vnx = unsafe { vdupq_n_f32(0.0) };
        let mut vsx = unsafe { vdupq_n_f32(0.0) };

        for (wi, &w) in chunk.iter().enumerate() {
            let base = (g * words_per_group + wi) * 8;
            // SAFETY: base + 8 <= x.len(), per the caller's contract.
            let (xa, xb) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(base)),
                    vld1q_f32(x.as_ptr().add(base + 4)),
                )
            };

            // Unpack the nibbles in vector registers.
            //
            // Building two [f32; 4] arrays and loading them back costs
            // eight scalar int-to-float converts plus a round trip
            // through the stack, per eight weights. Splatting the word
            // and shifting it by a vector of amounts keeps all of it
            // in registers: one duplicate, one shift, one mask, one
            // convert, per four nibbles.
            // SAFETY: NEON is baseline on this target and every
            // operand below is an initialised vector.
            let (vna, vnb) = unsafe {
                let vw = vdupq_n_u32(w);
                // Negative shift counts mean a right shift.
                let sh_lo: [i32; 4] = [0, -4, -8, -12];
                let sh_hi: [i32; 4] = [-16, -20, -24, -28];
                let mask = vdupq_n_u32(0xF);
                let lo = vandq_u32(vshlq_u32(vw, vld1q_s32(sh_lo.as_ptr())), mask);
                let hi = vandq_u32(vshlq_u32(vw, vld1q_s32(sh_hi.as_ptr())), mask);
                (vcvtq_f32_u32(lo), vcvtq_f32_u32(hi))
            };

            // SAFETY: all operands are initialised vectors.
            unsafe {
                vnx = vfmaq_f32(vnx, vna, xa);
                vnx = vfmaq_f32(vnx, vnb, xb);
                vsx = vaddq_f32(vsx, xa);
                vsx = vaddq_f32(vsx, xb);
            }
        }

        // SAFETY: horizontal adds over initialised vectors.
        let (nxs, sxs) = unsafe { (vaddvq_f32(vnx), vaddvq_f32(vsx)) };
        acc += s * nxs + b * sxs;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The SIMD path must agree with the scalar one. A backend that
    /// quietly differs by architecture is worse than one that is
    /// uniformly approximate: the same artifact would then produce
    /// different text on an ARM laptop and an x86 one.
    #[test]
    fn simd_matches_scalar() {
        let group = 64usize;
        for cols in [64usize, 128, 256, 896, 2304] {
            let words: Vec<u32> = (0..cols / 8)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761))
                .collect();
            let n_groups = cols / group;
            let scales: Vec<u16> = (0..n_groups)
                .map(|i| 0x3400u16.wrapping_add(i as u16))
                .collect();
            let biases: Vec<u16> = (0..n_groups)
                .map(|i| 0x3000u16.wrapping_add(i as u16))
                .collect();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin()).collect();

            let a = q4_dot(&words, &scales, &biases, &x, group);
            let b = q4_dot_scalar(&words, &scales, &biases, &x, group);
            let rel = (a - b).abs() / b.abs().max(1e-6);
            assert!(rel < 1e-5, "cols {cols}: dispatch {a} vs scalar {b}");
        }
    }

    /// f16 round-trips through the conversion pair unchanged, which is
    /// what lets a quantised weight read back as the compiler wrote it.
    /// The int8 path trades a little accuracy for integer throughput,
    /// so it is checked against the float one with a tolerance rather
    /// than for equality. A packing bug shows up as a large relative
    /// error, not a small one.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn int8_close_to_float() {
        let group = 64usize;
        for cols in [64usize, 256, 896, 2048] {
            let words: Vec<u32> = (0..cols / 8)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761))
                .collect();
            let n_groups = cols / group;
            let scales: Vec<u16> = (0..n_groups)
                .map(|i| 0x3400u16.wrapping_add(i as u16))
                .collect();
            let biases: Vec<u16> = (0..n_groups)
                .map(|i| 0x3000u16.wrapping_add(i as u16))
                .collect();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin()).collect();

            let f = q4_dot(&words, &scales, &biases, &x, group);
            let qa = quantise_act(&x);
            let q = q4_dot_i8(&words, &scales, &biases, &qa, group);
            let rel = (f - q).abs() / f.abs().max(1e-3);
            assert!(rel < 0.05, "cols {cols}: float {f} vs int8 {q} (rel {rel})");
        }
    }

    #[test]
    fn f16_roundtrip() {
        for bits in [0u16, 0x3c00, 0x3400, 0xbc00, 0x7bff, 0x0400, 0x8000] {
            let v = f16_to_f32(bits);
            assert_eq!(f32_to_f16(v), bits, "bits {bits:#06x} -> {v}");
        }
    }
}

/// An activation vector quantised to int8, for the integer dot path.
///
/// One scale for the whole vector, not per group: the activation is a
/// single row and its dynamic range is narrow, where the weights span
/// a whole matrix and need per-group scales.
pub struct QuantAct {
    pub q: Vec<i8>,
    pub scale: f32,
}

/// Quantise once per matvec, not once per row. The cost is O(cols)
/// against the O(rows * cols) of the matvec it feeds, so it vanishes.
pub fn quantise_act(x: &[f32]) -> QuantAct {
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let q = x.iter().map(|&v| (v * inv).round() as i8).collect();
    QuantAct { q, scale }
}

/// The integer dot product: nibbles against int8 activations.
///
/// A nibble is already an integer in 0..15, so with the activation
/// quantised too the whole inner loop is integer and `vdotq_s32`
/// does sixteen multiply-accumulates per instruction. The f32 path
/// converts every nibble first and manages four at a time.
///
/// The arithmetic is the same identity the float path uses --
/// `sum (n*s + b) * x = s * sum(n*x) + b * sum(x)` -- with both sums
/// accumulated as int32 and scaled once per group.
///
/// # Safety
/// Slices must be sized as `q4_dot` requires, and `xq` must hold
/// `words.len() * 8` values.
#[cfg(target_arch = "aarch64")]
pub fn q4_dot_i8(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    xq: &QuantAct,
    group: usize,
) -> f32 {
    use core::arch::aarch64::*;

    let words_per_group = group / 8;
    let mut acc = 0.0f32;

    for (g, chunk) in words.chunks(words_per_group).enumerate() {
        let s = f16_to_f32(scales[g]) * xq.scale;
        let b = f16_to_f32(biases[g]) * xq.scale;

        // SAFETY: NEON and dotprod are baseline on aarch64 targets
        // Rust supports; every operand below is an initialised vector.
        let (nsum, xsum) = unsafe {
            let mut vn = vdupq_n_s32(0);
            let mut vx = vdupq_n_s32(0);
            let ones16 = vdupq_n_s8(1);

            for (wi, &w) in chunk.iter().enumerate() {
                let base = (g * words_per_group + wi) * 8;
                // Eight int8 activations for this word.
                let x8 = vld1_s8(xq.q.as_ptr().add(base));

                // Eight nibbles, one per byte, in order 0..7.
                //
                // Masking the word gives the even nibbles at bytes
                // 0..3 and, after a 4-bit shift, the odd ones at the
                // same places. vzip interleaves them back into the
                // original order -- doing it by shift-and-or instead
                // reorders the nibbles, which reads as a 50% error
                // rather than a rounding one.
                let lo4 = (w & 0x0F0F_0F0F) as u32;
                let hi4 = ((w >> 4) & 0x0F0F_0F0F) as u32;
                let vlo = vreinterpret_u8_u32(vdup_n_u32(lo4));
                let vhi = vreinterpret_u8_u32(vdup_n_u32(hi4));
                // zip1 of the low four bytes of each gives
                // n0,n1,n2,n3,... interleaved as even,odd pairs.
                let zipped = vzip1_u8(vlo, vhi);
                let n8 = vreinterpret_s8_u8(zipped);

                // Only the low eight bytes carry data; the high half
                // is zeroed so it contributes nothing to the dot.
                let zero8 = vdup_n_s8(0);
                let n16 = vcombine_s8(n8, zero8);
                let x16 = vcombine_s8(x8, zero8);
                vn = vdotq_s32(vn, n16, x16);
                vx = vdotq_s32(vx, ones16, x16);
            }
            (vaddvq_s32(vn) as f32, vaddvq_s32(vx) as f32)
        };
        acc += s * nsum + b * xsum;
    }
    acc
}

/// Is AVX2 available? Checked once and cached, since `is_x86_feature_detected!`
/// is a function call rather than a compile-time constant.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            CACHE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// AVX2: thirty-two nibbles unpacked in three instructions, then
/// multiplied eight at a time.
///
/// The unpack follows llama.cpp's `bytes_from_nibbles_32`: load 16
/// bytes, build a 256-bit vector of (shifted, unshifted), mask to
/// nibbles. One load serves thirty-two weights where the scalar path
/// does thirty-two shift-and-mask pairs.
///
/// Unlike the NEON path this stays in f32 rather than reaching for an
/// integer dot: `_mm256_maddubs_epi16` needs the activation quantised
/// too, which changes the output, and the float path is what matches
/// the GPU backends exactly.
///
/// # Safety
/// AVX2 and FMA must be available -- the caller checks `has_avx2()` --
/// and the slices must be sized as the scalar path requires.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_dot_avx2(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    x: &[f32],
    group: usize,
) -> f32 {
    use core::arch::x86_64::*;

    let words_per_group = group / 8;
    let mut acc = 0.0f32;

    for (g, chunk) in words.chunks(words_per_group).enumerate() {
        let s = f16_to_f32(scales[g]);
        let b = f16_to_f32(biases[g]);

        // SAFETY: AVX2 and FMA confirmed by the caller; every load
        // below is inside the caller's slices.
        let (nxs, sxs) = unsafe {
            let mut vnx = _mm256_setzero_ps();
            let mut vsx = _mm256_setzero_ps();
            let low_mask = _mm256_set1_epi32(0xF);

            for (wi, &w) in chunk.iter().enumerate() {
                let base = (g * words_per_group + wi) * 8;
                // Eight activations for this word.
                let xv = _mm256_loadu_ps(x.as_ptr().add(base));

                // Eight nibbles as eight 32-bit lanes: splat the word,
                // shift each lane by its own amount, mask. Variable
                // shifts are what make this three instructions rather
                // than eight.
                let vw = _mm256_set1_epi32(w as i32);
                let sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
                let nib = _mm256_and_si256(_mm256_srlv_epi32(vw, sh), low_mask);
                let nf = _mm256_cvtepi32_ps(nib);

                vnx = _mm256_fmadd_ps(nf, xv, vnx);
                vsx = _mm256_add_ps(vsx, xv);
            }

            // Horizontal sum of each accumulator.
            let hsum = |v: __m256| -> f32 {
                let lo = _mm256_castps256_ps128(v);
                let hi = _mm256_extractf128_ps(v, 1);
                let s4 = _mm_add_ps(lo, hi);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
                _mm_cvtss_f32(s1)
            };
            (hsum(vnx), hsum(vsx))
        };
        acc += s * nxs + b * sxs;
    }
    acc
}

/// Four rows against one activation, in a single pass.
///
/// A matvec reads the activation once per row. Four rows in one loop
/// body read it once for all four, so the load count falls 4x while
/// the arithmetic stays the same. llama.cpp gets this by repacking
/// weights into `block_q4_0x4` at load time; doing it in the loop
/// instead costs no extra memory and leaves the artifact alone, which
/// matters when the weights are mmapped read-only.
///
/// `rows` must hold four (words, scales, biases) triples. The output
/// is four dot products.
///
/// # Safety
/// AVX2 and FMA must be available, and each row's slices must be
/// sized as the scalar path requires.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_dot4_avx2<const NR: usize>(
    rows: [(&[u32], &[u16], &[u16]); NR],
    x: &[f32],
    group: usize,
) -> [f32; NR] {
    use core::arch::x86_64::*;

    let words_per_group = group / 8;
    let n_groups = rows[0].1.len();
    let mut out = [0.0f32; NR];

    // SAFETY: AVX2/FMA confirmed by the caller; every load is inside
    // the slices the caller guarantees.
    unsafe {
        let low_mask = _mm256_set1_epi32(0xF);
        let sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);

        for g in 0..n_groups {
            let mut vnx = [_mm256_setzero_ps(); NR];
            let mut vsx = _mm256_setzero_ps();

            for wi in 0..words_per_group {
                let base = (g * words_per_group + wi) * 8;
                // One activation load serving all four rows.
                let xv = _mm256_loadu_ps(x.as_ptr().add(base));
                vsx = _mm256_add_ps(vsx, xv);

                for r in 0..NR {
                    let w = *rows[r].0.get_unchecked(g * words_per_group + wi);
                    let vw = _mm256_set1_epi32(w as i32);
                    let nib = _mm256_and_si256(_mm256_srlv_epi32(vw, sh), low_mask);
                    vnx[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(nib), xv, vnx[r]);
                }
            }

            let hsum = |v: __m256| -> f32 {
                let lo = _mm256_castps256_ps128(v);
                let hi = _mm256_extractf128_ps(v, 1);
                let s4 = _mm_add_ps(lo, hi);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
                _mm_cvtss_f32(s1)
            };
            let sxs = hsum(vsx);
            for r in 0..NR {
                let s = f16_to_f32(*rows[r].1.get_unchecked(g));
                let b = f16_to_f32(*rows[r].2.get_unchecked(g));
                out[r] += s * hsum(vnx[r]) + b * sxs;
            }
        }
    }
    out
}

/// Four rows at once, dispatching to whatever the target has.
///
/// Returns None when no four-row path exists, so the caller falls
/// back to four separate `q4_dot` calls.
#[inline]
pub fn q4_dot4<const NR: usize>(
    rows: [(&[u32], &[u16], &[u16]); NR],
    x: &[f32],
    group: usize,
) -> Option<[f32; NR]> {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline here, and the caller's slices are
        // the lengths q4_dot requires.
        return Some(unsafe { q4_dot4_neon(rows, x, group) });
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed the instructions, and the
            // caller's slices are the lengths q4_dot requires.
            return Some(unsafe { q4_dot4_avx2(rows, x, group) });
        }
    }
    #[allow(unreachable_code)]
    {
        let _ = (rows, x, group);
        None
    }
}

/// Four rows against one activation on NEON.
///
/// Same idea as the AVX2 version: the activation slice is loaded once
/// and multiplied into every row's accumulator, so a matvec reads it
/// once per four rows instead of once each.
///
/// NEON is 128-bit against AVX2's 256, so a word's eight nibbles need
/// two vectors rather than one, and four rows means eight
/// accumulators. That is still well inside the thirty-two v-registers
/// aarch64 has -- where the same eight accumulators spilled AVX2's
/// sixteen.
///
/// # Safety
/// Each row's slices must be sized as the scalar path requires, and
/// `x` must hold `words.len() * 8` floats.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q4_dot4_neon<const NR: usize>(
    rows: [(&[u32], &[u16], &[u16]); NR],
    x: &[f32],
    group: usize,
) -> [f32; NR] {
    use core::arch::aarch64::*;

    let words_per_group = group / 8;
    let n_groups = rows[0].1.len();
    let mut out = [0.0f32; NR];

    // SAFETY: NEON is baseline on aarch64, and every load below is
    // inside the slices the caller guarantees.
    unsafe {
        for g in 0..n_groups {
            let mut vnx_a = [vdupq_n_f32(0.0); NR];
            let mut vnx_b = [vdupq_n_f32(0.0); NR];
            let mut vsx = vdupq_n_f32(0.0);

            for wi in 0..words_per_group {
                let idx = g * words_per_group + wi;
                let base = idx * 8;
                // One activation load for all NR rows.
                let xa = vld1q_f32(x.as_ptr().add(base));
                let xb = vld1q_f32(x.as_ptr().add(base + 4));
                vsx = vaddq_f32(vaddq_f32(vsx, xa), xb);

                for r in 0..NR {
                    let w = *rows[r].0.get_unchecked(idx);
                    let vw = vdupq_n_u32(w);
                    let mask = vdupq_n_u32(0xF);
                    let sh_lo: [i32; 4] = [0, -4, -8, -12];
                    let sh_hi: [i32; 4] = [-16, -20, -24, -28];
                    let lo = vandq_u32(vshlq_u32(vw, vld1q_s32(sh_lo.as_ptr())), mask);
                    let hi = vandq_u32(vshlq_u32(vw, vld1q_s32(sh_hi.as_ptr())), mask);
                    vnx_a[r] = vfmaq_f32(vnx_a[r], vcvtq_f32_u32(lo), xa);
                    vnx_b[r] = vfmaq_f32(vnx_b[r], vcvtq_f32_u32(hi), xb);
                }
            }

            let sxs = vaddvq_f32(vsx);
            for r in 0..NR {
                let s = f16_to_f32(*rows[r].1.get_unchecked(g));
                let b = f16_to_f32(*rows[r].2.get_unchecked(g));
                let nxs = vaddvq_f32(vnx_a[r]) + vaddvq_f32(vnx_b[r]);
                out[r] += s * nxs + b * sxs;
            }
        }
    }
    out
}
