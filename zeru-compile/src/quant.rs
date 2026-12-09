//! Zeru's own 4-bit quantizer.
//!
//! Until now Zeru could consume MLX-made 4-bit checkpoints and not
//! produce one, so MLX stayed in the pipeline -- the gap most at odds
//! with "no third-party dependencies". This closes it: a BF16 or F16
//! checkpoint goes in, a 4-bit one the kernels already read comes out.
//!
//! The scheme is the one the kernels implement, verified against
//! `q4_dot8_off`:
//!
//! ```text
//!   value = nibble * scale + bias        nibble in 0..15
//! ```
//!
//! per group of `group_size` consecutive weights in a row, with eight
//! nibbles packed little-endian into each u32: nibble k at bits 4k.
//!
//! Affine rather than symmetric. A symmetric scheme (`nibble - 8`)
//! wastes half its range on a distribution that is not centred, and
//! weight rows rarely are. The cost is one extra f16 per group, which
//! for group 64 is 2 bytes per 32 of payload.

/// How a tensor is quantised.
#[derive(Clone, Copy, Debug)]
pub struct Scheme {
    pub bits: u32,
    pub group_size: usize,
}

impl Default for Scheme {
    fn default() -> Self {
        // 4-bit, group 64: what every checkpoint Zeru runs uses, and
        // what the kernels are tuned for.
        Scheme {
            bits: 4,
            group_size: 64,
        }
    }
}

/// One quantised tensor, in the three-part layout the kernels read.
pub struct Quantised {
    /// Packed nibbles, 8 per u32, row-major.
    pub weight: Vec<u32>,
    /// One f16 per group, row-major.
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub rows: usize,
    pub cols: usize,
}

/// Quantise a row-major f32 matrix.
///
/// `cols` must be a multiple of `group_size`, and `group_size` a
/// multiple of 8, so groups never straddle a u32 and a row's packing is
/// the same for every row. Both hold for every checkpoint we have seen;
/// a tensor that violates them is refused rather than padded, since
/// padding changes what the kernel reads.
pub fn quantise(data: &[f32], rows: usize, cols: usize, s: Scheme) -> Result<Quantised, String> {
    if s.bits != 4 {
        return Err(format!("{}-bit is not implemented; only 4", s.bits));
    }
    if cols % s.group_size != 0 {
        return Err(format!(
            "{cols} columns is not a multiple of group {}",
            s.group_size
        ));
    }
    if s.group_size % 8 != 0 {
        return Err(format!("group {} is not a multiple of 8", s.group_size));
    }
    if data.len() != rows * cols {
        return Err(format!("{} values for a {rows}x{cols} matrix", data.len()));
    }

    let groups = cols / s.group_size;
    let words = cols / 8;
    let mut weight = vec![0u32; rows * words];
    let mut scales = vec![0u16; rows * groups];
    let mut biases = vec![0u16; rows * groups];

    for r in 0..rows {
        for g in 0..groups {
            let lo = r * cols + g * s.group_size;
            let hi = lo + s.group_size;
            let chunk = &data[lo..hi];

            // Affine fit over the group's own range. Non-finite values
            // are ignored when choosing it: one inf would otherwise
            // collapse every other weight in the group to a single
            // level.
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in chunk {
                if v.is_finite() {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            if !mn.is_finite() || !mx.is_finite() {
                mn = 0.0;
                mx = 0.0;
            }

            // 16 levels span [mn, mx]. A constant group gets scale 0 and
            // bias mn, which dequantises exactly.
            let scale = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
            // Round the parameters to f16 BEFORE quantising against
            // them: the kernel reads f16, so fitting in f32 and
            // rounding after would leave every weight biased by the
            // rounding error.
            let s16 = f32_to_f16(scale);
            let b16 = f32_to_f16(mn);
            let sf = f16_to_f32(s16);
            let bf = f16_to_f32(b16);

            scales[r * groups + g] = s16;
            biases[r * groups + g] = b16;

            let inv = if sf != 0.0 { 1.0 / sf } else { 0.0 };
            for (i, &v) in chunk.iter().enumerate() {
                let v = if v.is_finite() { v } else { bf };
                let q = ((v - bf) * inv + 0.5).floor();
                let nib = q.clamp(0.0, 15.0) as u32;
                let col = g * s.group_size + i;
                weight[r * words + col / 8] |= nib << ((col % 8) * 4);
            }
        }
    }

    Ok(Quantised {
        weight,
        scales,
        biases,
        rows,
        cols,
    })
}

/// Dequantise, for checking a round trip.
pub fn dequantise(q: &Quantised, s: Scheme) -> Vec<f32> {
    // `quantise` refuses a group that does not divide the row, but a
    // Quantised can also be built from a checkpoint's own scales --
    // which is how qcompare reads MLX's output. `cols / group`
    // truncates there too, so the last partial group has no scale and
    // the index runs past the array: Qwen2.5's 896 columns against a
    // group of 256 covers 768 and then panics.
    if s.group_size == 0 || q.cols % s.group_size != 0 {
        return Vec::new();
    }
    let groups = q.cols / s.group_size;
    let words = q.cols / 8;
    let mut out = vec![0.0f32; q.rows * q.cols];
    for r in 0..q.rows {
        for c in 0..q.cols {
            let word = q.weight[r * words + c / 8];
            let nib = (word >> ((c % 8) * 4)) & 0xf;
            let g = c / s.group_size;
            let sv = f16_to_f32(q.scales[r * groups + g]);
            let bv = f16_to_f32(q.biases[r * groups + g]);
            out[r * q.cols + c] = nib as f32 * sv + bv;
        }
    }
    out
}

/// f32 to f16 bits, round to nearest even.
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;

    if ((b >> 23) & 0xff) == 0xff {
        // inf or NaN
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to inf
    }
    if exp <= 0 {
        // Subnormal, or too small to represent.
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let r = (m + half + ((m >> shift) & 1)) >> shift;
        return sign | r as u16;
    }
    // Round the mantissa to 10 bits, ties to even.
    let half = 0x1000u32;
    let r = man + half - 1 + ((man >> 13) & 1);
    if r & 0x80_0000 != 0 {
        exp += 1;
        if exp >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | (((r >> 13) & 0x3ff) as u16)
}

/// f16 bits to f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalise it.
        let mut e = -1i32;
        let mut m = man;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp32 = (e + 127 - 15 + 1) as u32;
        return f32::from_bits(sign | (exp32 << 23) | ((m & 0x3ff) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// BF16 bits to f32: a left shift, since BF16 is a truncated f32.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Relative error of a round trip, as a fraction of the input's RMS.
///
/// The number that says whether a quantiser is usable: 4-bit over
/// groups of 64 should land near 1-3% on real weights, and anything far
/// outside that means the fit or the packing is wrong.
pub fn round_trip_error(data: &[f32], rows: usize, cols: usize, s: Scheme) -> f64 {
    let Ok(q) = quantise(data, rows, cols, s) else {
        return f64::INFINITY;
    };
    let back = dequantise(&q, s);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in data.iter().zip(&back) {
        let d = (*a - *b) as f64;
        num += d * d;
        den += (*a as f64) * (*a as f64);
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f16 conversion has to be exact, since every scale and bias goes
    /// through it and an error there biases every weight in the group.
    #[test]
    fn f16_round_trips_representable_values() {
        for v in [0.0f32, 1.0, -1.0, 0.5, 2.0, 65504.0, -65504.0, 6.1035156e-5] {
            let back = f16_to_f32(f32_to_f16(v));
            assert_eq!(back, v, "{v} did not survive");
        }
    }

    #[test]
    fn f16_handles_the_edges() {
        assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
        assert!(
            f16_to_f32(f32_to_f16(1e30)).is_infinite(),
            "overflow to inf"
        );
        assert_eq!(f16_to_f32(f32_to_f16(1e-30)), 0.0, "underflow to zero");
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Subnormals are where a hand-written converter usually breaks.
        let sub = 3.0e-8f32;
        let back = f16_to_f32(f32_to_f16(sub));
        assert!(back >= 0.0 && back < 1e-6, "subnormal became {back}");
    }

    /// A group whose values are already on the 16 levels must come back
    /// exactly: that is the sharpest check the arithmetic is right.
    #[test]
    fn exact_when_the_values_are_on_the_grid() {
        let group = 64;
        let data: Vec<f32> = (0..group).map(|i| (i % 16) as f32).collect();
        let s = Scheme {
            bits: 4,
            group_size: group,
        };
        let q = quantise(&data, 1, group, s).unwrap();
        let back = dequantise(&q, s);
        for (i, (a, b)) in data.iter().zip(&back).enumerate() {
            assert!((a - b).abs() < 1e-3, "index {i}: {a} -> {b}");
        }
    }

    /// A constant group has no range to fit. scale 0 and bias v
    /// dequantises exactly, and a divide by that scale must not produce
    /// NaN.
    #[test]
    fn constant_group_is_exact() {
        let s = Scheme::default();
        for v in [0.0f32, 1.5, -2.25] {
            let data = vec![v; 64];
            let back = dequantise(&quantise(&data, 1, 64, s).unwrap(), s);
            assert!(
                back.iter().all(|&x| (x - v).abs() < 1e-3),
                "{v} -> {back:?}"
            );
        }
    }

    /// Real weights are roughly normal. 4 bits over 64 lands near 9%
    /// on gaussian data, which is what the level spacing predicts;
    /// far outside that means the fit or the packing is wrong.
    #[test]
    fn error_on_normal_weights_is_a_few_percent() {
        let mut rng: u64 = 0x2545F4914F6CDD1D;
        let mut gauss = || {
            // Sum of twelve uniforms, which is normal enough for this.
            let mut acc = 0.0f32;
            for _ in 0..12 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                acc += ((rng >> 40) as f32) / 16777216.0;
            }
            (acc - 6.0) * 0.02
        };
        let (rows, cols) = (32, 512);
        let data: Vec<f32> = (0..rows * cols).map(|_| gauss()).collect();
        let e = round_trip_error(&data, rows, cols, Scheme::default());
        // 16 levels over a group's full range. For gaussian data the
        // range is ~6 sigma, so a step is 0.4 sigma and the RMS error
        // is step/sqrt(12), about 9%. Measured independently: 7.8% at
        // group 32, 8.8% at 64, 9.8% at 128. Real weights do better
        // because they are not uniformly spread.
        assert!(
            e > 0.0 && e < 0.13,
            "relative error {e:.4} is outside 0-13%"
        );
    }

    /// Packing must put nibble k at bits 4k, which is what the kernel
    /// unpacks. Getting the order wrong reverses every group of eight.
    #[test]
    fn nibbles_pack_little_endian() {
        // Values 0..7 on a grid with scale 1, bias 0 over one group.
        let mut data = vec![0.0f32; 64];
        for (i, d) in data.iter_mut().enumerate().take(8) {
            *d = i as f32;
        }
        data[63] = 15.0; // force the range to 0..15 so scale is 1
        let s = Scheme::default();
        let q = quantise(&data, 1, 64, s).unwrap();
        // First word holds columns 0..7 as nibbles 0..7.
        for k in 0..8u32 {
            let nib = (q.weight[0] >> (k * 4)) & 0xf;
            assert_eq!(nib, k, "nibble {k} is in the wrong place");
        }
    }

    /// A shape the kernels cannot read is refused rather than padded:
    /// padding changes what the kernel addresses.
    #[test]
    fn bad_shapes_are_refused() {
        let s = Scheme::default();
        assert!(quantise(&[0.0; 100], 1, 100, s).is_err(), "100 % 64 != 0");
        assert!(
            quantise(&[0.0; 64], 2, 64, s).is_err(),
            "wrong element count"
        );
        let s8 = Scheme {
            bits: 8,
            group_size: 64,
        };
        assert!(quantise(&[0.0; 64], 1, 64, s8).is_err(), "only 4-bit");
    }

    /// Non-finite values must not destroy the group around them.
    #[test]
    fn infinities_do_not_collapse_a_group() {
        let s = Scheme::default();
        let mut data: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        data[7] = f32::INFINITY;
        let back = dequantise(&quantise(&data, 1, 64, s).unwrap(), s);
        // The finite neighbours still carry their values.
        assert!((back[0] - 0.0).abs() < 0.05);
        assert!((back[63] - 0.63).abs() < 0.05, "got {}", back[63]);
        assert!(back.iter().all(|x| x.is_finite()), "an inf leaked through");
    }

    #[test]
    fn bf16_is_a_left_shift() {
        // 1.0f32 is 0x3f800000; its top 16 bits are 0x3f80.
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0), 0.0);
    }

    /// A fused tensor's halves are contiguous row ranges.
    ///
    /// Phi-3 ships one `qkv_proj` where Llama ships three and one
    /// `gate_up_proj` where it ships two, so a name may carry
    /// `#start:end` and the reader takes that slice. Getting the
    /// arithmetic wrong here would read a neighbouring projection's
    /// rows, which is fluent nonsense rather than a failure.
    #[test]
    fn a_row_range_parses_off_a_name() {
        use crate::emit::split_range;
        let go = |n: &str| split_range(n);

        assert_eq!(go("a.qkv_proj"), ("a.qkv_proj".to_string(), None));
        assert_eq!(go("a.qkv#0:3072"), ("a.qkv".to_string(), Some((0, 3072))));

        // The suffix a caller appends sits AFTER the range, and has to
        // go back onto the base: the checkpoint holds `qkv.weight`,
        // not `qkv#0:3072.weight`.
        assert_eq!(
            go("a.qkv#0:3072.weight"),
            ("a.qkv.weight".to_string(), Some((0, 3072)))
        );
        assert_eq!(
            go("a.qkv#3072:4096.scales"),
            ("a.qkv.scales".to_string(), Some((3072, 4096)))
        );

        // A malformed range is not a silent half-read: it falls back
        // to the whole tensor, which then fails a shape check loudly.
        assert_eq!(go("x#bad"), ("x".to_string(), None));
        assert_eq!(go("x#1:z.weight"), ("x.weight".to_string(), None));
    }

    /// A group that does not divide the row is refused, not truncated.
    ///
    /// `cols / group` rounds down, so a partial last group gets no
    /// scale and every reader indexes past the scales array. Qwen2.5
    /// has 896 columns: a group of 256 covers 768 of them and then
    /// panics in dequantise.
    #[test]
    fn an_indivisible_group_is_refused() {
        let data = vec![0.5f32; 2 * 896];
        for g in [32, 64, 128] {
            let s = Scheme {
                bits: 4,
                group_size: g,
            };
            assert!(quantise(&data, 2, 896, s).is_ok(), "group {g} divides 896");
        }
        let s = Scheme {
            bits: 4,
            group_size: 256,
        };
        let err = match quantise(&data, 2, 896, s) {
            Err(e) => e,
            Ok(_) => panic!("896 is not a multiple of 256"),
        };
        assert!(err.contains("not a multiple of group"), "got: {err}");

        // dequantise is the other door into the same arithmetic: a
        // Quantised built from a checkpoint's own scales never went
        // through quantise. It returns empty rather than indexing off
        // the end.
        let q = Quantised {
            weight: vec![0u32; 2 * 896 / 8],
            scales: vec![0u16; 2 * 3],
            biases: vec![0u16; 2 * 3],
            rows: 2,
            cols: 896,
        };
        assert!(dequantise(&q, s).is_empty(), "896 % 256 != 0");
    }
}
