//! Do the batched kernels agree with the single-sequence ones?
//!
//! Every batched kernel is a rewrite of a kernel that already produces
//! correct output on five models. The cheapest way to trust them is to
//! run both over the same data and compare bit for bit: with batch = 1
//! they must be identical, and across a batch each row must match what
//! the single-sequence kernel produces for that row alone.
//!
//! This is the check that has to pass before the decode loop changes,
//! because a batching bug there looks like a model bug.
//!
//! Agreement between two kernels is not correctness, though. Two wrong
//! kernels agree, and that is exactly how a real bug survived here for
//! weeks. So `check_gemm_reference` does the other half: it builds a
//! quantised matrix whose exact product is known on the host in f64 and
//! holds `q4_gemm_batch_h` against that. A tensor-core replacement can
//! then be judged against ground truth instead of against its
//! predecessor.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/offset.ptx");

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OffQ4 {
    w: u64,
    s: u64,
    b: u64,
    bias: u64,
    rows: u32,
    cols: u32,
    group: u32,
    has_bias: u32,
}

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

fn main() {
    let d = Device::new(
        std::env::var("ZERU_DEV").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
    )
    .expect("device");
    eprintln!("device: {}", d.name());
    let m = d.load_module(PTX.as_bytes()).expect("module");

    let mut failures = 0usize;
    failures += check_matvec(&d, &m);
    failures += check_rmsnorm(&d, &m);
    failures += check_gemm_reference(&d, &m);

    println!();
    if failures == 0 {
        println!("  all batched kernels match their single-sequence form");
    } else {
        println!("  {failures} MISMATCH(es)");
        std::process::exit(1);
    }
}

/// Deterministic pseudo-random f16 bits, so runs are comparable.
fn noise(n: usize, seed: u64) -> Vec<u16> {
    let mut r = seed | 1;
    (0..n)
        .map(|_| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Keep values small and finite: exponent near 1.0.
            0x3000 | ((r >> 40) as u16 & 0x03ff)
        })
        .collect()
}

fn check_matvec(d: &Device, m: &Module) -> usize {
    let (rows, cols, group) = (512u32, 2048u32, 64u32);
    let words = (cols / 8) as usize;
    let groups = (cols / group) as usize;
    let w_bytes = rows as usize * words * 4;
    let s_bytes = rows as usize * groups * 2;

    let weights = d.alloc(w_bytes + s_bytes * 2).unwrap();
    let wfill: Vec<u8> = (0..w_bytes + s_bytes * 2)
        .map(|i| (i.wrapping_mul(37) % 251) as u8)
        .collect();
    d.copy_in(&weights, &wfill).unwrap();

    let p = OffQ4 {
        w: 0,
        s: w_bytes as u64,
        b: (w_bytes + s_bytes) as u64,
        bias: 0,
        rows,
        cols,
        group,
        has_bias: 0,
    };

    const B: usize = 5;
    let x = d.alloc(B * cols as usize * 2).unwrap();
    d.copy_in(&x, &noise(B * cols as usize, 0x9E3779B9)).unwrap();

    let f1 = m.function("q4_matvec_off_h").unwrap();
    let fb = m.function("q4_matvec_batch_h").unwrap();

    // Single-sequence, one row of the batch at a time.
    let single = d.alloc(B * rows as usize * 2).unwrap();
    for s in 0..B {
        let mut pp = p;
        // SAFETY: argument list matches the kernel signature, and both
        // views lie inside their allocations.
        unsafe {
            f1.launch((rows, 1, 1), (128, 1, 1), 0, &mut [
                weights.ptr_arg(),
                x.sub_arg(s * cols as usize * 2),
                single.sub_arg(s * rows as usize * 2),
                arg(&mut pp),
            ])
            .unwrap();
        }
    }

    let batched = d.alloc(B * rows as usize * 2).unwrap();
    let mut pp = p;
    let (mut bb, mut xs, mut os) = (B as u32, cols, rows);
    // SAFETY: as above, with the batch strides the kernel expects.
    unsafe {
        fb.launch((rows, B as u32, 1), (128, 1, 1), 0, &mut [
            weights.ptr_arg(),
            x.ptr_arg(),
            batched.ptr_arg(),
            arg(&mut pp),
            arg(&mut bb),
            arg(&mut xs),
            arg(&mut os),
        ])
        .unwrap();
    }
    d.sync().unwrap();

    compare("q4_matvec", &single, &batched, B * rows as usize)
}

fn check_rmsnorm(d: &Device, m: &Module) -> usize {
    let dim = 2048usize;
    const B: usize = 5;

    let weights = d.alloc(dim * 2).unwrap();
    d.copy_in(&weights, &noise(dim, 0xDEADBEEF)).unwrap();
    let x = d.alloc(B * dim * 2).unwrap();
    d.copy_in(&x, &noise(B * dim, 0x1234_5678)).unwrap();

    let f1 = m.function("rmsnorm_off").unwrap();
    let fb = m.function("rmsnorm_batch").unwrap();

    let single = d.alloc(B * dim * 2).unwrap();
    for s in 0..B {
        let (mut off, mut dd, mut eps) = (0u64, dim as u32, 1e-5f32);
        // SAFETY: matches rmsnorm_off(const half*, const uchar*, half*,
        // u64, uint, float).
        unsafe {
            f1.launch((1, 1, 1), (256, 1, 1), 0, &mut [
                x.sub_arg(s * dim * 2),
                weights.ptr_arg(),
                single.sub_arg(s * dim * 2),
                arg(&mut off),
                arg(&mut dd),
                arg(&mut eps),
            ])
            .unwrap();
        }
    }

    let batched = d.alloc(B * dim * 2).unwrap();
    let (mut off, mut dd, mut eps, mut bb, mut o1) =
        (0u64, dim as u32, 1e-5f32, B as u32, 0i32);
    // SAFETY: matches rmsnorm_batch(..., uint batch, int offset_one).
    unsafe {
        fb.launch((B as u32, 1, 1), (256, 1, 1), 0, &mut [
            x.ptr_arg(),
            weights.ptr_arg(),
            batched.ptr_arg(),
            arg(&mut off),
            arg(&mut dd),
            arg(&mut eps),
            arg(&mut bb),
            arg(&mut o1),
        ])
        .unwrap();
    }
    d.sync().unwrap();

    compare("rmsnorm", &single, &batched, B * dim)
}

fn compare(name: &str, a: &DeviceBuffer, b: &DeviceBuffer, n: usize) -> usize {
    let va: Vec<u16> = a.download(n).unwrap();
    let vb: Vec<u16> = b.download(n).unwrap();
    match va.iter().zip(&vb).position(|(x, y)| x != y) {
        None => {
            println!("  {name:<12} {n:>7} values  IDENTICAL");
            0
        }
        Some(i) => {
            println!(
                "  {name:<12} {n:>7} values  MISMATCH at {i}: \
single {:#06x}, batched {:#06x}",
                va[i], vb[i]
            );
            1
        }
    }
}

/// GEMM_MAXN in the kernel, which is what fixes the grid's y extent.
const GEMM_MAXN: u32 = 16;

/// How far the kernel's f16 output may sit from the exact f64 product,
/// relative to the magnitude the sum actually accumulated.
///
/// The budget is dominated by one term, not by the length of the dot
/// product. The kernel writes `__float2half(t)`, and f16 carries 11 bits
/// of significand, so the store alone rounds by up to 2^-11 = 4.9e-4
/// relative -- before any arithmetic happens. Against that:
///
///   * the activations are f16 on the way in, another 2^-11 each, but
///     those errors are independent across k and average down rather
///     than adding;
///   * the f32 accumulation is 2^-24 per step over K steps, so even a
///     worst-case serial walk of K = 4096 is 4096 * 6e-8 = 2.4e-4, and
///     the kernel does not walk serially -- it splits across 128 threads
///     and then over warps, a tree whose depth is ~log2(K), so the real
///     figure is nearer 1e-6;
///   * the scale and bias are f16 in both the kernel and the reference,
///     so they are the same numbers on both sides and contribute zero.
///
/// 4.9e-4 + 2.4e-4 is 7.3e-4; 2e-3 leaves roughly 2.7x of headroom for
/// the ordering the kernel actually uses being different from the
/// ordering f64 uses. A tolerance much tighter than this would fail on
/// correct arithmetic, and one much looser would accept a kernel that
/// dropped a group of 64 columns.
const GEMM_REL_TOL: f64 = 2e-3;

/// Deterministic uniform bits, independent of `noise` so the two cannot
/// accidentally correlate weights with activations.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() & 0xffff) as f32 / 32768.0 - 1.0
    }
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        let m = (x.abs() * 16_777_216.0).round() as u32;
        if m == 0 { return sign; }
        if m > 0x3FF { return sign | (1 << 10); }
        return sign | m as u16;
    }
    if exp >= 0x1f { return sign | 0x7c00; }
    let mut m = (mant >> 13) as u16;
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 { m = 0; exp += 1; if exp >= 0x1f { return sign | 0x7c00; } }
    }
    sign | ((exp as u16) << 10) | m
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 { return f32::from_bits(sign); }
        let v = mant as f32 * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f { return f32::from_bits(sign | 0x7f80_0000 | (mant << 13)); }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

/// Does `q4_gemm_batch_h` compute the product it claims to?
///
/// Not "does it agree with the matvec kernel" -- an independent f64
/// reference, built from the same nibbles, scales and biases that are
/// uploaded, so a shared misreading of the quantisation format cannot
/// hide. The host never dequantises through f32: every term is
/// accumulated in f64 and the f16 inputs are converted exactly, so the
/// reference is right to well under the tolerance it is judging.
fn check_gemm_reference(d: &Device, m: &Module) -> usize {
    // (K, N, label). K is the input dimension (`cols`), N the output
    // rows. Shrunk Ks are noted per shape: the kernel's work is linear
    // in K and the per-group arithmetic repeats every 64 columns, so a
    // shorter row exercises the identical code path with the identical
    // group indexing -- what K buys is only more of the same, at the
    // cost of the f64 reference, which is O(M*N*K) on one CPU core and
    // is what actually dominates this test's runtime.
    let shapes: [(u32, u32, &str); 4] = [
        // Mistral-7B FFN, 4096 -> 14336. K cut 4096 -> 1024 and N cut
        // 14336 -> 2048: at full size the host reference alone is
        // 32 * 14336 * 4096 = 1.9e9 f64 FMAs, minutes, not seconds.
        (1024, 2048, "mistral-ffn"),
        // Mistral-7B attention projection, 4096 x 4096. N cut to 1024
        // for the same reason; K kept at 4096 so at least one shape
        // runs the full 64 groups per row a real model uses.
        (4096, 1024, "mistral-attn"),
        (2048, 1024, "2048x2048"),
        // Qwen2.5-0.5B, 896 -> 4864. K = 896 is 14 groups of 64, which
        // is the one shape here where K is not a power of two -- that
        // is the case where a tiled kernel's group indexing goes wrong.
        (896, 1216, "qwen-0.5b"),
    ];
    let group = 64u32;
    let batches = [1u32, 8, 32];

    let f = m.function("q4_gemm_batch_h").unwrap();
    let mut failures = 0usize;

    for &(cols, rows, label) in &shapes {
        let words = (cols / 8) as usize;
        let groups = (cols / group) as usize;
        let w_bytes = rows as usize * words * 4;
        let s_bytes = rows as usize * groups * 2;

        // Known values, built host-side. Random nibbles alone would not
        // be enough: without holding the exact scale and bias that each
        // group was packed with, the reference could only guess.
        let mut rng = Rng(0x5EED_1234_ABCD_0001 ^ (cols as u64) << 32 ^ rows as u64);
        let mut nib = vec![0u8; rows as usize * cols as usize];
        let mut packed = vec![0u32; rows as usize * words];
        for r in 0..rows as usize {
            for v in 0..words {
                let mut word = 0u32;
                for k in 0..8 {
                    let n = (rng.next() & 0xf) as u8;
                    nib[r * cols as usize + v * 8 + k] = n;
                    word |= (n as u32) << (4 * k);
                }
                packed[r * words + v] = word;
            }
        }
        // Scales and biases are f16 on the device, so they are rounded
        // to f16 here and read back through `f16_to_f32` -- the
        // reference must use the number the kernel will see, not the
        // f32 one it was drawn from. Scale near 1/8 and bias near -1
        // keeps a nibble*scale + bias value inside roughly [-1, 1],
        // which is the range a real quantised weight lands in.
        let mut sc = vec![0u16; rows as usize * groups];
        let mut bi = vec![0u16; rows as usize * groups];
        for i in 0..rows as usize * groups {
            sc[i] = f32_to_f16(0.125 * (1.0 + 0.5 * rng.unit()));
            bi[i] = f32_to_f16(-1.0 + 0.25 * rng.unit());
        }

        // One activation block, sliced per batch size, so the M = 1
        // row is literally the first row of the M = 32 run and a
        // tiling bug shows as a batch-dependent answer on identical
        // input.
        let maxb = *batches.iter().max().unwrap() as usize;
        let xh: Vec<u16> = (0..maxb * cols as usize)
            .map(|_| f32_to_f16(rng.unit()))
            .collect();

        let weights = d.alloc(w_bytes + s_bytes * 2).unwrap();
        d.copy_in(&weights, &packed).unwrap();
        d.copy_in_at(&weights, w_bytes, &sc).unwrap();
        d.copy_in_at(&weights, w_bytes + s_bytes, &bi).unwrap();
        let x = d.alloc(maxb * cols as usize * 2).unwrap();
        d.copy_in(&x, &xh).unwrap();

        let p = OffQ4 {
            w: 0,
            s: w_bytes as u64,
            b: (w_bytes + s_bytes) as u64,
            bias: 0,
            rows,
            cols,
            group,
            has_bias: 0,
        };

        for &b in &batches {
            let out = d.alloc(b as usize * rows as usize * 2).unwrap();
            let mut pp = p;
            let (mut bb, mut xs, mut os) = (b, cols, rows);
            // SAFETY: argument list matches q4_gemm_batch_h(const uchar*,
            // const half*, half*, OffQ4, uint, uint, uint), and the grid
            // is the one serve.rs launches: one block per row, y tiled by
            // GEMM_MAXN sequences.
            unsafe {
                f.launch((rows, b.div_ceil(GEMM_MAXN), 1), (128, 1, 1), 0, &mut [
                    weights.ptr_arg(),
                    x.ptr_arg(),
                    out.ptr_arg(),
                    arg(&mut pp),
                    arg(&mut bb),
                    arg(&mut xs),
                    arg(&mut os),
                ])
                .unwrap();
            }
            d.sync().unwrap();
            let got: Vec<u16> = out.download(b as usize * rows as usize).unwrap();

            // The exact product, in f64. `mag` is the sum of the
            // absolute terms: the error is scaled by that rather than by
            // |ref| alone, because a dot product of 4096 signed terms can
            // land near zero by cancellation, and dividing by that near
            // zero reports a vast relative error for an answer that is
            // in fact correct to the last f16 bit. Scaling by the
            // magnitude the sum actually accumulated is the quantity the
            // f16 store's 2^-11 is a bound on.
            let mut worst = 0.0f64;
            let mut shown = 0usize;
            let mut bad = 0usize;
            for s in 0..b as usize {
                for r in 0..rows as usize {
                    let mut acc = 0.0f64;
                    let mut mag = 0.0f64;
                    for g in 0..groups {
                        let sv = f16_to_f32(sc[r * groups + g]) as f64;
                        let bv = f16_to_f32(bi[r * groups + g]) as f64;
                        for c in g * group as usize..(g + 1) * group as usize {
                            let w = nib[r * cols as usize + c] as f64 * sv + bv;
                            let xv = f16_to_f32(xh[s * cols as usize + c]) as f64;
                            acc += w * xv;
                            mag += (w * xv).abs();
                        }
                    }
                    let actual = f16_to_f32(got[s * rows as usize + r]) as f64;
                    let denom = if mag > 0.0 { mag } else { 1.0 };
                    let rel = (actual - acc).abs() / denom;
                    if rel > worst {
                        worst = rel;
                    }
                    if rel > GEMM_REL_TOL {
                        bad += 1;
                        if shown < 4 {
                            println!(
                                "    [{label} m={b}] seq {s} row {r}: \
expected {acc:.6}, got {actual:.6} (rel {rel:.3e})"
                            );
                            shown += 1;
                        }
                    }
                }
            }

            if bad == 0 {
                println!(
                    "  gemm {label:<13} K={cols:<5} N={rows:<5} M={b:<3} \
max rel {worst:.3e}  OK"
                );
            } else {
                println!(
                    "  gemm {label:<13} K={cols:<5} N={rows:<5} M={b:<3} \
max rel {worst:.3e}  MISMATCH in {bad} of {} values",
                    b as usize * rows as usize
                );
                failures += 1;
            }
        }
    }

    failures
}
