//! Does Zeru actually get the weight reuse the throughput equation predicts?
//!
//! Two implementations of the same packed-weight linear layer: independent
//! per-sequence passes, and a tiled pass that loads each weight block once
//! and applies it to every sequence. Batches 1, 2, 4, 8, 16, on a weight
//! matrix far larger than any cache.
//!
//! If the tiled version shows no advantage, batching will not help however
//! many sequences are queued.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/batched.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BatchParams {
    w: u64, s: u64, b: u64,
    rows: u32, cols: u32, group: u32, batch: u32,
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

fn main() {
    // A weight matrix far larger than L2 (40 MB on A100), so every pass
    // genuinely goes to HBM.
    // 75 MB, comfortably past the A100's 40 MB L2, so every pass goes to
    // HBM. An 18.9 MB matrix fit in L2 and both kernels read from cache,
    // which made the first version of this benchmark meaningless.
    let (rows, cols, group) = (32768usize, 4096usize, 64usize);
    let max_batch = 16usize;

    let d = Device::new(0).unwrap();
    let m = d.load_module(PTX.as_bytes()).unwrap();
    let f_naive = m.function("q4_matvec_naive").unwrap();
    let f_tiled = m.function("q4_matvec_tiled").unwrap();

    let words = rows * cols / 8;
    let n_sc = rows * (cols / group);
    let w_bytes = words * 4 + n_sc * 2 * 2;

    println!("weight matrix {rows} x {cols}, group {group}");
    println!("  {:.1} MB  (A100 L2 is 40 MB)",
             w_bytes as f64 / 1e6);
    println!("  measured roofline 1607 GB/s\n");

    // Layout: words, then scales, then biases, contiguous.
    let mut blob: Vec<u32> = Vec::with_capacity(words + n_sc);
    let mut rng = 0x5EEDu64;
    for _ in 0..words {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        blob.push((rng >> 32) as u32);
    }
    let w_off = 0u64;
    let s_off = (words * 4) as u64;
    let b_off = s_off + (n_sc * 2) as u64;

    let mut bytes: Vec<u8> = Vec::with_capacity(w_bytes);
    for v in &blob { bytes.extend_from_slice(&v.to_le_bytes()); }
    let scale = f32_to_f16(0.01);
    let bias = f32_to_f16(0.002);
    for _ in 0..n_sc { bytes.extend_from_slice(&scale.to_le_bytes()); }
    for _ in 0..n_sc { bytes.extend_from_slice(&bias.to_le_bytes()); }

    let mut dw = d.upload(&bytes).unwrap();
    let xs: Vec<u16> = (0..max_batch * cols)
        .map(|i| f32_to_f16(((i % 37) as f32 - 18.0) / 18.0)).collect();
    let mut dx = d.upload(&xs).unwrap();
    let mut out_n = d.alloc(max_batch * rows * 4).unwrap();
    let mut out_t = d.alloc(max_batch * rows * 4).unwrap();

    // Thread count matters as much as the algorithm: 64 threads over 128
    // quads gives each thread two loads, the same starvation that made
    // attention 822x slower than its bandwidth limit.
    let threads: u32 = std::env::var("ZERU_THREADS").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(256);
    println!("threads per block: {threads}\n");

    println!("{:>6} {:>12} {:>12} {:>10} {:>10} {:>9}",
             "batch", "naive ms", "tiled ms", "naive GB/s", "tiled GB/s", "speedup");
    println!("{:->6} {:->12} {:->12} {:->10} {:->10} {:->9}",
             "", "", "", "", "", "");

    let t = Timer::new().unwrap();
    for &b in &[1usize, 2, 4, 8, 16] {
        let mut p = BatchParams {
            w: w_off, s: s_off, b: b_off,
            rows: rows as u32, cols: cols as u32,
            group: group as u32, batch: b as u32,
        };

        let mut tn = f64::MAX;
        for _ in 0..20 {
            t.tic();
            // SAFETY: matches q4_matvec_naive.
            unsafe {
                f_naive.launch((rows as u32, b as u32, 1), (threads,1,1), 0, &mut [
                    dw.as_arg(), dx.as_arg(), out_n.as_arg(), arg(&mut p)]).unwrap();
            }
            d.sync().unwrap();
            tn = tn.min(t.toc());
        }

        let mut tt = f64::MAX;
        for _ in 0..20 {
            t.tic();
            // SAFETY: matches q4_matvec_tiled.
            unsafe {
                f_tiled.launch((rows as u32, 1, 1), (threads,1,1), 0, &mut [
                    dw.as_arg(), dx.as_arg(), out_t.as_arg(), arg(&mut p)]).unwrap();
            }
            d.sync().unwrap();
            tt = tt.min(t.toc());
        }

        // Naive moves the matrix once per sequence; tiled moves it once.
        let naive_bytes = w_bytes as f64 * b as f64;
        let tiled_bytes = w_bytes as f64;

        if b == 1 {
            // Both must agree before any timing is believed.
            let a: Vec<f32> = out_n.download(rows).unwrap();
            let c: Vec<f32> = out_t.download(rows).unwrap();
            let worst = a.iter().zip(&c)
                .map(|(x, y)| (x - y).abs() / x.abs().max(1e-3))
                .fold(0.0f32, f32::max);
            println!("  (correctness at batch 1: max relative difference {worst:.6})");
            assert!(worst < 1e-3, "kernels disagree: {worst}");
        }

        println!("{:>6} {:>12.3} {:>12.3} {:>10.1} {:>10.1} {:>8.2}x",
                 b, tn*1e3, tt*1e3,
                 naive_bytes/tn/1e9, tiled_bytes/tt/1e9, tn/tt);
    }

    println!("\nnaive GB/s counts the matrix once PER SEQUENCE: if that number");
    println!("stays flat as batch grows, the extra traffic is real and reuse is");
    println!("absent. tiled GB/s counts it once: if that rises, reuse is working.");
}
