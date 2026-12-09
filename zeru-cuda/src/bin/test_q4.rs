//! Does the CUDA Q4 kernel agree with a CPU reference, and how fast is it?
//!
//! Correctness first: the kernel is checked against the same independent
//! dequantise-then-multiply reference the Metal version used. Only then is
//! bandwidth measured, against the 1607 GB/s roofline this machine showed.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/q4_mlx.ptx");

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4Params { n_rows: u32, n_cols: u32, group_size: u32 }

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

// Indices walk several parallel arrays, so the loop variable is the
// point rather than an accident.
#[allow(clippy::needless_range_loop)]
fn main() {
    let d = Device::new(0).expect("device");
    let m = d.load_module(PTX.as_bytes()).expect("load q4 ptx");
    let f = m.function("q4_mlx_matvec").expect("q4_mlx_matvec");

    // OLMoE expert shape.
    let (rows, cols, group) = (1024usize, 2048usize, 64usize);

    let mut rng = 0xC0FFEEu64;
    let mut rnd = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    };

    // Build quantised weights directly in MLX format.
    let words_per_row = cols / 8;
    let groups_per_row = cols / group;
    let mut words = vec![0u32; rows * words_per_row];
    let mut scales = vec![0u16; rows * groups_per_row];
    let mut biases = vec![0u16; rows * groups_per_row];
    let mut dequant = vec![0.0f32; rows * cols];

    for r in 0..rows {
        for g in 0..groups_per_row {
            let s = rnd() * 0.01;
            let b = rnd() * 0.05;
            scales[r*groups_per_row + g] = f32_to_f16(s);
            biases[r*groups_per_row + g] = f32_to_f16(b);
            let (sf, bf) = (f16_to_f32(scales[r*groups_per_row+g]),
                            f16_to_f32(biases[r*groups_per_row+g]));
            for i in 0..group {
                let c = g*group + i;
                let nib = ((rnd().abs() * 16.0) as u32).min(15);
                words[r*words_per_row + c/8] |= nib << (4*(c%8));
                dequant[r*cols + c] = nib as f32 * sf + bf;
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let xh: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();

    // CPU reference over the DEQUANTISED weights: the kernel cannot beat
    // its own quantisation error, and comparing to pre-quantisation values
    // would hide a real kernel bug inside quantisation noise.
    let want: Vec<f32> = (0..rows).map(|r| {
        (0..cols).map(|c| dequant[r*cols+c] * f16_to_f32(xh[c])).sum()
    }).collect();

    let mut dw = d.upload(&words).unwrap();
    let mut ds = d.upload(&scales).unwrap();
    let mut db = d.upload(&biases).unwrap();
    let mut dx = d.upload(&xh).unwrap();
    let mut dout = d.alloc(rows * 4).unwrap();
    let mut p = Q4Params { n_rows: rows as u32, n_cols: cols as u32,
                           group_size: group as u32 };

    let bytes = (rows*cols/2 + rows*groups_per_row*4) as f64;
    println!("Q4 matvec {rows} x {cols}, group {group}");
    println!("  reads {:.2} MB per call\n", bytes/1e6);
    println!("{:>8} {:>12} {:>10} {:>12} {:>10}",
             "threads", "ms", "GB/s", "% roofline", "max err");
    println!("{:->8} {:->12} {:->10} {:->12} {:->10}", "", "", "", "", "");

    for &threads in &[32u32, 64, 128, 256, 512] {
        let t = Timer::new().unwrap();
        let mut best = f64::MAX;
        for _ in 0..200 {
            t.tic();
            // SAFETY: argument list matches the kernel signature.
            unsafe {
                f.launch((rows as u32,1,1), (threads,1,1), 0, &mut [
                    dw.as_arg(), ds.as_arg(), db.as_arg(), dx.as_arg(),
                    dout.as_arg(),
                    &mut p as *mut Q4Params as *mut core::ffi::c_void,
                ]).expect("launch");
            }
            d.sync().unwrap();
            best = best.min(t.toc());
        }
        let got: Vec<f32> = dout.download(rows).unwrap();
        let err = got.iter().zip(&want)
            .map(|(a,b)| (a-b).abs() / b.abs().max(1e-3))
            .fold(0.0f32, f32::max);
        let gbs = bytes/best/1e9;
        println!("{:>8} {:>12.5} {:>10.1} {:>11.0}% {:>10.5}",
                 threads, best*1e3, gbs, gbs/1607.0*100.0, err);
        assert!(err < 0.02, "kernel disagrees with CPU reference: {err}");
    }
    println!("\ncorrectness: all configurations match the CPU reference");
}
