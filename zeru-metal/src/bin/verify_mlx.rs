//! Does Zeru's Q4 kernel agree with MLX on REAL checkpoint weights?
//!
//! Reads a dump of one OLMoE expert's gate_proj (weights, scales, biases),
//! an input vector, and the result MLX itself computed. If these disagree,
//! Zeru would produce plausible-looking garbage from a real model -- the
//! failure mode that no amount of synthetic testing catches.

use zeru_metal::*;

fn main() {
    let raw = std::fs::read("/tmp/mlx_ref.bin").expect("run the exporter first");
    let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let (rows, cols, group) = (u32_at(0) as usize, u32_at(4) as usize, u32_at(8) as usize);

    let mut o = 12;
    let n_words = rows * cols / 8;
    let words: Vec<u32> = (0..n_words).map(|i| u32_at(o + i * 4)).collect();
    o += n_words * 4;

    let n_sc = rows * (cols / group);
    let rd16 = |raw: &[u8], o: usize, n: usize| -> Vec<u16> {
        (0..n)
            .map(|i| u16::from_le_bytes([raw[o + i * 2], raw[o + i * 2 + 1]]))
            .collect()
    };
    let scales = rd16(&raw, o, n_sc);
    o += n_sc * 2;
    let biases = rd16(&raw, o, n_sc);
    o += n_sc * 2;
    let x_h = rd16(&raw, o, cols);
    o += cols * 2;
    let reference: Vec<f32> = (0..rows)
        .map(|i| f32::from_bits(u32_at(o + i * 4)))
        .collect();

    println!("loaded real OLMoE gate_proj: {rows} x {cols}, group {group}");

    // CPU check first: does our dequantise formula match MLX's?
    let deq = dequantize_mlx(&words, &scales, &biases, rows, cols, group);
    let xf: Vec<f32> = x_h
        .iter()
        .map(|&h| zeru_metal::matmul::f16_to_f32(h))
        .collect();
    let cpu: Vec<f32> = (0..rows)
        .map(|r| (0..cols).map(|c| deq[r * cols + c] * xf[c]).sum())
        .collect();

    let cpu_err = reference
        .iter()
        .zip(&cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  CPU dequantise vs MLX: max abs error {cpu_err:.6}");

    // Now the GPU kernel.
    let d = Device::new().unwrap();
    let lib = d.compile(Q4_MLX_MATMUL_SRC).expect("compile");
    let pipe = d.pipeline(&lib, "q4_mlx_matvec").expect("pipeline");

    let bw = d.buffer_from(&words, Storage::Shared).unwrap();
    let bs = d.buffer_from(&scales, Storage::Shared).unwrap();
    let bb = d.buffer_from(&biases, Storage::Shared).unwrap();
    let bx = d.buffer_from(&x_h, Storage::Shared).unwrap();
    let bo = d.new_buffer(rows * 4, Storage::Shared).unwrap();

    let p = Q4MlxParams::new(rows as u32, cols as u32, group as u32).unwrap();
    let cb = d.command_buffer();
    let e = cb.encoder();
    e.set_pipeline(&pipe);
    e.set_buffer(0, &bw);
    e.set_buffer(1, &bs);
    e.set_buffer(2, &bb);
    e.set_buffer(3, &bx);
    e.set_buffer(4, &bo);
    e.set_bytes(5, &p);
    e.dispatch((rows, 1, 1), (32, 1, 1));
    e.end();
    cb.commit_and_wait();

    // SAFETY: Shared buffer, GPU work complete.
    let gpu: &[f32] = unsafe { bo.as_slice() };

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst = 0usize;
    for r in 0..rows {
        let a = (gpu[r] - reference[r]).abs();
        if a > max_abs {
            max_abs = a;
            worst = r;
        }
        let rel = a / reference[r].abs().max(1e-3);
        max_rel = max_rel.max(rel);
    }

    println!("  GPU kernel vs MLX:     max abs error {max_abs:.6}");
    println!("                         max rel error {max_rel:.6}");
    println!(
        "  worst row {worst}: zeru {:.6} vs mlx {:.6}",
        gpu[worst], reference[worst]
    );
    println!("  sample: zeru {:?}", &gpu[..4]);
    println!("          mlx  {:?}", &reference[..4]);

    // f16 accumulation differences make exact equality impossible; this
    // tolerance is tight enough that a format error could not pass.
    if max_abs < 0.02 {
        println!("\n  PASS -- Zeru's Q4 kernel agrees with MLX on real weights.");
    } else {
        println!("\n  FAIL -- format mismatch, not rounding.");
        std::process::exit(1);
    }
}
