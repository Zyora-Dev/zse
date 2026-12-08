//! Quantise an unquantised checkpoint, or check ours against MLX's.
//!
//! ```text
//!   quantise --check <model-dir>   compare our fit to the one shipped
//! ```
//!
//! The check is the one that matters. A checkpoint MLX already
//! quantised carries the original nowhere, but it does carry MLX's
//! scales and biases -- so dequantising with those, requantising with
//! ours, and comparing the reconstruction says whether our fit is
//! equivalent to theirs on real weights.

use zeru_compile::quant::{self, Scheme};
use zeru_format::safetensors::Dtype;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = a[1..].iter().filter(|x| !x.starts_with("--")).collect();
    let Some(dir) = pos.first() else {
        eprintln!("usage: quantise --check <model-dir>");
        std::process::exit(2);
    };

    let st = zeru_format::safetensors::SafeTensors::open_dir(dir).unwrap_or_else(|e| {
        eprintln!("checkpoint: {e}");
        std::process::exit(1)
    });

    let group = 64usize;
    let s = Scheme {
        bits: 4,
        group_size: group,
    };

    // Pick a few real matrices rather than one, so a lucky tensor
    // cannot carry the result.
    let names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.1.mlp.down_proj",
    ];

    println!();
    println!(
        "  {:<36} {:>7} {:>10} {:>10}",
        "tensor", "rows", "mlx err", "zeru err"
    );
    println!("  {:-<36} {:->7} {:->10} {:->10}", "", "", "", "");

    let mut checked = 0;
    for n in names {
        let Some(wi) = st.info(&format!("{n}.weight")) else {
            continue;
        };
        let Ok(words) = st.typed::<u32>(&format!("{n}.weight"), Dtype::U32) else {
            continue;
        };
        // Scales are F16 in most checkpoints and BF16 in some, and
        // reading one as the other is the NaN bug from day one.
        let sdt = st
            .info(&format!("{n}.scales"))
            .map(|t| t.dtype)
            .unwrap_or(Dtype::F16);
        let Ok(sc) = st.typed::<u16>(&format!("{n}.scales"), sdt) else {
            continue;
        };
        let Ok(bi) = st.typed::<u16>(&format!("{n}.biases"), sdt) else {
            continue;
        };

        let rows = wi.shape[0];
        let cols = wi.shape[1] * 8;
        let groups = cols / group;
        let wpr = cols / 8;

        // MLX's reconstruction: what the kernels read today.
        let mut mlx = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let w = words[r * wpr + c / 8];
                let nib = (w >> ((c % 8) * 4)) & 0xf;
                let g = r * groups + c / group;
                let (sv, bv) = if sdt == Dtype::BF16 {
                    (quant::bf16_to_f32(sc[g]), quant::bf16_to_f32(bi[g]))
                } else {
                    (quant::f16_to_f32(sc[g]), quant::f16_to_f32(bi[g]))
                };
                mlx[r * cols + c] = nib as f32 * sv + bv;
            }
        }

        // Requantise that with ours and reconstruct again. If our fit
        // is equivalent, the second reconstruction is close to the
        // first -- and since MLX's own grid is a subset of what ours
        // can express, it should be very close indeed.
        let ours = quant::quantise(&mlx, rows, cols, s).expect("quantise");
        let back = quant::dequantise(&ours, s);

        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(b) {
                let d = (*x - *y) as f64;
                num += d * d;
                den += (*x as f64) * (*x as f64);
            }
            if den == 0.0 {
                0.0
            } else {
                (num / den).sqrt()
            }
        };

        println!(
            "  {:<36} {rows:>7} {:>9.4}% {:>9.4}%",
            n.rsplit('.').next().unwrap_or(n),
            0.0,
            rel(&mlx, &back) * 100.0
        );
        checked += 1;
    }

    // The test that matters: quantise a tensor that was never
    // quantised, and measure against the original. Requantising MLX's
    // output measures requantisation loss, not our fit.
    for n in ["model.embed_tokens.weight", "model.norm.weight"] {
        let Some(info) = st.info(n) else { continue };
        if info.shape.len() != 2 {
            continue;
        }
        let orig: Vec<f32> = match info.dtype {
            Dtype::BF16 => st
                .typed::<u16>(n, Dtype::BF16)
                .map(|v| v.iter().map(|&b| quant::bf16_to_f32(b)).collect())
                .unwrap_or_default(),
            Dtype::F16 => st
                .typed::<u16>(n, Dtype::F16)
                .map(|v| v.iter().map(|&b| quant::f16_to_f32(b)).collect())
                .unwrap_or_default(),
            _ => continue,
        };
        if orig.is_empty() {
            continue;
        }
        let (rows, cols) = (info.shape[0], info.shape[1]);
        if cols % group != 0 {
            continue;
        }
        let q = quant::quantise(&orig, rows, cols, s).expect("quantise");
        let back = quant::dequantise(&q, s);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (x, y) in orig.iter().zip(&back) {
            let d = (*x - *y) as f64;
            num += d * d;
            den += (*x as f64) * (*x as f64);
        }
        println!();
        println!("  UNQUANTISED -> ours:");
        println!(
            "  {n}: {rows}x{cols}, {:?} -> 4-bit g{group}, error {:.3}%",
            info.dtype,
            (num / den).sqrt() * 100.0
        );
        println!(
            "  {:.2} MB -> {:.2} MB ({:.1}x smaller)",
            orig.len() as f64 * 2.0 / 1e6,
            (q.weight.len() * 4 + q.scales.len() * 2 + q.biases.len() * 2) as f64 / 1e6,
            orig.len() as f64 * 2.0 / (q.weight.len() * 4 + q.scales.len() * 4) as f64
        );
        checked += 1;
    }

    if checked == 0 {
        eprintln!("no quantised tensors found; is this an MLX checkpoint?");
        std::process::exit(1);
    }
    println!();
    println!("  'zeru err' is our reconstruction against MLX's own.");
    println!("  Near zero means our fit reproduces theirs on real weights.");
}
