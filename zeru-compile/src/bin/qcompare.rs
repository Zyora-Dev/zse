//! Compare our quantiser against MLX's on the same weights.
//!
//! MLX ships a quantised checkpoint; the raw BF16 of the same model is
//! the ground truth both approximate. Dequantising each against that
//! original tensor is the comparison that settles which is more
//! accurate -- a handful of sample completions does not, as judging
//! "Belgium" against "Paris" showed when both were in fact running
//! through a broken attention kernel.

use zeru_compile::quant::{dequantise, quantise, Quantised, Scheme};
use zeru_format::safetensors::{Dtype, SafeTensors};

fn rel_rms(orig: &[f32], back: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x, y) in orig.iter().zip(back) {
        let d = (*x - *y) as f64;
        num += d * d;
        den += (*x as f64) * (*x as f64);
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16(bits: u16) -> f32 {
    let s = ((bits >> 15) as u32) << 31;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x3ff) as u32;
    if e == 0 {
        return f32::from_bits(s) + (m as f32) * 5.960_464_5e-8;
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

fn read_f32(st: &SafeTensors, name: &str) -> Option<Vec<f32>> {
    let info = st.info(name)?;
    match info.dtype {
        Dtype::BF16 => Some(
            st.typed::<u16>(name, Dtype::BF16)
                .ok()?
                .iter()
                .map(|&b| bf16(b))
                .collect(),
        ),
        Dtype::F16 => Some(
            st.typed::<u16>(name, Dtype::F16)
                .ok()?
                .iter()
                .map(|&b| f16(b))
                .collect(),
        ),
        Dtype::F32 => st.typed::<f32>(name, Dtype::F32).ok(),
        _ => None,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (raw_dir, mlx_dir) = (
        a.get(1).expect("usage: qcompare <raw-dir> <mlx-dir>"),
        a.get(2).expect("usage: qcompare <raw-dir> <mlx-dir>"),
    );
    let raw = SafeTensors::open_dir(raw_dir).expect("raw checkpoint");
    let mlx = SafeTensors::open_dir(mlx_dir).expect("mlx checkpoint");
    let s = Scheme {
        bits: 4,
        group_size: 64,
    };

    println!("relative RMS error against the raw BF16 weights");
    println!("{:<46} {:>8} {:>8}", "tensor", "ours", "mlx");
    let (mut n, mut so, mut sm) = (0usize, 0.0f64, 0.0f64);

    let mut names: Vec<String> = raw.names().cloned().collect();
    names.sort();
    for key in names {
        if !key.ends_with(".weight") || !key.contains("layers.0.") {
            continue;
        }
        let Some(info) = raw.info(&key) else { continue };
        if info.shape.len() != 2 || info.shape[1] % s.group_size != 0 {
            continue;
        }
        let (rows, cols) = (info.shape[0], info.shape[1]);
        let Some(orig) = read_f32(&raw, &key) else {
            continue;
        };

        // Ours: quantise the raw tensor, dequantise, compare.
        let Ok(q) = quantise(&orig, rows, cols, s) else {
            continue;
        };
        let ours = rel_rms(&orig, &dequantise(&q, s));

        // MLX: dequantise what it shipped, compare to the same raw.
        let base = key.trim_end_matches(".weight");
        let (Ok(w), Ok(sc), Ok(bi)) = (
            mlx.typed::<u32>(&key, Dtype::U32),
            mlx.typed::<u16>(&format!("{base}.scales"), Dtype::F16),
            mlx.typed::<u16>(&format!("{base}.biases"), Dtype::F16),
        ) else {
            continue;
        };
        let mq = Quantised {
            weight: w,
            scales: sc,
            biases: bi,
            rows,
            cols,
        };
        let back = dequantise(&mq, s);
        if back.len() != orig.len() {
            continue;
        }
        let m = rel_rms(&orig, &back);

        let short = key.replace("model.layers.0.", "");
        println!("{short:<46} {:>7.2}% {:>7.2}%", ours * 100.0, m * 100.0);
        so += ours;
        sm += m;
        n += 1;
    }
    if n > 0 {
        println!("{:-<64}", "");
        println!(
            "{:<46} {:>7.2}% {:>7.2}%",
            format!("mean over {n} tensors"),
            so / n as f64 * 100.0,
            sm / n as f64 * 100.0
        );
    } else {
        println!("no comparable tensors found");
    }
}
