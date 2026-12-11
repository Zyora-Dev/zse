//! Does packing scales and biases beside the weights read faster?
//!
//! Our artifact keeps weights, scales and biases in three separate
//! arrays, so a row is three read streams. Q4_0 in llama.cpp packs a
//! block's scale next to its weights -- one stream. Measured on this
//! M5 we read at 54 GB/s and ollama at 112, against a 130 GB/s
//! roofline, so the layout is the leading suspect.
//!
//! Same weights, same arithmetic, same dispatch. Only the layout
//! differs.

use zeru_metal::*;

const SRC: &str = include_str!("../../bench_layout.metal");

fn main() {
    let d = device::Device::new().expect("metal device");
    let lib = d.compile(SRC).expect("shader");
    let p_split = d.pipeline(&lib, "split_layout").expect("split");
    let p_packed = d.pipeline(&lib, "packed_layout").expect("packed");

    // A Gemma-2 FFN shape, big enough to be out of cache.
    // Large enough to be well past any cache: 1.2 GB of weights,
    // the scale of a real model's full FFN stack.
    // 1.2 GB of weights: far past any cache, same scale as a real
    // model's full weight stream.
    let rows: u32 = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(524288);
    let cols: u32 = std::env::var("COLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2304);
    let grp = 64u32;
    let wpr = (cols >> 3) as usize;
    let gpr = (cols / grp) as usize;
    let wpg = (grp >> 3) as usize;

    // split: w[rows][wpr], sc[rows][gpr], bi[rows][gpr]
    let mut w = vec![0u32; rows as usize * wpr];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (i as u32).wrapping_mul(2654435761);
    }
    let sc = vec![0x3400u16; rows as usize * gpr];
    let bi = vec![0x3000u16; rows as usize * gpr];

    // packed: per group, wpg weights then one uint holding (scale,bias)
    let upb = wpg + 1;
    let mut blk = vec![0u32; rows as usize * gpr * upb];
    for r in 0..rows as usize {
        for g in 0..gpr {
            let base = (r * gpr + g) * upb;
            for j in 0..wpg {
                blk[base + j] = w[r * wpr + g * wpg + j];
            }
            blk[base + wpg] = 0x3400u32 | (0x3000u32 << 16);
        }
    }

    let x = vec![0x3800u16; cols as usize];

    let bw = d.buffer_from(&w, device::Storage::Shared).unwrap();
    let bsc = d.buffer_from(&sc, device::Storage::Shared).unwrap();
    let bbi = d.buffer_from(&bi, device::Storage::Shared).unwrap();
    let bblk = d.buffer_from(&blk, device::Storage::Shared).unwrap();
    let bx = d.buffer_from(&x, device::Storage::Shared).unwrap();
    let bo = d
        .new_buffer(rows as usize * 4, device::Storage::Shared)
        .unwrap();

    let wbytes = (rows as usize * wpr * 4) as f64;
    let sbbytes = (rows as usize * gpr * 4) as f64;
    let total = wbytes + sbbytes;
    println!("shape {rows} x {cols}, group {grp}");
    println!(
        "  weights {:.1} MB, scales+biases {:.1} MB, total {:.1} MB",
        wbytes / 1e6,
        sbbytes / 1e6,
        total / 1e6
    );
    println!();

    // One dispatch per command buffer measures the driver; many
    // dispatches in one buffer measure the kernel.
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let iters = if reps > 1 { 3 } else { 10 };
    for (name, packed) in [("split (current)", false), ("packed (one stream)", true)] {
        let pipe = if packed { &p_packed } else { &p_split };
        for _ in 0..2 {
            run_n(
                &d, pipe, packed, &bw, &bsc, &bbi, &bblk, &bx, &bo, rows, cols, grp, reps,
            );
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            run_n(
                &d, pipe, packed, &bw, &bsc, &bbi, &bblk, &bx, &bo, rows, cols, grp, reps,
            );
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters * reps) as f64;
        println!(
            "  {name:22} {ms:7.4} ms/dispatch   {:6.1} GB/s",
            total / (ms / 1e3) / 1e9
        );
    }
}

/// `reps` dispatches in ONE command buffer, one commit, one wait.
///
/// Timing a single dispatch per command buffer measures the driver
/// round-trip, not the kernel: a commit/waitUntilCompleted pair costs
/// hundreds of microseconds whatever the dispatch does. A 2.7 MB
/// matrix needs 0.023 ms of transfer at peak, so a 0.6 ms measurement
/// is 96% driver and says nothing about bandwidth.
#[allow(clippy::too_many_arguments)]
fn run_n(
    d: &device::Device,
    pipe: &device::Pipeline,
    packed: bool,
    bw: &device::Buffer,
    bsc: &device::Buffer,
    bbi: &device::Buffer,
    bblk: &device::Buffer,
    bx: &device::Buffer,
    bo: &device::Buffer,
    rows: u32,
    cols: u32,
    grp: u32,
    reps: usize,
) {
    let cb = d.command_buffer();
    let e = cb.encoder();
    for _ in 0..reps {
        e.set_pipeline(pipe);
        if packed {
            e.set_buffer(0, bblk);
            e.set_buffer(1, bx);
            e.set_buffer(2, bo);
            e.set_bytes(3, &rows);
            e.set_bytes(4, &cols);
            e.set_bytes(5, &grp);
        } else {
            e.set_buffer(0, bw);
            e.set_buffer(1, bsc);
            e.set_buffer(2, bbi);
            e.set_buffer(3, bx);
            e.set_buffer(4, bo);
            e.set_bytes(5, &rows);
            e.set_bytes(6, &cols);
            e.set_bytes(7, &grp);
        }
        e.dispatch((rows as usize, 1, 1), (32, 1, 1));
    }
    e.end();
    cb.commit_and_wait();
}

#[allow(clippy::too_many_arguments)]
fn run(
    d: &device::Device,
    pipe: &device::Pipeline,
    packed: bool,
    bw: &device::Buffer,
    bsc: &device::Buffer,
    bbi: &device::Buffer,
    bblk: &device::Buffer,
    bx: &device::Buffer,
    bo: &device::Buffer,
    rows: u32,
    cols: u32,
    grp: u32,
) {
    let cb = d.command_buffer();
    let e = cb.encoder();
    e.set_pipeline(pipe);
    if packed {
        e.set_buffer(0, bblk);
        e.set_buffer(1, bx);
        e.set_buffer(2, bo);
        e.set_bytes(3, &rows);
        e.set_bytes(4, &cols);
        e.set_bytes(5, &grp);
    } else {
        e.set_buffer(0, bw);
        e.set_buffer(1, bsc);
        e.set_buffer(2, bbi);
        e.set_buffer(3, bx);
        e.set_buffer(4, bo);
        e.set_bytes(5, &rows);
        e.set_bytes(6, &cols);
        e.set_bytes(7, &grp);
    }
    e.dispatch((rows as usize, 1, 1), (32, 1, 1));
    e.end();
    cb.commit_and_wait();
}
