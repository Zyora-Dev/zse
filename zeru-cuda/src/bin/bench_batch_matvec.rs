//! Does batching the matvec actually amortise anything?
//!
//! The case for continuous batching rests on one claim: decode is
//! launch-bound, not bandwidth-bound, so serving B sequences from one
//! launch costs far less than B launches. That is a measurement, and
//! the rest of the work depends on it, so it is worth taking before
//! writing nine more kernels.
//!
//! Shapes are Qwen3-30B's: a 2048-column projection, 4096 rows.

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

    let (rows, cols, group) = (4096u32, 2048u32, 64u32);
    let words = (cols / 8) as usize;
    let groups = (cols / group) as usize;

    // One projection's worth of weights, laid out as the kernels expect.
    let w_bytes = rows as usize * words * 4;
    let s_bytes = rows as usize * groups * 2;
    let total = w_bytes + s_bytes * 2;
    let weights = d.alloc(total).expect("weights");
    let filler: Vec<u8> = (0..total).map(|i| (i * 31 % 251) as u8).collect();
    d.copy_in(&weights, &filler).expect("fill");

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

    let m = d.load_module(PTX.as_bytes()).expect("module");
    let f1 = m.function("q4_matvec_off_h").expect("single");
    let fb = m.function("q4_matvec_batch_h").expect("batched");

    const MAXB: usize = 32;
    let x = d.alloc(MAXB * cols as usize * 2).expect("x");
    let out = d.alloc(MAXB * rows as usize * 2).expect("out");
    let ones: Vec<u16> = vec![0x3c00; MAXB * cols as usize]; // 1.0 in f16
    d.copy_in(&x, &ones).expect("x fill");

    let iters = 200;
    println!();
    println!(
        "  {:>5}  {:>12}  {:>12}  {:>9}  {:>10}",
        "batch", "B x single", "batched", "speedup", "us/seq"
    );
    println!("  {:->5}  {:->12}  {:->12}  {:->9}  {:->10}", "", "", "", "", "");

    for &b in &[1usize, 2, 4, 8, 16, 32] {
        // B separate launches, which is what the engine does today.
        let single = || {
            for s in 0..b {
                let mut pp = p;
                // SAFETY: the argument list matches
                // q4_matvec_off_h(const uchar*, const half*, half*,
                // OffQ4), and the views lie inside their buffers.
                unsafe {
                    f1.launch((rows, 1, 1), (128, 1, 1), 0, &mut [
                        weights.ptr_arg(),
                        x.sub_arg(s * cols as usize * 2),
                        out.sub_arg(s * rows as usize * 2),
                        arg(&mut pp),
                    ])
                    .expect("single");
                }
            }
        };
        // One launch serving all B.
        let batched = || {
            let mut pp = p;
            let (mut bb, mut xs, mut os) = (b as u32, cols, rows);
            // SAFETY: matches q4_matvec_batch_h(const uchar*, const
            // half*, half*, OffQ4, uint, uint, uint).
            unsafe {
                fb.launch((rows, b as u32, 1), (128, 1, 1), 0, &mut [
                    weights.ptr_arg(),
                    x.ptr_arg(),
                    out.ptr_arg(),
                    arg(&mut pp),
                    arg(&mut bb),
                    arg(&mut xs),
                    arg(&mut os),
                ])
                .expect("batched");
            }
        };

        let time = |f: &dyn Fn()| -> f64 {
            f();
            d.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            d.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6 / iters as f64
        };

        let ts = time(&single);
        let tb = time(&batched);
        println!(
            "  {b:>5}  {ts:>10.2} us  {tb:>10.2} us  {:>8.2}x  {:>9.2}",
            ts / tb,
            tb / b as f64
        );
    }
    println!();
    println!("  A speedup near 1.0 would mean batching buys nothing here");
    println!("  and the rest of the work is not worth doing.");
}
