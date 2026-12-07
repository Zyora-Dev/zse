//! Where does the dequantising matvec's time go?
//!
//! Four variants on the same Qwen3 tensor shape, same grid, same block
//! size, differing only in how much work happens per loaded byte. The gaps
//! between them separate memory cost from unpack cost from the dot
//! product, instead of inferring it.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/matvec_ablate.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AbParams { w: u64, s: u64, b: u64, rows: u32, cols: u32, group: u32 }

fn main() {
    // Qwen3's q_proj: 4096 x 2048, the shape that is 48.5% of a token.
    // Repeated enough times to exceed the 40 MB L2, so this reaches HBM.
    let (rows, cols, group) = (65536usize, 2048usize, 64usize);

    let d = Device::new(0).unwrap();
    let m = d.load_module(PTX.as_bytes()).unwrap();
    let fns = ["v1_load", "v2_unpack", "v3_dot", "v4_novec"];
    let labels = [
        "load only",
        "+ unpack & scale",
        "+ dot (full kernel)",
        "full, scalar loads",
    ];

    let words = rows * cols / 8;
    let n_sc = rows * (cols / group);
    let w_bytes = words * 4;
    let total_bytes = w_bytes + n_sc * 2 * 2;

    println!("matvec ablation: {rows} rows x {cols} cols, group {group}");
    println!("  weights {:.1} MB, with scales/biases {:.1} MB",
             w_bytes as f64/1e6, total_bytes as f64/1e6);
    println!("  A100 L2 is 40 MB; measured roofline 1607 GB/s\n");

    let mut bytes = vec![0x5Au8; total_bytes];
    // Distinct values so nothing is trivially cached or folded.
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2654435761) >> 13) as u8;
    }
    let mut dw = d.upload(&bytes).unwrap();
    let xs: Vec<u16> = (0..cols).map(|i| (0x3000 + (i & 0x1FF)) as u16).collect();
    let mut dx = d.upload(&xs).unwrap();
    let mut out = d.alloc(rows * 4).unwrap();

    let threads: u32 = std::env::var("ZERU_THREADS").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(64);
    println!("threads per block: {threads}\n");
    println!("{:<22} {:>10} {:>12} {:>10} {:>10}",
             "variant", "ms", "GB/s", "% roofline", "vs load");
    println!("{:-<22} {:->10} {:->12} {:->10} {:->10}", "", "", "", "", "");

    let t = Timer::new().unwrap();
    let mut base = 0.0f64;
    for (i, (f, label)) in fns.iter().zip(labels.iter()).enumerate() {
        let func = m.function(f).unwrap();
        let mut p = AbParams {
            w: 0, s: w_bytes as u64, b: (w_bytes + n_sc*2) as u64,
            rows: rows as u32, cols: cols as u32, group: group as u32,
        };
        let mut best = f64::MAX;
        for _ in 0..30 {
            t.tic();
            // SAFETY: every variant shares this signature.
            unsafe {
                func.launch((rows as u32,1,1),(threads,1,1),0, &mut [
                    dw.as_arg(), dx.as_arg(), out.as_arg(), arg(&mut p)]).unwrap();
            }
            d.sync().unwrap();
            best = best.min(t.toc());
        }
        if i == 0 { base = best; }
        let gbs = total_bytes as f64 / best / 1e9;
        println!("{:<22} {:>10.3} {:>12.1} {:>9.0}% {:>9.2}x",
                 label, best*1e3, gbs, gbs/1607.0*100.0, best/base);
    }

    println!("\nThe gap between 'load only' and the full kernel is what");
    println!("dequantisation costs. If 'load only' is already far from the");
    println!("roofline, the problem is the access pattern, not the maths.");
}
