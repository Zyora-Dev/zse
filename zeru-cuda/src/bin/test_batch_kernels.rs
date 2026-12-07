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
