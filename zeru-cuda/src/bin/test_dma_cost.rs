//! What does a transfer cost beyond its bytes?
//!
//! At 8 slots a Qwen3 token misses ~210 experts, and one expert is nine
//! disjoint regions in the artifact (gate/up/down x weights/scales/
//! biases). Issued naively that is ~1900 copies per token against a 7.1 ms
//! budget, so submission overhead could dominate the transfer it is
//! meant to be measuring.
//!
//! This measures the fixed cost per copy directly, so the streaming curve
//! can be read as PCIe or as submission rather than guessed at.

use zeru_cuda::device::copy_async;
use zeru_cuda::*;

fn main() {
    let d = Device::new(
        std::env::var("ZERU_DEV").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
    )
    .expect("device");
    eprintln!("device: {}", d.name());

    // 0.885 MB is one Qwen3 expert for one projection, all three parts.
    // The nine-way split is what the sizes below bracket.
    let sizes: [(usize, &str); 5] = [
        (49_152, "scales/biases slice"),
        (98_304, "s+b together"),
        (786_432, "one projection's weights"),
        (885_000, "one expert, gathered"),
        (8_000_000, "nine experts, gathered"),
    ];

    let stream = d.stream_nonblocking().expect("stream");
    let big = 16 << 20;
    let dst = d.alloc(big).expect("dst");
    let mut src = d.alloc_pinned(big).expect("pinned");
    src.as_mut_slice()[0] = 1;

    println!();
    println!(
        "  {:>26}  {:>10}  {:>9}  {:>11}",
        "transfer", "bytes", "us each", "GB/s"
    );
    println!("  {:->26}  {:->10}  {:->9}  {:->11}", "", "", "", "");

    for (bytes, name) in sizes {
        // Warm up: the first copy of a size pays one-time setup.
        // SAFETY: src is pinned and untouched during the copy; bytes fits.
        unsafe { copy_async(&dst, &src, bytes, &stream, 0).unwrap() };
        d.sync().unwrap();

        let n = 500;
        let t = std::time::Instant::now();
        for _ in 0..n {
            // SAFETY: as above.
            unsafe { copy_async(&dst, &src, bytes, &stream, 0).unwrap() };
        }
        d.sync().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!(
            "  {name:>26}  {bytes:>10}  {us:>9.2}  {:>11.2}",
            bytes as f64 / (us / 1e6) / 1e9
        );
    }

    // The fixed cost: issue a copy of almost nothing. Whatever time this
    // takes is submission, not bandwidth.
    let n = 2000;
    // SAFETY: 16 bytes is within both buffers.
    unsafe { copy_async(&dst, &src, 16, &stream, 0).unwrap() };
    d.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..n {
        // SAFETY: as above.
        unsafe { copy_async(&dst, &src, 16, &stream, 0).unwrap() };
    }
    d.sync().unwrap();
    let fixed = t.elapsed().as_secs_f64() * 1e6 / n as f64;

    println!();
    println!("  fixed cost per copy: {fixed:.2} us");
    println!();
    // What that costs a token, at the measured miss counts.
    for (slots, misses) in [(8u32, 209.7f64), (16, 115.8), (24, 65.1), (32, 30.8)] {
        let naive = misses * 9.0 * fixed / 1e3;
        let gathered = misses * fixed / 1e3;
        println!(
            "  {slots:>2} slots, {misses:>5.1} miss/token:  9 copies each {naive:>6.2} ms  \
vs gathered {gathered:>5.2} ms",
        );
    }
    println!();
    println!("  (a token takes 7.1 ms with everything resident)");
}
