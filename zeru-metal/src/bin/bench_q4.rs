//! What is the ceiling for a 4-bit expert matmul?
//!
//! Decode is batch-1: one token, so each weight is read once and used for a
//! single multiply-add. That is ~0.5 FLOP per byte, far below the GPU's
//! compute/bandwidth ratio, so the kernel is purely memory-bound and the
//! only question is how fast 4-bit weights can be streamed and unpacked.
//!
//! This measures the pure-read ceiling for the same byte volume, so the
//! real kernel has something honest to be compared against.

use zeru_metal::*;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Streams the same bytes a Q4 matmul would read, without unpacking.
// Establishes the ceiling the real kernel is measured against.
kernel void stream_q4(device const uint4* w [[buffer(0)]],
                      device float* sink    [[buffer(1)]],
                      constant uint& n16    [[buffer(2)]],
                      uint3 gid [[thread_position_in_grid]],
                      uint3 gsz [[threads_per_grid]])
{
    uint4 acc = uint4(0);
    for (uint i = gid.x; i < n16; i += gsz.x) acc ^= w[i];
    if (gid.x == 0) sink[0] = float(acc.x + acc.y + acc.z + acc.w);
}
"#;

fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(SRC).unwrap();
    let pipe = d.pipeline(&lib, "stream_q4").unwrap();

    // Qwen3-30B-A3B expert: ffn 768, hidden 2048, 3 matrices, 4-bit.
    let ffn = 768usize;
    let hidden = 2048usize;
    let mats = 3usize;
    let params = ffn * hidden * mats;
    let w_bytes = params / 2; // 4-bit
    let scale_bytes = params / 64 * 2; // one f16 scale per 64 weights
    let expert_bytes = w_bytes + scale_bytes;

    println!("Qwen3-30B-A3B expert: ffn {ffn} x hidden {hidden} x {mats} matrices");
    println!(
        "  {} params, {:.2} MB at 4-bit (+{:.2} MB scales)",
        params,
        w_bytes as f64 / 1e6,
        scale_bytes as f64 / 1e6
    );
    println!(
        "  8 active experts/layer x 48 layers = {:.1} MB read per token\n",
        expert_bytes as f64 * 8.0 * 48.0 / 1e6
    );

    println!("{:>10} {:>10} {:>10} {:>12}", "experts", "MB", "ms", "GB/s");
    println!("{:->10} {:->10} {:->10} {:->12}", "", "", "", "");

    for &n_experts in &[8usize, 64, 384] {
        let bytes = expert_bytes * n_experts;
        let n16 = bytes / 16;
        let buf = d.new_buffer(bytes, Storage::Shared).unwrap();
        // SAFETY: Shared buffer, no GPU work in flight.
        unsafe { core::ptr::write_bytes(buf.contents() as *mut u8, 0xA5, bytes) };
        let sink = d.new_buffer(64, Storage::Shared).unwrap();

        let mut best = f64::MAX;
        for _ in 0..30 {
            let cb = d.command_buffer();
            let e = cb.encoder();
            e.set_pipeline(&pipe);
            e.set_buffer(0, &buf);
            e.set_buffer(1, &sink);
            e.set_bytes(2, &(n16 as u32));
            e.dispatch((2048, 1, 1), (64, 1, 1));
            e.end();
            cb.commit_and_wait();
            best = best.min(cb.gpu_time());
        }
        println!(
            "{:>10} {:>10.1} {:>10.3} {:>12.1}",
            n_experts,
            bytes as f64 / 1e6,
            best * 1e3,
            bytes as f64 / best / 1e9
        );
    }

    // --- the real kernel ---
    println!("\n=== actual q4_matvec kernel ===");
    let klib = d.compile(Q4_MATMUL_SRC).expect("q4 compile");
    let kpipe = d.pipeline(&klib, "q4_matvec").expect("q4 pipeline");

    let group = 64usize;
    let qp = Q4Params::new(ffn as u32, hidden as u32, group as u32).unwrap();
    let packed = vec![0x5Au8; qp.weight_bytes()];
    let scales = vec![0x3C00u16; qp.scale_count()];
    let xh = vec![0x3C00u16; hidden];

    let bw = d.buffer_from(&packed, Storage::Shared).unwrap();
    let bs = d.buffer_from(&scales, Storage::Shared).unwrap();
    let bx = d.buffer_from(&xh, Storage::Shared).unwrap();
    let bo = d.new_buffer(ffn * 4, Storage::Shared).unwrap();

    let read_bytes = qp.weight_bytes() + qp.scale_count() * 2;
    println!(
        "{:>10} {:>10} {:>12} {:>12}",
        "threads", "ms", "GB/s", "% roofline"
    );
    println!("{:->10} {:->10} {:->12} {:->12}", "", "", "", "");
    for &t in &[32usize, 64, 128, 256] {
        let mut best = f64::MAX;
        for _ in 0..50 {
            let cb = d.command_buffer();
            let e = cb.encoder();
            e.set_pipeline(&kpipe);
            e.set_buffer(0, &bw);
            e.set_buffer(1, &bs);
            e.set_buffer(2, &bx);
            e.set_buffer(3, &bo);
            e.set_bytes(4, &qp);
            e.dispatch((ffn, 1, 1), (t, 1, 1));
            e.end();
            cb.commit_and_wait();
            best = best.min(cb.gpu_time());
        }
        let gbs = read_bytes as f64 / best / 1e9;
        println!(
            "{:>10} {:>10.4} {:>12.1} {:>11.0}%",
            t,
            best * 1e3,
            gbs,
            gbs / 128.7 * 100.0
        );
    }

    // What the per-token budget implies.
    let per_token = expert_bytes as f64 * 8.0 * 48.0;
    println!("\nIf a Q4 matmul hits the measured 130 GB/s roofline:");
    println!(
        "  {:.2} ms/token for experts alone -> {:.0} tok/s ceiling",
        per_token / 130e9 * 1e3,
        130e9 / per_token
    );
    println!("At 60% of roofline (where attention landed):");
    println!(
        "  {:.2} ms/token -> {:.0} tok/s",
        per_token / 78e9 * 1e3,
        78e9 / per_token
    );
}
