//! What does a commit_and_wait actually cost?
//!
//! `generate` does 34 of them per token. If each costs ~0.7 ms that alone
//! explains the whole gap against MLX, and the fix is structural (fewer
//! round trips) rather than kernel tuning.

use zeru_metal::*;

const TRIVIAL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void nop(device float* x [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
    if (g.x == 0) x[0] = x[0] + 1.0f;
}
"#;

fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(TRIVIAL).unwrap();
    let pipe = d.pipeline(&lib, "nop").unwrap();
    let buf = d.new_buffer(64, Storage::Shared).unwrap();

    // Cost of one commit_and_wait with a trivial kernel.
    let n = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..n {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&pipe);
        e.set_buffer(0, &buf);
        e.dispatch((1, 1, 1), (1, 1, 1));
        e.end();
        cb.commit_and_wait();
    }
    let per_sync = t0.elapsed().as_secs_f64() / n as f64;
    println!("one commit_and_wait: {:.3} ms", per_sync * 1e3);

    // Cost of many dispatches inside ONE command buffer.
    let t1 = std::time::Instant::now();
    for _ in 0..n {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&pipe);
        e.set_buffer(0, &buf);
        for _ in 0..34 {
            e.dispatch((1, 1, 1), (1, 1, 1));
        }
        e.end();
        cb.commit_and_wait();
    }
    let batched = t1.elapsed().as_secs_f64() / n as f64;
    println!("34 dispatches, 1 sync: {:.3} ms", batched * 1e3);

    println!();
    println!(
        "34 separate syncs would cost: {:.2} ms/token",
        per_sync * 34.0 * 1e3
    );
    println!(
        "34 dispatches batched:        {:.2} ms/token",
        batched * 1e3
    );
    println!(
        "potential saving:             {:.2} ms/token",
        (per_sync * 34.0 - batched) * 1e3
    );
    println!();
    println!("measured generate: 31.7 ms/token");
    println!("MLX:                6.9 ms/token");
}
