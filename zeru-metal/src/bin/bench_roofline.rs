//! What is this GPU's actual memory bandwidth?
//!
//! A pure streaming kernel: read N bytes, write almost nothing. Whatever
//! this achieves is the ceiling every memory-bound kernel is measured
//! against. Spec sheets are not measurements.

use zeru_metal::*;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Each thread reads a strided run of float4 and accumulates, so the
// compiler cannot elide the loads. One value written per threadgroup.
kernel void stream(device const float4* src [[buffer(0)]],
                   device float* sink       [[buffer(1)]],
                   constant uint& n4        [[buffer(2)]],
                   uint3 gid [[thread_position_in_grid]],
                   uint3 gsz [[threads_per_grid]])
{
    float4 acc = float4(0.0f);
    for (uint i = gid.x; i < n4; i += gsz.x) acc += src[i];
    const float s = acc.x + acc.y + acc.z + acc.w;
    if (gid.x == 0) sink[0] = s;
}
"#;

fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(SRC).unwrap();
    let pipe = d.pipeline(&lib, "stream").unwrap();

    println!("measuring achievable read bandwidth on {}\n", d.name());
    println!("{:>8} {:>10} {:>10}", "MB", "ms", "GB/s");
    println!("{:->8} {:->10} {:->10}", "", "", "");

    let mut peak = 0.0f64;
    for &mb in &[16usize, 64, 256, 1024] {
        let bytes = mb * 1024 * 1024;
        let n4 = bytes / 16;
        let buf = d.new_buffer(bytes, Storage::Shared).unwrap();
        // Touch it so pages are faulted in before timing.
        // SAFETY: Shared buffer, no GPU work in flight.
        unsafe {
            core::ptr::write_bytes(buf.contents() as *mut u8, 1, bytes);
        }
        let sink = d.new_buffer(64, Storage::Shared).unwrap();

        let threads = 256usize;
        let groups = 2048usize;
        let mut best = f64::MAX;
        for _ in 0..30 {
            let cb = d.command_buffer();
            let e = cb.encoder();
            e.set_pipeline(&pipe);
            e.set_buffer(0, &buf);
            e.set_buffer(1, &sink);
            e.set_bytes(2, &(n4 as u32));
            e.dispatch((groups, 1, 1), (threads, 1, 1));
            e.end();
            cb.commit_and_wait();
            best = best.min(cb.gpu_time());
        }
        let gbs = bytes as f64 / best / 1e9;
        peak = peak.max(gbs);
        println!("{:>8} {:>10.3} {:>10.1}", mb, best * 1e3, gbs);
    }
    println!("\nPEAK MEASURED: {peak:.0} GB/s");
    println!("Any memory-bound kernel below ~70% of this is leaving speed on the table.");
}
