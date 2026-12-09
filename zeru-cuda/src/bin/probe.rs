//! What are we actually running on?
//!
//! Reports the device facts that constrain kernel design, the same ones
//! measured for Metal: SM count, warp size, shared memory per block, and
//! the achievable (not theoretical) memory bandwidth.

use zeru_cuda::*;

const STREAM_PTX: &str = include_str!("../../kernels/stream.ptx");

fn main() {
    let d = Device::new(0).expect("open device 0");
    let (maj, min) = d.compute_capability();
    println!("device: {}", d.name());
    println!("  compute capability {maj}.{min}  (sm_{maj}{min})");
    println!("  SMs {}  warp {}  max threads/block {}",
             d.sm_count(), d.warp_size(), d.max_threads_per_block());
    println!("  shared memory/block {} KB (default cap)",
             d.max_shared_per_block() / 1024);
    println!("  memory {:.1} GB", d.total_memory() as f64 / 1e9);
    println!("  theoretical peak bandwidth {:.0} GB/s", d.peak_bandwidth_gbps());
    println!();

    let m = d.load_module(STREAM_PTX.as_bytes()).expect("load stream.ptx");
    let f = m.function("stream_read").expect("stream_read");

    println!("measured read bandwidth (pure stream, min of 30):");
    println!("{:>8} {:>10} {:>10}", "MB", "ms", "GB/s");
    let mut peak = 0.0f64;
    for &mb in &[64usize, 256, 1024, 4096] {
        let bytes = mb * 1024 * 1024;
        let mut src = d.alloc(bytes).expect("alloc");
        src.zero().unwrap();
        let mut sink = d.alloc(1024).expect("sink");
        let mut n = (bytes / 16) as u32;

        let t = Timer::new().unwrap();
        let mut best = f64::MAX;
        for _ in 0..30 {
            t.tic();
            // SAFETY: matches stream_read(const uint4*, float*, unsigned).
            unsafe {
                f.launch(
                    (1024, 1, 1), (256, 1, 1), 0,
                    &mut [
                        src.as_arg(),
                        sink.as_arg(),
                        &mut n as *mut u32 as *mut core::ffi::c_void,
                    ],
                ).expect("launch");
            }
            d.sync().unwrap();
            best = best.min(t.toc());
        }
        let gbs = bytes as f64 / best / 1e9;
        peak = peak.max(gbs);
        println!("{:>8} {:>10.3} {:>10.1}", mb, best * 1e3, gbs);
    }
    println!("\nMEASURED PEAK: {peak:.0} GB/s");
    println!("Kernels are judged against this, not the theoretical figure.");
}
