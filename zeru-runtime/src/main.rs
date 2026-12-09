//! `zeru-dev`: synth (make a test artifact) and open (measure the
//! cold-start path). Renamed from `zeru`, which the user-facing CLI in
//! zeru-compile now owns.

use zeru_format::plan::*;
use zeru_runtime::{sys::now_ns, Artifact};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).map(String::as_str);
    let reps: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);

    let Some(path) = path else {
        eprintln!("usage: zeru <artifact.zeru> [reps]");
        eprintln!();
        eprintln!("Artifacts are produced by `zeruc <model-dir> <out.zeru>`.");
        eprintln!("This measures the cold-start path: open, validate, mmap.");
        std::process::exit(2);
    };
    open_bench(path, reps);
}

fn open_bench(path: &str, reps: u32) {
    // One warm pass to fault in the header page, then measure.
    match Artifact::open(path) {
        Ok(_) => {}
        Err(e) => {
            eprintln!("open failed: {e:?}");
            std::process::exit(1);
        }
    }

    let mut samples = Vec::with_capacity(reps as usize);
    for _ in 0..reps {
        let t0 = now_ns();
        let a = Artifact::open(path).expect("open");
        // Touch the header so we measure something usable, not a lazy map.
        let _ = a.header().shape.n_layers;
        samples.push(now_ns() - t0);
        drop(a);
    }
    samples.sort_unstable();

    let a = Artifact::open(path).expect("open");
    let h = a.header();
    let plan_bytes = a.section(h.memory_plan).expect("memory_plan section");
    // SAFETY: section is at least size_of::<MemoryPlan>() and POD.
    let plan: MemoryPlan =
        unsafe { core::ptr::read_unaligned(plan_bytes.as_ptr() as *const MemoryPlan) };

    println!("artifact: {path}");
    println!("  file size     {:>8.2} GB", a.file_len() as f64 / 1e9);
    println!(
        "  layers {}  experts {}/{}  ctx {}",
        h.shape.n_layers, h.shape.n_experts_active, h.shape.n_experts, h.shape.max_seq_len
    );
    println!();
    println!("open() latency over {reps} reps:");
    println!("  min    {:>8.1} us", samples[0] as f64 / 1000.0);
    println!(
        "  median {:>8.1} us",
        samples[samples.len() / 2] as f64 / 1000.0
    );
    println!(
        "  p95    {:>8.1} us",
        samples[samples.len() * 95 / 100] as f64 / 1000.0
    );
    println!(
        "  max    {:>8.1} us",
        samples[samples.len() - 1] as f64 / 1000.0
    );
    println!();

    let m16: u64 = 16 * 1024 * 1024 * 1024;
    let usable = (m16 as f64 * 0.75) as u64; // leave headroom for the OS
    println!("fit on this machine (16 GB, ~75% usable):");
    println!(
        "  peak resident {:>6.2} GB  -> {}",
        plan.peak_resident_bytes as f64 / 1e9,
        if plan.fits_in(usable) {
            "FITS"
        } else {
            "DOES NOT FIT"
        }
    );
    let stream = plan.streaming_bytes_per_token(usable);
    if stream > 0 {
        println!("  streams {:.2} GB/token from disk", stream as f64 / 1e9);
    } else {
        println!("  fully resident, no streaming");
    }
}
