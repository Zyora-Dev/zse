//! `zeru` CLI. Two commands: synth (make a test artifact) and open (measure
//! the cold-start path).

use zeru_format::header::*;
use zeru_format::plan::*;
use zeru_runtime::{sys::now_ns, write::Builder, Artifact};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    match cmd {
        "synth" => {
            let path = args.get(2).map(String::as_str).unwrap_or("test.zeru");
            let gb: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2.0);
            synth(path, gb);
        }
        "phases" => {
            let path = args.get(2).map(String::as_str).unwrap_or("test.zeru");
            phases(path);
        }
        "open" => {
            let path = args.get(2).map(String::as_str).unwrap_or("test.zeru");
            let reps: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
            open_bench(path, reps);
        }
        _ => eprintln!("usage: zeru synth <path> [weight_gb] | zeru open <path> [reps]"),
    }
}

/// Separate open cost from teardown cost. The first is the cold-start
/// metric; the second is paid at exit and must not be counted as startup.
fn phases(path: &str) {
    let _warm = Artifact::open(path).expect("warm");
    drop(_warm);

    let mut opens = Vec::new();
    let mut drops = Vec::new();
    for _ in 0..30 {
        let t0 = now_ns();
        let a = Artifact::open(path).expect("open");
        let _ = a.header().shape.n_layers;
        let t1 = now_ns();
        drop(a);
        let t2 = now_ns();
        opens.push(t1 - t0);
        drops.push(t2 - t1);
    }
    opens.sort_unstable();
    drops.sort_unstable();
    println!(
        "open()  median {:>8.1} us",
        opens[opens.len() / 2] as f64 / 1000.0
    );
    println!(
        "drop()  median {:>8.1} us",
        drops[drops.len() / 2] as f64 / 1000.0
    );

    // Now with the weights actually touched, which is the honest case:
    // a real first token faults pages in.
    let a = Artifact::open(path).expect("open");
    let h = *a.header();
    let w = a.section(h.weights).expect("weights");
    let t0 = now_ns();
    // Touch one page per layer-ish stride, simulating first-token page faults.
    let stride = 16 * 1024;
    let mut acc = 0u64;
    let touch = (64 * 1024 * 1024).min(w.len());
    let mut i = 0;
    while i < touch {
        acc += w[i] as u64;
        i += stride;
    }
    let t1 = now_ns();
    println!(
        "fault 64MB of weights: {:>6.1} us (acc={acc})",
        (t1 - t0) as f64 / 1000.0
    );
}

/// Shape of a Qwen3-30B-A3B-like MoE: the model class the memory story
/// targets, and the one proven runnable on 16 GB.
fn moe_shape() -> ModelShape {
    ModelShape {
        n_layers: 48,
        d_model: 2048,
        n_heads: 32,
        n_kv_heads: 4,
        head_dim: 128,
        ffn_dim: 768,
        vocab_size: 151936,
        max_seq_len: 8192,
        window: 0,
        quant_group: 128,
        n_experts: 128,
        n_experts_active: 8,
    }
}

fn synth(path: &str, weight_gb: f64) {
    let shape = moe_shape();
    let weight_bytes = (weight_gb * 1024.0 * 1024.0 * 1024.0) as usize;

    // A plan with the numbers a real compiler would compute.
    let kv_bytes = shape.kv_bytes_per_token(2) * shape.max_seq_len as u64;
    let arena = 512 * 1024 * 1024 + kv_bytes;
    // Only active experts plus one layer of dense weights need to be resident.
    let active_frac = shape.n_experts_active as f64 / shape.n_experts as f64;
    let peak = arena + (weight_bytes as f64 * active_frac * 2.0) as u64;

    let plan = MemoryPlan {
        arena_bytes: arena,
        kv_bytes,
        mapped_weight_bytes: weight_bytes as u64,
        peak_resident_bytes: peak,
        n_buffers: 0,
        n_arenas: MemoryPlan::arenas_needed(
            weight_bytes as u64 + arena,
            zeru_format::DEFAULT_MAX_BUFFER_BYTES,
        )
        .max(1),
        max_buffer_bytes: zeru_format::DEFAULT_MAX_BUFFER_BYTES,
    };
    // SAFETY: MemoryPlan is repr(C) POD.
    let plan_bytes: [u8; core::mem::size_of::<MemoryPlan>()] =
        unsafe { core::mem::transmute_copy(&plan) };

    println!("synthesizing {path} ({weight_gb:.1} GB of weights)...");
    let t0 = now_ns();
    let h = Builder::new()
        .section("memory_plan", plan_bytes.to_vec())
        .section("tape", vec![0u8; 64 * 1024])
        .section("tensor_table", vec![0u8; 256 * 1024])
        .section("weights", vec![0u8; weight_bytes])
        .section("expert_index", vec![0u8; 48 * 128 * 16])
        .section("tokenizer", vec![0u8; 2 * 1024 * 1024])
        .write(path, shape, AttnKind::Gqa, QuantScheme::Q4)
        .expect("write failed");
    let dt = (now_ns() - t0) as f64 / 1e9;

    println!(
        "  wrote {:.2} GB in {:.2}s",
        h.weights.end() as f64 / 1e9,
        dt
    );
    println!("  arena      {:>8.2} GB", plan.arena_bytes as f64 / 1e9);
    println!("  kv cache   {:>8.2} GB", plan.kv_bytes as f64 / 1e9);
    println!(
        "  weights    {:>8.2} GB (mapped, not allocated)",
        plan.mapped_weight_bytes as f64 / 1e9
    );
    println!(
        "  peak resident {:>5.2} GB",
        plan.peak_resident_bytes as f64 / 1e9
    );
    println!(
        "  arenas     {:>8} (Metal max buffer is 9.53 GB on this M5)",
        plan.n_arenas
    );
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
