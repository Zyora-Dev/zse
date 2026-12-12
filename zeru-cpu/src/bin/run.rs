//! Generate tokens on the CPU.
//!
//! Same contract as the Metal and CUDA `run` binaries: artifact,
//! prompt token ids, token count. Comparing their output on the same
//! artifact is how the backends are kept honest.

use zeru_cpu::Model;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: zeru-cpu-run <artifact.zeru> <id,id,...> [n_new]");
        std::process::exit(2);
    }
    let n_new: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(16);

    let t0 = std::time::Instant::now();
    let mut m = Model::open(&args[1]).unwrap_or_else(|e| {
        eprintln!("open artifact: {e}");
        std::process::exit(1);
    });
    let load = t0.elapsed();

    let prompt: Vec<u32> = args[2]
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    if prompt.is_empty() {
        eprintln!("no prompt tokens");
        std::process::exit(2);
    }

    let s = m.header().shape;
    eprintln!(
        "cpu: {} layers, d_model {}, vocab {}, loaded in {:.2?}",
        s.n_layers, s.d_model, s.vocab_size, load
    );

    // Feed the prompt, keeping only the last token's prediction.
    let t1 = std::time::Instant::now();
    let mut next = 0u32;
    for &t in &prompt {
        next = m.greedy(t);
    }
    let prefill = t1.elapsed();

    let t2 = std::time::Instant::now();
    let mut out = vec![next];
    for _ in 1..n_new {
        next = m.greedy(next);
        out.push(next);
    }
    let decode = t2.elapsed();

    println!(
        "{}",
        out.iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    eprintln!(
        "prefill {:.2?} ({} tokens), decode {:.2?} ({} tokens) = {:.1} tok/s",
        prefill,
        prompt.len(),
        decode,
        out.len() - 1,
        (out.len() - 1) as f64 / decode.as_secs_f64()
    );
}
