//! What should this machine do with this model?
//!
//! ```text
//! plan <artifact.zeru> [--restarts] [--device N]
//! ```
//!
//! Probes the hardware, reads the artifact's own memory plan, and prints
//! the configuration it would use along with the reason for each choice.
//! Sixteen environment knobs currently decide throughput and getting one
//! wrong is silent; this makes the decision explicit and inspectable
//! rather than automatic and hidden.

use zeru_cuda::plan::{plan, Machine};
use zeru_cuda::{Artifact, Device};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = a[1..].iter().filter(|x| !x.starts_with("--")).collect();
    let Some(path) = pos.first() else {
        eprintln!("usage: plan <artifact.zeru> [--restarts] [--device N]");
        eprintln!();
        eprintln!("  --restarts  the engine restarts often, so a weight holder");
        eprintln!("              pays for itself");
        std::process::exit(2);
    };
    let restarts = a.iter().any(|x| x == "--restarts");
    let dev: i32 = a
        .iter()
        .position(|x| x == "--device")
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let d = Device::new(dev).unwrap_or_else(|e| {
        eprintln!("device {dev}: {e}");
        std::process::exit(1)
    });

    // Opening maps the file and uploads the weights, which is more work
    // than planning needs -- but it is also the only code that validates
    // the header, and planning against an artifact that will not load
    // would be worse than slow.
    let art = Artifact::open(path, &d).unwrap_or_else(|e| {
        eprintln!("open {path}: {e}");
        std::process::exit(1)
    });

    let mut m = Machine::probe(&d, path);
    if let Some(gb) = std::env::var("ZERU_PRETEND_VRAM")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        // Plan for a smaller card than the one present. The streaming
        // half of the logic only runs when memory is tight, and the
        // machine it was developed on has 66 GB free.
        m.vram_free = (gb * 1e9) as u64;
        m.vram_total = m.vram_free;
        eprintln!("(pretending VRAM is {gb} GB)");
    }
    eprintln!("machine:");
    eprintln!("  {} x{}", m.gpu_name, m.gpus);
    eprintln!(
        "  VRAM {:.1} GB free of {:.1}",
        m.vram_free as f64 / 1e9,
        m.vram_total as f64 / 1e9
    );
    eprintln!("  host RAM {:.0} GB, {} cores", m.host_ram as f64 / 1e9, m.cores);
    eprintln!("  disk {:.0} GB free", m.disk_free as f64 / 1e9);
    eprintln!();

    let p = plan(art.header(), &m, restarts);
    eprintln!("plan:");
    p.explain();

    if p.refusal.is_some() {
        std::process::exit(1);
    }
}
