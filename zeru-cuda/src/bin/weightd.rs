//! Hold a model's weights in VRAM so engines need not upload them.
//!
//! ```text
//! weightd <artifact.zeru> [device]
//! ```
//!
//! Loads once, then serves CUDA IPC handles over a unix socket until
//! killed. An engine started with ZERU_WEIGHTD=1 maps them in
//! microseconds instead of spending ~950 ms on a 17 GB upload.
//!
//! Runs in the foreground deliberately: it owns GPU memory for as long
//! as it lives, and a client that outlives it would be reading freed
//! memory. Making that lifetime visible in a terminal or a unit file is
//! safer than daemonising.

use zeru_cuda::ipc::{serve, Served};
use zeru_cuda::{Artifact, Device};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: weightd <artifact.zeru> [device]");
        std::process::exit(2);
    }
    let path = &a[1];
    let dev: i32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);

    let d = Device::new(dev).unwrap_or_else(|e| {
        eprintln!("device {dev}: {e}");
        std::process::exit(1)
    });
    eprintln!("device: {}", d.name());

    let t0 = std::time::Instant::now();
    let art = Artifact::open(path, &d).unwrap_or_else(|e| {
        eprintln!("open {path}: {e}");
        std::process::exit(1)
    });
    eprintln!("loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);

    let handle = d.ipc_handle(art.weights()).unwrap_or_else(|e| {
        eprintln!("ipc handle: {e}");
        std::process::exit(1)
    });

    let s = Served {
        artifact: path.clone(),
        len: art.weights().len(),
        device: dev,
        handle,
    };
    // `art` is held for the process's lifetime: dropping it would free
    // the very allocation the handles point at.
    if let Err(e) = serve(&s) {
        eprintln!("serve: {e}");
        std::process::exit(1);
    }
}
