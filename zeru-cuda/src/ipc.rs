//! Sharing weights between processes, so a restart does not re-upload.
//!
//! Uploading Qwen3's 17.17 GB costs ~950 ms on every start. A holder
//! process keeps them in VRAM and hands out a 64-byte CUDA IPC handle;
//! mapping it was measured at **0.23 ms for 2.15 GB**, so the upload
//! disappears rather than shrinking.
//!
//! The protocol is deliberately small, because it is a local trust
//! boundary and not a network one:
//!
//! ```text
//! client -> "GET <artifact-path>\n"
//! holder -> "OK <len> <device>\n" followed by 64 raw handle bytes
//!        -> "ERR <reason>\n"
//! ```
//!
//! The artifact path is the key: a holder serves exactly the file it
//! loaded, so a client that asks for a different one gets an error
//! rather than another model's weights. The content-keyed filename the
//! store produces already encodes quantization and format version, so
//! matching paths means matching bytes.
//!
//! The handle is only valid while the holder lives. A client that maps
//! it and outlives the holder would be reading freed memory, so the
//! holder is expected to run as long as any engine using it -- the same
//! contract a page cache has with the kernel.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

use crate::driver::CUipcMemHandle;

/// Default socket path. One per device, since a handle is device-local.
pub fn socket_path(device: i32) -> String {
    format!("/tmp/zeru-weights-{device}.sock")
}

/// What a holder is serving.
pub struct Served {
    pub artifact: String,
    pub len: usize,
    pub device: i32,
    pub handle: CUipcMemHandle,
}

/// Serve one allocation until the process is killed.
///
/// Blocks. Each connection is handled inline: the work is a 64-byte
/// write, so a thread per client would cost more than it saves.
pub fn serve(s: &Served) -> Result<(), String> {
    let path = socket_path(s.device);
    // A stale socket from a crashed holder blocks binding. Removing it
    // is safe here: a live holder would be accepting on it, which the
    // probe below checks before we take it over.
    if std::path::Path::new(&path).exists() {
        if UnixStream::connect(&path).is_ok() {
            return Err(format!("another holder is already serving {path}"));
        }
        eprintln!("removing a stale socket from a previous holder");
        let _ = std::fs::remove_file(&path);
    }
    let l = UnixListener::bind(&path).map_err(|e| format!("bind {path}: {e}"))?;
    eprintln!("holding {} ({:.2} GB) on device {}", s.artifact, s.len as f64 / 1e9, s.device);
    eprintln!("socket: {path}");

    // The socket file outlives the process that bound it, so a holder
    // that exits leaves a path accepting nothing -- the operator sees a
    // file and assumes a holder is up. `Cleanup` removes it on return,
    // and the signal handlers below cover SIGTERM and SIGINT, which is
    // how a holder is normally stopped.
    struct Cleanup(String);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(path.clone());
    install_signal_cleanup(&path);

    for c in l.incoming() {
        match c {
            Ok(mut stream) => {
                if let Err(e) = handle_one(&mut stream, s) {
                    eprintln!("client: {e}");
                }
            }
            Err(e) => eprintln!("accept: {e}"),
        }
    }
    Ok(())
}

/// Remove the socket on SIGTERM and SIGINT.
///
/// A signal handler may only call async-signal-safe functions, so this
/// uses `unlink` directly rather than `std::fs::remove_file`, and the
/// path is copied into a static buffer beforehand.
fn install_signal_cleanup(path: &str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static ARMED: AtomicBool = AtomicBool::new(false);
    static mut PATH: [u8; 256] = [0; 256];

    if ARMED.swap(true, Ordering::SeqCst) {
        return;
    }
    let b = path.as_bytes();
    if b.len() >= 255 {
        return;
    }
    // SAFETY: written once, before any handler can run, and read only
    // from the handler as a NUL-terminated C string.
    unsafe {
        PATH[..b.len()].copy_from_slice(b);
        PATH[b.len()] = 0;
    }

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn unlink(path: *const i8) -> i32;
        fn _exit(code: i32) -> !;
    }
    extern "C" fn on_signal(_sig: i32) {
        // SAFETY: unlink and _exit are async-signal-safe, and PATH was
        // written before the handler could be installed.
        unsafe {
            unlink(core::ptr::addr_of!(PATH) as *const i8);
            _exit(0)
        }
    }
    // SAFETY: installing a handler for two ordinary termination signals.
    unsafe {
        // Through a fn pointer rather than casting the item directly:
        // `on_signal as usize` on a function ITEM is a zero-sized
        // type's address, which is not guaranteed to be the code
        // address the kernel needs.
        let h: extern "C" fn(i32) = on_signal;
        signal(15, h as usize); // SIGTERM
        signal(2, h as usize); // SIGINT
    }
}

fn handle_one(stream: &mut UnixStream, s: &Served) -> Result<(), String> {
    let mut line = String::new();
    BufReader::new(&*stream)
        .read_line(&mut line)
        .map_err(|e| format!("read: {e}"))?;
    let line = line.trim();

    let Some(want) = line.strip_prefix("GET ") else {
        let _ = writeln!(stream, "ERR expected GET");
        return Err(format!("bad request: {line:?}"));
    };

    // Serve only the artifact this holder actually loaded. Paths are
    // compared after canonicalisation so a relative and an absolute
    // reference to the same file match.
    let same = canon(want) == canon(&s.artifact);
    if !same {
        let _ = writeln!(stream, "ERR holding a different artifact");
        return Err(format!("asked for {want}, holding {}", s.artifact));
    }

    writeln!(stream, "OK {} {}", s.len, s.device).map_err(|e| format!("write: {e}"))?;
    stream
        .write_all(&s.handle.0)
        .map_err(|e| format!("write handle: {e}"))?;
    Ok(())
}

fn canon(p: &str) -> String {
    Path::new(p)
        .canonicalize()
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_else(|_| p.to_string())
}

/// Is a holder serving this artifact right now?
///
/// Planning needs this: when the weights are already in VRAM the cold
/// start is 174 ms instead of 968, and that is a fact about the machine
/// rather than a preference to be guessed at.
pub fn holder_available(artifact: &str, device: i32) -> bool {
    let Ok(mut s) = UnixStream::connect(socket_path(device)) else {
        return false;
    };
    // The probe is the same GET the client sends; a holder with a
    // different model answers ERR, which is the answer we want.
    if writeln!(s, "GET {artifact}").is_err() {
        return false;
    }
    let mut head = String::new();
    BufReader::new(s).read_line(&mut head).ok();
    head.starts_with("OK ")
}

/// Ask a holder for an artifact's weights.
///
/// Returns `None` when no holder is running or it holds something else,
/// so the caller falls back to uploading. That fallback is what keeps
/// the holder optional rather than a dependency.
pub fn request(artifact: &str, device: i32) -> Option<(CUipcMemHandle, usize)> {
    let path = socket_path(device);
    let mut s = match UnixStream::connect(&path) {
        Ok(s) => s,
        Err(e) => {
            // A holder that died leaves its socket file behind, so the
            // connect fails rather than the path being absent. Say so:
            // the alternative symptom is a cold start five times slower
            // than expected with no explanation.
            if std::path::Path::new(&path).exists() {
                eprintln!("  weight holder: {path} exists but is not accepting ({e});");
                eprintln!("  the holder is not running. Uploading instead.");
            }
            return None;
        }
    };
    writeln!(s, "GET {artifact}").ok()?;

    // One reader for both parts: a second BufReader over the same socket
    // would discard whatever the first buffered past the newline, and
    // what follows the newline is the handle.
    let mut r = BufReader::new(s);
    let mut head = String::new();
    r.read_line(&mut head).ok()?;
    let head = head.trim().to_string();
    let mut parts = head.split_whitespace();
    if parts.next()? != "OK" {
        eprintln!("  weight holder: {head}");
        return None;
    }
    let len: usize = parts.next()?.parse().ok()?;

    let mut h = CUipcMemHandle::default();
    r.read_exact(&mut h.0).ok()?;
    Some((h, len))
}
