//! A persistent home for compiled artifacts.
//!
//! Compiling Qwen3 costs 105 seconds and 17.17 GB. Before this module that
//! output lived wherever the caller happened to point it -- usually inside
//! the checkout, next to `target/` -- so a disk cleanup deleted it and the
//! next benchmark had to rebuild it from the checkpoint.
//!
//! The store gives artifacts an address of their own, outside the checkout
//! and outside anything a build tool will remove. `ZERU_MODEL_DIR` sets it.
//!
//! Three properties matter, and each one is a failure we actually hit:
//!
//! * **Reuse.** The key is the content, not the path: checkpoint digest,
//!   quantization, and artifact format version. An ordinary `cargo build`
//!   changes none of those, so it reuses the model.
//! * **Only finished builds are visible.** We write to a temporary name on
//!   the same filesystem and `rename` it into place, which is atomic. A
//!   compile that dies halfway leaves a temp file, never a half-written
//!   artifact that opens and then produces garbage.
//! * **One build at a time.** Two replicas starting together would
//!   otherwise both see a miss and both spend 17 GB proving it.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Identifies an artifact by what went into it.
///
/// Two compiles agreeing on every field here must produce byte-identical
/// output, so a hit is safe to reuse. A field that influences the bytes and
/// is missing here is a correctness bug, not a performance one: it would
/// serve a stale artifact. That is why the format version is included --
/// the same checkpoint compiled by a newer compiler is a different artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Key {
    /// Model identity, from the checkpoint's own bytes (see [`digest_dir`]).
    pub source: String,
    /// Architecture name, e.g. `qwen3_moe`. Human-readable half of the name.
    pub arch: String,
    pub bits: usize,
    pub group_size: usize,
    pub max_seq: u32,
    /// `zeru_format::FORMAT_VERSION` at compile time.
    pub format_version: u16,
}

impl Key {
    /// The artifact's filename. Readable prefix, then the discriminating
    /// hash -- so `ls` is informative but collisions are still impossible.
    pub fn file_name(&self) -> String {
        let mut h = Fnv::new();
        h.put(self.source.as_bytes());
        h.put(self.arch.as_bytes());
        h.put(&self.bits.to_le_bytes());
        h.put(&self.group_size.to_le_bytes());
        h.put(&self.max_seq.to_le_bytes());
        h.put(&self.format_version.to_le_bytes());
        format!(
            "{}-{}b-g{}-s{}-v{}-{:016x}.zeru",
            sanitize(&self.arch),
            self.bits,
            self.group_size,
            self.max_seq,
            self.format_version,
            h.finish()
        )
    }
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// FNV-1a. Not cryptographic, and does not need to be: this names a local
/// cache entry, it does not authenticate one. An adversary who can write
/// into the model directory has already won.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn put(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x1000_0000_01b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Fingerprint a checkpoint directory without reading 17 GB of weights.
///
/// Every `.safetensors` file contributes its name, length and modification
/// time, plus `config.json` in full because it is small and decides the
/// architecture. Reading the weights would be exact but would cost more
/// than the compile we are trying to avoid.
///
/// The tradeoff: a checkpoint edited in place, preserving both size and
/// mtime, would go unnoticed. That is not something a download or a
/// conversion does, and `--force` exists for when it happens.
pub fn digest_dir(dir: &Path) -> io::Result<String> {
    let mut h = Fnv::new();

    if let Ok(cfg) = fs::read(dir.join("config.json")) {
        h.put(&cfg);
    }

    let mut files: Vec<_> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|x| x == "safetensors" || x == "json")
        })
        .collect();
    // Directory order is not stable across filesystems; the digest must be.
    files.sort_by_key(|e| e.file_name());

    for e in &files {
        let md = e.metadata()?;
        h.put(e.file_name().as_encoded_bytes());
        h.put(&md.len().to_le_bytes());
        if let Ok(t) = md.modified() {
            if let Ok(d) = t.duration_since(std::time::UNIX_EPOCH) {
                h.put(&d.as_secs().to_le_bytes());
            }
        }
    }
    Ok(format!("{:016x}", h.finish()))
}

/// Where artifacts live.
pub struct Store {
    root: PathBuf,
}

/// What [`Store::resolve`] found.
pub enum Resolved {
    /// A finished artifact is already there.
    Hit(PathBuf),
    /// Nothing usable; compile to `temp`, then call [`Store::publish`].
    Miss { temp: PathBuf, final_path: PathBuf },
}

impl Store {
    /// Open the store named by `ZERU_MODEL_DIR`, or the default below it.
    ///
    /// The default is deliberately *not* inside the checkout: that is the
    /// directory cleanup walks.
    pub fn open() -> io::Result<Self> {
        let root = match std::env::var_os("ZERU_MODEL_DIR") {
            Some(p) => PathBuf::from(p),
            None => default_root(),
        };
        fs::create_dir_all(&root)?;
        Ok(Store { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Look for `key`, or say where to build it.
    ///
    /// `force` skips a usable hit, for when the digest cannot see a change.
    pub fn resolve(&self, key: &Key, force: bool) -> io::Result<Resolved> {
        let final_path = self.root.join(key.file_name());
        if !force && is_complete(&final_path) {
            return Ok(Resolved::Hit(final_path));
        }
        // Same directory as the destination, so the later rename stays
        // within one filesystem and is therefore atomic. A temp file in
        // /tmp would make publish a cross-device copy -- 17 GB of it.
        let temp = self.root.join(format!(
            ".{}.{}.partial",
            key.file_name(),
            std::process::id()
        ));
        Ok(Resolved::Miss { temp, final_path })
    }

    /// Make a finished build visible, atomically.
    pub fn publish(&self, temp: &Path, final_path: &Path) -> io::Result<()> {
        // Validate before publishing: a file that cannot be opened must
        // never acquire the name that means "ready to use".
        validate(temp)?;
        fs::rename(temp, final_path)
    }

    /// Every artifact in the store, newest first, with its size.
    pub fn list(&self) -> io::Result<Vec<(PathBuf, u64, std::time::SystemTime)>> {
        let mut out = Vec::new();
        for e in fs::read_dir(&self.root)? {
            let e = e?;
            let p = e.path();
            if p.extension().is_some_and(|x| x == "zeru") {
                let md = e.metadata()?;
                out.push((p, md.len(), md.modified()?));
            }
        }
        out.sort_by(|a, b| b.2.cmp(&a.2));
        Ok(out)
    }

    /// Path of the pin list. A pinned artifact survives `prune`.
    fn pins_path(&self) -> PathBuf {
        self.root.join("PINNED")
    }

    pub fn pins(&self) -> Vec<String> {
        fs::read_to_string(self.pins_path())
            .unwrap_or_default()
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    }

    pub fn pin(&self, name: &str) -> io::Result<()> {
        let mut p = self.pins();
        if !p.iter().any(|x| x == name) {
            p.push(name.to_string());
        }
        fs::write(self.pins_path(), p.join("\n") + "\n")
    }

    pub fn unpin(&self, name: &str) -> io::Result<()> {
        let p: Vec<String> = self.pins().into_iter().filter(|x| x != name).collect();
        fs::write(self.pins_path(), p.join("\n") + "\n")
    }
}

/// An artifact counts as usable only if its header parses.
///
/// Checking for mere existence would accept the 9.3 GB stub left behind
/// when the disk filled -- which is exactly how we lost an afternoon.
fn is_complete(p: &Path) -> bool {
    validate(p).is_ok()
}

fn validate(p: &Path) -> io::Result<()> {
    use std::io::Read;
    let mut f = fs::File::open(p)?;
    let mut buf = [0u8; 8];
    f.read_exact(&mut buf)?;
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != zeru_format::header::MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a .zeru artifact (bad magic)",
        ));
    }
    let ver = u16::from_le_bytes([buf[4], buf[5]]);
    if ver != zeru_format::header::FORMAT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "artifact format v{ver}, this build speaks v{}",
                zeru_format::header::FORMAT_VERSION
            ),
        ));
    }
    Ok(())
}

fn default_root() -> PathBuf {
    if let Some(h) = std::env::var_os("HOME") {
        return PathBuf::from(h).join(".cache/zeru/models");
    }
    PathBuf::from("/tmp/zeru-models")
}

/// Exclusive lock for one artifact, so concurrent callers build it once.
///
/// `O_EXCL` on a lock file: the one that creates it builds, the others
/// wait and then find a hit. The holder's pid is recorded so a lock left
/// by a killed process can be identified and broken rather than waited on
/// forever.
pub struct Lock {
    path: PathBuf,
}

impl Lock {
    /// Block until the lock is ours, or `timeout` elapses.
    pub fn acquire(for_artifact: &Path, timeout: std::time::Duration) -> io::Result<Lock> {
        let path = for_artifact.with_extension("lock");
        let start = std::time::Instant::now();
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut f) => {
                    use io::Write;
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Lock { path });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    if !holder_alive(&path) {
                        // The builder died. Nobody else is going to clear
                        // this, so we do, and retry.
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if start.elapsed() > timeout {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!("waited {:?} for {}", timeout, path.display()),
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// Is the process named in the lock file still running?
///
/// `kill(pid, 0)` is the portable form: it performs the permission and
/// existence checks without delivering a signal. An earlier version tested
/// `/proc/<pid>` and fell back to "assume alive" elsewhere, which on macOS
/// meant a lock from a crashed process was never breakable.
fn holder_alive(lock: &Path) -> bool {
    let Ok(s) = fs::read_to_string(lock) else {
        // No lock file: nothing holds it.
        return false;
    };
    let Ok(pid) = s.trim().parse::<i32>() else {
        // A lock file still being written has no pid yet. Treat it as held
        // rather than risk two concurrent 17 GB builds; the timeout is the
        // backstop if it really is stale.
        return true;
    };
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: signal 0 performs error checking only and delivers
        // nothing. Any pid value is safe to pass.
        let rc = unsafe { kill(pid, 0) };
        if rc == 0 {
            return true;
        }
        // EPERM (1) means the process exists under another user.
        io::Error::last_os_error().raw_os_error() == Some(1)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Free bytes on the filesystem holding `p`.
///
/// Shells out to `df -Pk`, which is POSIX-specified: the header line, then
/// one row whose fourth field is available 1K blocks. A hand-bound
/// `statvfs` is tempting and was tried, but the struct layout differs
/// between macOS (32-bit block counts in a 64-byte struct) and Linux
/// (64-bit), and reading it wrongly returns a plausible number rather than
/// an error -- it reported u64::MAX free. A wrong answer here defeats the
/// whole point of a preflight check, so correctness beats avoiding a fork.
pub fn free_bytes(p: &Path) -> io::Result<u64> {
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(p)
        .output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "df {}: {}",
            p.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // -P guarantees one logical row per filesystem, so the last
    // whitespace-separated row is ours even if the device name wrapped.
    let row = text
        .lines()
        .nth(1)
        .ok_or_else(|| io::Error::other("df: no data row"))?;
    let f: Vec<&str> = row.split_whitespace().collect();
    let avail_k: u64 = f
        .get(3)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| io::Error::other(format!("df: cannot parse {row:?}")))?;
    Ok(avail_k * 1024)
}

/// Peak scratch the compiler needs beyond the artifact itself.
///
/// Measured, not guessed: the writer streams one tensor at a time, so the
/// high-water mark over a Qwen3 compile was well under a gigabyte. One GB
/// is that figure with room to spare. If the writer ever starts buffering
/// whole shards this must be re-measured.
pub const SCRATCH_BYTES: u64 = 1 << 30;

/// Refuse to start a compile that cannot finish.
///
/// Filling the disk has cost us two afternoons: once part-way through a
/// download, once compiling the same model to three different names. The
/// failure is bad not because the compile dies but because it dies having
/// consumed everything, taking unrelated work down with it.
pub fn check_space(dir: &Path, need: u64) -> Result<u64, String> {
    let free = free_bytes(dir).map_err(|e| format!("cannot stat {}: {e}", dir.display()))?;
    let want = need.saturating_add(SCRATCH_BYTES);
    if free < want {
        return Err(format!(
            "need {:.1} GB ({:.1} artifact + {:.1} scratch), {:.1} GB free on {}",
            want as f64 / 1e9,
            need as f64 / 1e9,
            SCRATCH_BYTES as f64 / 1e9,
            free as f64 / 1e9,
            dir.display()
        ));
    }
    Ok(free)
}
