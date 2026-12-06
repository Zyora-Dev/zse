//! Expert loading via threaded pread.
//!
//! Measured on M5, scattered 2.36 MB reads, cold cache:
//!
//!   mmap page faults, 1 thread : 0.46 GB/s
//!   mmap page faults, 8 threads: 1.80 GB/s
//!   pread, 1 thread            : 4.91 GB/s
//!   pread, 8 threads           : 7.63 GB/s   <- device bandwidth
//!
//! Sequential whole-file read tops out at 6.7 GB/s, so threaded pread is
//! already saturating the SSD while demand paging gets 31% of it. That is
//! why experts are read explicitly rather than mapped: the kernel's fault
//! path cannot keep enough requests in flight.
//!
//! The router runs before the expert kernel, so by the time we know which
//! experts a token needs we have a real window to issue those reads in
//! parallel and overlap them with attention compute.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::sys;

/// A read request: pull `len` bytes at `offset` in the file into `dst`.
struct Request {
    offset: u64,
    len: usize,
    dst: *mut u8,
}

// SAFETY: `dst` points into the cache arena, which outlives the pool. Each
// request owns a disjoint slice; the scheduler guarantees no two in-flight
// requests target the same slot.
unsafe impl Send for Request {}

struct Shared {
    queue: Mutex<Vec<Request>>,
    ready: Condvar,
    done: Condvar,
    /// Requests submitted but not yet completed.
    outstanding: Mutex<usize>,
    fd: i32,
    shutdown: AtomicU64,
}

/// Statistics, for deciding whether the cache is doing its job.
#[derive(Default)]
pub struct IoStats {
    pub reads: AtomicU64,
    pub bytes: AtomicU64,
    pub short_reads: AtomicU64,
    pub errors: AtomicU64,
}

impl IoStats {
    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.reads.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
            self.short_reads.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
        )
    }
}

/// A pool of threads issuing pread against one file.
pub struct ReadPool {
    shared: Arc<Shared>,
    workers: Vec<thread::JoinHandle<()>>,
    pub stats: Arc<IoStats>,
}

impl ReadPool {
    /// `threads` should be around 8: measurement showed throughput flat from
    /// 4 to 16, and falling slightly at 16.
    pub fn new(fd: i32, threads: usize) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            done: Condvar::new(),
            outstanding: Mutex::new(0),
            fd,
            shutdown: AtomicU64::new(0),
        });
        let stats = Arc::new(IoStats::default());

        let workers = (0..threads)
            .map(|_| {
                let sh = Arc::clone(&shared);
                let st = Arc::clone(&stats);
                thread::spawn(move || worker(sh, st))
            })
            .collect();

        ReadPool {
            shared,
            workers,
            stats,
        }
    }

    /// Queue a read. Returns immediately; call `wait` before touching `dst`.
    ///
    /// # Safety
    /// `dst` must point to at least `len` writable bytes that stay valid
    /// until the matching `wait` returns, and must not alias any other
    /// in-flight request.
    pub unsafe fn submit(&self, offset: u64, len: usize, dst: *mut u8) {
        {
            let mut n = self.shared.outstanding.lock().unwrap();
            *n += 1;
        }
        let mut q = self.shared.queue.lock().unwrap();
        q.push(Request { offset, len, dst });
        drop(q);
        self.shared.ready.notify_one();
    }

    /// Block until every submitted read has completed.
    pub fn wait(&self) {
        let mut n = self.shared.outstanding.lock().unwrap();
        while *n > 0 {
            n = self.shared.done.wait(n).unwrap();
        }
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(1, Ordering::Release);
        self.shared.ready.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker(shared: Arc<Shared>, stats: Arc<IoStats>) {
    loop {
        let req = {
            let mut q = shared.queue.lock().unwrap();
            loop {
                if let Some(r) = q.pop() {
                    break Some(r);
                }
                if shared.shutdown.load(Ordering::Acquire) != 0 {
                    break None;
                }
                q = shared.ready.wait(q).unwrap();
            }
        };

        let Some(req) = req else { return };

        // pread can return short; loop until the whole expert is in.
        let mut got = 0usize;
        while got < req.len {
            // SAFETY: caller of submit() guarantees dst[0..len] is valid and
            // exclusively owned for the duration of this read.
            let n = unsafe {
                sys::pread(
                    shared.fd,
                    req.dst.add(got) as *mut core::ffi::c_void,
                    req.len - got,
                    (req.offset + got as u64) as i64,
                )
            };
            if n < 0 {
                stats.errors.fetch_add(1, Ordering::Relaxed);
                break;
            }
            if n == 0 {
                stats.short_reads.fetch_add(1, Ordering::Relaxed);
                break;
            }
            got += n as usize;
        }

        stats.reads.fetch_add(1, Ordering::Relaxed);
        stats.bytes.fetch_add(got as u64, Ordering::Relaxed);

        let mut n = shared.outstanding.lock().unwrap();
        *n -= 1;
        if *n == 0 {
            shared.done.notify_all();
        }
    }
}
