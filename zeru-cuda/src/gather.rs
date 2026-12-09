//! Parallel gather of expert slices into pinned staging.
//!
//! Measured as the bottleneck of expert streaming, not PCIe: at 32 slots
//! the host waits 0.05 ms per token for DMA but spends 8.13 ms copying
//! slices, and at 8 slots 36.17 ms against a 7.1 ms compute budget.
//!
//! The cause is bandwidth, not logic. One thread memcpys 2.65 MB chunks
//! at 2.32 GB/s on this A100 host, and a token at 8 slots moves ~0.75 GB
//! of expert bytes. The box has 48 cores.
//!
//! Each expert's nine slices are independent and land in disjoint parts
//! of the staging buffer, so the work parallelises exactly: one expert
//! per worker, no coordination beyond the barrier at the end.
//!
//! This is a different pool from `zeru-cache`'s: that one issues `pread`
//! against a file descriptor, which is the right shape when experts come
//! from NVMe. Here the artifact is already mapped and resident, so the
//! work is `memcpy` and a read pool's syscall path would only get in the
//! way. The two coexist: NVMe streaming would use the former, host-RAM
//! streaming uses this.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

/// One expert's worth of copying: slices in, one contiguous block out.
pub struct Job {
    /// (source offset in the weights mapping, length)
    slices: [(u64, u64); 9],
    /// Byte offset within the staging buffer.
    dst_off: usize,
}

struct Shared {
    queue: Mutex<Vec<Job>>,
    ready: Condvar,
    /// Jobs not yet finished. Reaches zero when a batch is complete.
    outstanding: AtomicUsize,
    done: Condvar,
    done_lock: Mutex<()>,
    stop: Mutex<bool>,
    /// The mapped weights section. Read-only for the lifetime of the pool.
    src: (*const u8, usize),
    /// The pinned staging buffer. Workers write disjoint ranges.
    dst: Mutex<(*mut u8, usize)>,
}

// SAFETY: `src` is a read-only mapping that outlives the pool. `dst` is
// written only through disjoint ranges -- one job per expert, and the
// caller assigns each expert its own staging slot -- so no two workers
// ever touch the same byte.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// A pool of threads that gather expert slices in parallel.
pub struct GatherPool {
    shared: Arc<Shared>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl GatherPool {
    /// `threads` workers over a weights mapping.
    ///
    /// # Safety
    /// `src` must remain valid and unmodified for the pool's lifetime.
    pub unsafe fn new(src: &[u8], threads: usize) -> GatherPool {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            outstanding: AtomicUsize::new(0),
            done: Condvar::new(),
            done_lock: Mutex::new(()),
            stop: Mutex::new(false),
            src: (src.as_ptr(), src.len()),
            dst: Mutex::new((core::ptr::null_mut(), 0)),
        });

        let workers = (0..threads.max(1))
            .map(|_| {
                let sh = Arc::clone(&shared);
                thread::spawn(move || worker(sh))
            })
            .collect();

        GatherPool { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len()
    }

    /// Point the pool at the staging buffer the next batch writes into.
    ///
    /// # Safety
    /// `dst` must stay valid until [`GatherPool::run`] returns, and the
    /// caller must not touch it meanwhile.
    pub unsafe fn set_dst(&self, dst: *mut u8, len: usize) {
        *self.shared.dst.lock().unwrap() = (dst, len);
    }

    /// Gather every job, returning when all have finished.
    ///
    /// Blocks the caller, which is correct here: the DMA that follows
    /// needs the bytes, and the decode loop has nothing else to do.
    pub fn run(&self, jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        self.shared.outstanding.store(jobs.len(), Ordering::SeqCst);
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.extend(jobs);
        }
        self.shared.ready.notify_all();

        let mut g = self.shared.done_lock.lock().unwrap();
        while self.shared.outstanding.load(Ordering::SeqCst) > 0 {
            g = self.shared.done.wait(g).unwrap();
        }
    }

    /// Build a job for one expert.
    pub fn job(slices: [(u64, u64); 9], dst_off: usize) -> Job {
        Job { slices, dst_off }
    }
}

impl Job {
    pub fn slices(&self) -> &[(u64, u64); 9] {
        &self.slices
    }
    pub fn dst_off(&self) -> usize {
        self.dst_off
    }
}

impl Drop for GatherPool {
    fn drop(&mut self) {
        *self.shared.stop.lock().unwrap() = true;
        self.shared.ready.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker(sh: Arc<Shared>) {
    loop {
        let job = {
            let mut q = sh.queue.lock().unwrap();
            loop {
                if let Some(j) = q.pop() {
                    break Some(j);
                }
                if *sh.stop.lock().unwrap() {
                    return;
                }
                q = sh.ready.wait(q).unwrap();
            }
        };
        let Some(job) = job else { return };

        let (dst_base, dst_len) = *sh.dst.lock().unwrap();
        let mut w = job.dst_off;
        for &(off, len) in job.slices.iter().filter(|s| s.1 > 0) {
            let (o, l) = (off as usize, len as usize);
            // Bounds are checked here rather than trusted: a bad index
            // would otherwise be an out-of-bounds write into pinned
            // memory, which is far worse than a dropped expert.
            if o + l > sh.src.1 || w + l > dst_len {
                break;
            }
            // SAFETY: both ranges are inside their allocations by the
            // check above, and this job owns [dst_off, dst_off + expert)
            // exclusively.
            unsafe {
                core::ptr::copy_nonoverlapping(sh.src.0.add(o), dst_base.add(w), l);
            }
            w += l;
        }

        if sh.outstanding.fetch_sub(1, Ordering::SeqCst) == 1 {
            let _g = sh.done_lock.lock().unwrap();
            sh.done.notify_all();
        }
    }
}
