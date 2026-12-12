//! A persistent worker pool.
//!
//! `std::thread::scope` spawns and joins on every matvec. A 36-layer
//! model runs about six of them per layer, so eight threads means
//! roughly 1700 thread creations per token -- measured at around 40%
//! of the step. The OS work does not change with the size of the
//! matrix, so it hurts most exactly where the matrices are small.
//!
//! This spawns once and parks the workers on a condvar. A job is a
//! closure plus a row range; the caller blocks until every worker has
//! finished its slice.
//!
//! There is no crate for this because there are no crates. It is a
//! condvar, a counter, and a raw pointer to the closure, which is the
//! smallest thing that does the job.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// What a worker runs: its index and the total worker count, so a job
/// can slice its own work however it likes.
type Job<'a> = dyn Fn(usize, usize) + Send + Sync + 'a;
/// Erased to 'static for storage. The pointer is only dereferenced
/// while the submitting thread is blocked in `run`, so the real
/// lifetime is enforced by that blocking rather than by the type.
type JobPtr = *const (dyn Fn(usize, usize) + Send + Sync + 'static);

struct Shared {
    /// The current job, as a raw pointer. Workers only read it between
    /// the generation bump and the completion count, which the mutex
    /// and condvar order, so the pointer is live for exactly that
    /// window.
    job: Mutex<Option<JobPtr>>,
    /// Bumped once per job. A worker compares it against the last
    /// generation it ran to tell a new job from a spurious wake.
    generation: AtomicUsize,
    /// Workers still running the current job.
    outstanding: AtomicUsize,
    stop: AtomicBool,
    wake: Condvar,
    done: Condvar,
    done_lock: Mutex<()>,
}

// SAFETY: `job` is only dereferenced while the submitting thread is
// blocked in `run`, so the closure outlives every read of it. Nothing
// else in Shared holds a non-Send value.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
}

impl Pool {
    pub fn new(workers: usize) -> Pool {
        let workers = workers.max(1);
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            generation: AtomicUsize::new(0),
            outstanding: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            wake: Condvar::new(),
            done: Condvar::new(),
            done_lock: Mutex::new(()),
        });

        let mut handles = Vec::with_capacity(workers - 1);
        // Worker 0 is the calling thread: it runs its own slice rather
        // than blocking, which saves a wake on every job.
        for id in 1..workers {
            let sh = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut last = 0usize;
                loop {
                    let ptr: Option<JobPtr> = {
                        let mut guard = sh.job.lock().expect("job mutex");
                        loop {
                            if sh.stop.load(Ordering::Acquire) {
                                return;
                            }
                            let gen = sh.generation.load(Ordering::Acquire);
                            if gen != last {
                                last = gen;
                                break guard.take_or_keep();
                            }
                            guard = sh.wake.wait(guard).expect("wake");
                        }
                    };
                    if let Some(p) = ptr {
                        // SAFETY: the submitting thread blocks in `run`
                        // until outstanding reaches zero, so the
                        // closure is alive for this call.
                        unsafe { (*p)(id, workers) };
                    }
                    if sh.outstanding.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _g = sh.done_lock.lock().expect("done mutex");
                        sh.done.notify_all();
                    }
                }
            }));
        }

        Pool {
            shared,
            handles,
            workers,
        }
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Run `f` on every worker and return once all of them finish.
    ///
    /// `f` is called as `f(worker_index, worker_count)`.
    pub fn run<F: Fn(usize, usize) + Send + Sync>(&self, f: F) {
        if self.workers == 1 {
            f(0, 1);
            return;
        }
        let as_job: &Job<'_> = &f;
        // SAFETY: erasing the lifetime is sound because `run` does not
        // return until every worker has finished calling it, so the
        // closure outlives all dereferences.
        let ptr: JobPtr = unsafe { core::mem::transmute(as_job as *const Job<'_>) };

        self.shared
            .outstanding
            .store(self.workers - 1, Ordering::Release);
        {
            let mut guard = self.shared.job.lock().expect("job mutex");
            *guard = Some(ptr);
            self.shared.generation.fetch_add(1, Ordering::AcqRel);
            self.shared.wake.notify_all();
        }

        // The submitting thread takes slice 0 instead of idling.
        f(0, self.workers);

        let mut g = self.shared.done_lock.lock().expect("done mutex");
        while self.shared.outstanding.load(Ordering::Acquire) != 0 {
            g = self.shared.done.wait(g).expect("done wait");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _g = self.shared.job.lock().expect("job mutex");
            self.shared.generation.fetch_add(1, Ordering::AcqRel);
            self.shared.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Keeps the job pointer in place for other workers rather than
/// clearing it, since every worker reads the same one.
trait TakeOrKeep {
    fn take_or_keep(&self) -> Option<JobPtr>;
}

impl TakeOrKeep for std::sync::MutexGuard<'_, Option<JobPtr>> {
    fn take_or_keep(&self) -> Option<JobPtr> {
        **self
    }
}
