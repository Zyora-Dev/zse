//! Expert cache.
//!
//! Holds the hot subset of a MoE model's experts in memory and streams the
//! rest from disk. This is what lets a 12 GB model run on a 16 GB machine.
//!
//! The design follows two measurements, both documented at their use sites:
//!   - LRU beats popularity-based policies, because real routing has more
//!     temporal locality (41%) than skew (44.5% top-quartile share).
//!   - Threaded pread beats mmap page faults by 4-10x.
//!
//! Usage per token:
//!   1. router produces expert ids per layer
//!   2. `begin_token` -> issues reads for every miss, in parallel
//!   3. compute attention while those reads are in flight
//!   4. `wait` -> every expert needed is now resident
//!   5. `slot_ptr` -> get the bytes for each expert

pub mod io;
pub mod policy;
// Same surface, two implementations -- see zeru-runtime/src/sys.rs.
#[cfg(not(windows))]
pub mod sys;
#[cfg(windows)]
#[path = "sys_windows.rs"]
pub mod sys;

use std::sync::atomic::{AtomicU64, Ordering};

use io::ReadPool;
use policy::{CacheSet, ExpertId, Lookup, Policy, Slot};

/// Where an expert's bytes live in the artifact.
#[derive(Clone, Copy, Debug)]
pub struct ExpertLocation {
    pub offset: u64,
    pub len: u32,
}

#[derive(Default)]
pub struct CacheStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub evictions: AtomicU64,
    /// Reads issued by `prefetch` rather than demanded by `request`.
    /// If this is high and hit rate did not improve, speculation is
    /// costing bandwidth for nothing.
    pub speculative: AtomicU64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let h = self.hits.load(Ordering::Relaxed) as f64;
        let m = self.misses.load(Ordering::Relaxed) as f64;
        if h + m == 0.0 {
            0.0
        } else {
            h / (h + m)
        }
    }
}

/// The arena holding resident expert bytes.
///
/// One contiguous allocation, sliced into fixed-size slots. Every expert in
/// a model is the same size, so slots need no size bookkeeping.
struct Arena {
    base: *mut u8,
    layout: std::alloc::Layout,
    slot_bytes: usize,
    slots_per_layer: usize,
}

// SAFETY: the arena is written only by I/O workers, each into a disjoint
// slot reserved for it, and read only after `wait()` establishes ordering.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    fn new(n_layers: usize, slots_per_layer: usize, slot_bytes: usize) -> Self {
        let total = n_layers
            .checked_mul(slots_per_layer)
            .and_then(|n| n.checked_mul(slot_bytes))
            .expect("arena size overflow");
        // Page-align so reads land on page boundaries.
        let layout = std::alloc::Layout::from_size_align(total, 16384).expect("bad arena layout");
        // SAFETY: layout has non-zero size (asserted by callers via capacity).
        let base = unsafe { std::alloc::alloc(layout) };
        assert!(!base.is_null(), "arena allocation of {total} bytes failed");
        Arena {
            base,
            layout,
            slot_bytes,
            slots_per_layer,
        }
    }

    #[inline]
    fn ptr(&self, layer: usize, slot: Slot) -> *mut u8 {
        let idx = layer * self.slots_per_layer + slot as usize;
        // SAFETY: idx < n_layers * slots_per_layer by construction, and each
        // slot is slot_bytes wide within the allocation.
        unsafe { self.base.add(idx * self.slot_bytes) }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: base came from alloc with this exact layout.
        unsafe { std::alloc::dealloc(self.base, self.layout) };
    }
}

/// Expert cache over one artifact file.
pub struct ExpertCache {
    sets: Vec<CacheSet>,
    // DROP ORDER IS LOAD-BEARING. Workers write into `arena` and pread on
    // `fd`, so the pool must be joined before either goes away. `pool` is an
    // Option so Drop can take and join it explicitly, rather than relying on
    // field order (which would still drop `arena` too early).
    arena: Arena,
    pool: Option<ReadPool>,
    /// (layer, expert) -> file location.
    locations: Vec<ExpertLocation>,
    n_experts: usize,
    fd: i32,
    pub stats: CacheStats,
}

impl ExpertCache {
    /// Open an artifact and build a cache over it.
    ///
    /// `slots_per_layer` is the capacity knob. Measured hit rates on a real
    /// OLMoE trace (64 experts, 8 active): 16 slots -> 54%, 32 -> 78%,
    /// 48 -> 93%. Memory cost is slots * layers * expert_bytes.
    // Eight, because an expert cache is genuinely parameterised by
    // that many independent things: where the file is, the model's
    // layer and expert counts, how many slots to keep, how big an
    // expert is, where each one lives, how many reader threads, and
    // the policy. Bundling them into a struct would move the argument
    // list rather than shorten it.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        path: &str,
        n_layers: usize,
        n_experts: usize,
        slots_per_layer: u16,
        expert_bytes: usize,
        locations: Vec<ExpertLocation>,
        io_threads: usize,
        policy: Policy,
    ) -> Result<Self, String> {
        if locations.len() != n_layers * n_experts {
            return Err(format!(
                "expected {} locations, got {}",
                n_layers * n_experts,
                locations.len()
            ));
        }
        if slots_per_layer == 0 {
            return Err("slots_per_layer must be non-zero".into());
        }
        if slots_per_layer as usize > n_experts {
            return Err(format!(
                "slots_per_layer {slots_per_layer} exceeds n_experts {n_experts}"
            ));
        }

        let mut cpath = [0u8; 4096];
        let b = path.as_bytes();
        if b.len() >= cpath.len() {
            return Err("path too long".into());
        }
        cpath[..b.len()].copy_from_slice(b);

        // SAFETY: cpath is NUL-terminated.
        let fd = unsafe { sys::open(cpath.as_ptr() as *const _, sys::O_RDONLY) };
        if fd < 0 {
            return Err(format!("open {path} failed"));
        }

        let sets = (0..n_layers)
            .map(|_| CacheSet::new(policy, slots_per_layer, n_experts as u16))
            .collect();
        let arena = Arena::new(n_layers, slots_per_layer as usize, expert_bytes);
        let pool = ReadPool::new(fd, io_threads);

        Ok(ExpertCache {
            sets,
            arena,
            pool: Some(pool),
            locations,
            n_experts,
            fd,
            stats: CacheStats::default(),
        })
    }

    /// Request the experts one layer needs. Issues reads for misses but does
    /// not wait, so the caller can overlap them with compute.
    ///
    /// Returns the slot each expert landed in, in the order given.
    pub fn request(&mut self, layer: usize, experts: &[ExpertId], out: &mut Vec<Slot>) {
        out.clear();
        for &e in experts {
            match self.sets[layer].access(e) {
                Lookup::Hit { slot } => {
                    self.stats.hits.fetch_add(1, Ordering::Relaxed);
                    out.push(slot);
                }
                Lookup::Full => {
                    // Every slot pinned: the caller's batch exceeds the
                    // set. Skipping is the only safe action, and saying
                    // so beats corrupting a slot.
                    eprintln!("expert cache: layer {layer} is full, skipping expert {e}");
                    continue;
                }
                Lookup::Miss { slot, evicted } => {
                    self.stats.misses.fetch_add(1, Ordering::Relaxed);
                    if evicted.is_some() {
                        self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                    }
                    let loc = self.locations[layer * self.n_experts + e as usize];
                    let dst = self.arena.ptr(layer, slot);
                    // SAFETY: `slot` was just reserved for `e` by access(),
                    // so no other in-flight request targets it. The arena
                    // outlives the pool (both owned by self, pool dropped
                    // first by field order). len <= slot_bytes by config.
                    unsafe {
                        self.pool.as_ref().expect("pool live until drop").submit(
                            loc.offset,
                            loc.len as usize,
                            dst,
                        );
                    }
                    out.push(slot);
                }
            }
        }
    }

    /// Block until all outstanding reads have landed.
    pub fn wait(&self) {
        if let Some(p) = self.pool.as_ref() {
            p.wait();
        }
    }

    /// Speculatively make experts resident without blocking.
    ///
    /// Measured on the OLMoE trace, as predictors of a layer's next expert
    /// set:
    ///   previous token, same layer   41.0%
    ///   union of last 2 tokens       51.2%  (16 experts)
    ///   union of last 4 tokens       64.3%  (32 experts)
    ///   layer N -> layer N+1         12.6%  <- useless, that is chance
    ///                                          (8 of 64 experts = 12.5%)
    ///
    /// So cross-LAYER prediction does not work: layers route independently.
    /// Cross-TOKEN prediction within a layer does work, and is what this
    /// serves. Note the cost: speculating on the last-4 union touches 32 of
    /// 64 experts, which evicts real working-set entries unless the cache
    /// has room to spare. Only worth it when `slots_per_layer` exceeds the
    /// speculation width by a comfortable margin.
    ///
    /// Returns how many of `experts` were already resident.
    pub fn prefetch(&mut self, layer: usize, experts: &[ExpertId]) -> usize {
        let mut already = 0;
        for &e in experts {
            if self.sets[layer].contains(e) {
                already += 1;
                continue;
            }
            match self.sets[layer].access(e) {
                // Prefetch is speculative, so a full set simply means
                // there is no room to speculate.
                Lookup::Full => continue,
                Lookup::Hit { .. } => already += 1,
                Lookup::Miss { slot, .. } => {
                    self.stats.speculative.fetch_add(1, Ordering::Relaxed);
                    let loc = self.locations[layer * self.n_experts + e as usize];
                    let dst = self.arena.ptr(layer, slot);
                    // SAFETY: slot was just reserved for `e`; no other
                    // in-flight request targets it.
                    unsafe {
                        self.pool.as_ref().expect("pool live until drop").submit(
                            loc.offset,
                            loc.len as usize,
                            dst,
                        );
                    }
                }
            }
        }
        already
    }

    /// Bytes of a resident expert. Only valid after `wait`.
    ///
    /// # Safety
    /// The slot must have been returned by `request` for this layer, and
    /// `wait` must have been called since.
    pub unsafe fn slot_bytes(&self, layer: usize, slot: Slot) -> &[u8] {
        // SAFETY: caller guarantees the slot is live and its read completed.
        unsafe { core::slice::from_raw_parts(self.arena.ptr(layer, slot), self.arena.slot_bytes) }
    }

    pub fn resident(&self, layer: usize) -> impl Iterator<Item = ExpertId> + '_ {
        self.sets[layer].resident()
    }

    /// (reads, bytes, short_reads, errors) from the I/O pool.
    pub fn pool_stats(&self) -> (u64, u64, u64, u64) {
        self.pool
            .as_ref()
            .map(|p| p.stats.snapshot())
            .unwrap_or((0, 0, 0, 0))
    }

    pub fn arena_bytes(&self) -> usize {
        self.arena.layout.size()
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // Join every I/O worker FIRST. Until this returns, workers may be
        // mid-pread writing into the arena; closing the fd or freeing the
        // arena before that is a use-after-free.
        drop(self.pool.take());
        // SAFETY: all workers are joined, so no further pread can reference
        // this fd. It was opened by us and is closed exactly once.
        unsafe { sys::close(self.fd) };
    }
}

#[cfg(test)]
mod tests;
