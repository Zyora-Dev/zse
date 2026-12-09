//! Expert streaming: hold a fraction of the experts in VRAM, fetch the
//! rest on demand.
//!
//! 96% of Qwen3-30B is experts, and a token touches 8 of 128 per layer --
//! about 6%. Holding all of them costs 17.17 GB; holding a working set
//! costs a fraction of that, and the model still runs.
//!
//! Three measurements shape this, all on an A100 80GB PCIe:
//!
//! * **Pinned staging is mandatory.** A copy from pinned memory overlaps
//!   compute 98.6%; from pageable memory, 3.2%. See `test_overlap`.
//! * **Submission costs 1.87 us.** One expert is nine disjoint slices, so
//!   issuing them separately would cost 3.52 ms per token at 8 slots
//!   against a 7.1 ms budget. The host gathers them into one block and
//!   issues one DMA. See `test_dma_cost`.
//! * **LFU beats LRU where it matters.** At 8 slots, 45.2% against 25.5%;
//!   at 48 they converge and LRU edges ahead. See `zeru-cache`.
//!
//! The cache is per layer: a layer's experts are only live during that
//! layer's op, so slots are not shared across layers. That also makes the
//! in-flight hazard trivial -- with `slots >= n_active` a layer's misses
//! can never evict an expert that same layer still needs.
//!
//! **The pool is projection-major, matching the artifact.** An
//! expert-major layout (one slot holding gate/up/down back to back) was
//! tried first and cannot work: the kernel derives both the weight and
//! the scale address from a single `e_rows`, but a weight row is 1024
//! bytes and a scale row is 64, so no single stride advances both by one
//! expert. Laying the pool out the way the artifact already is keeps the
//! kernel's arithmetic valid and unchanged -- and the kernel is the hot
//! path, so it is the wrong place to absorb a host-side concern.
//!
//! Gathering still happens: the host packs an expert's nine slices into
//! one pinned block and sends them as nine copies into their respective
//! regions. That is nine submissions rather than one, but they are issued
//! back to back from already-gathered memory, and the alternative costs
//! the kernel.

use crate::device::{
    copy_async_to, copy_dtoh_async, Device, DeviceBuffer, Event, PinnedBuffer, Stream,
};
use crate::gather::GatherPool;

/// Marks an expert that is not in the cache. Matches the kernel.
pub const NOT_RESIDENT: u32 = 0xffff_ffff;

/// Below this many experts in a layer's batch, copy inline rather than
/// waking the pool. Chosen from the miss rates: at 32 slots a layer
/// misses 0.64 experts on average, and the hand-off cost exceeded the
/// copy it saved.
const GATHER_MIN_JOBS: usize = 3;
use zeru_cache::policy::{CacheSet, Lookup, Policy};
use zeru_format::tape::ExpertEntry;

/// How many experts are resident, and what that cost.
#[derive(Default, Clone, Copy)]
pub struct StreamStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
    /// Wall time spent gathering slices on the host.
    pub gather_us: f64,
    /// Wall time the host spent blocked waiting for transfers.
    pub wait_us: f64,
    /// Copies issued.
    pub copies: u64,
}

impl StreamStats {
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 {
            0.0
        } else {
            self.hits as f64 / n as f64
        }
    }
}

/// A pool of VRAM slots holding experts, fed by DMA from pinned staging.
pub struct ExpertStream {
    /// One cache set per layer.
    sets: Vec<CacheSet>,
    /// All slots for all layers, one allocation: layer-major, so
    /// (layer, slot) is at (layer * slots + slot) * expert_bytes.
    pool: DeviceBuffer,
    /// Host staging, large enough for a whole layer's worst case so a
    /// layer's misses never overwrite bytes still in flight.
    staging: Vec<PinnedBuffer>,
    /// Which staging buffer the next gather uses.
    next_stage: usize,
    /// Which layer last gathered into each staging buffer, so a reuse
    /// waits on that layer's transfer rather than on a buffer index.
    stage_owner: [Option<usize>; 2],
    /// Signals that a layer's transfers have landed: one per layer.
    ///
    /// NOT one per staging buffer. `cuEventRecord` on an already-recorded
    /// event moves it, so two events shared across 48 layers meant layer
    /// 2's recording resolved the wait layer 0 had queued -- its kernels
    /// could then run before its copies landed. That failed at exactly
    /// layer 2, the first reuse, and produced output correct for three
    /// tokens before drifting.
    done: Vec<Event>,
    /// Recorded on the compute stream before a fetch overwrites slots,
    /// so the copy stream cannot outrun the kernels still reading them.
    compute_drained: Event,
    copy: Stream,
    /// Expert -> slot, one row per layer, mirrored in VRAM so a kernel
    /// can resolve hits without a host round trip. NOT_RESIDENT marks an
    /// absent expert.
    slot_of: Vec<u32>,
    slot_of_dev: DeviceBuffer,
    /// Entries changed since the last upload.
    slot_dirty: Vec<usize>,
    /// Device addresses of every (layer, expert, region) in host memory.
    host_bases: DeviceBuffer,
    /// Region offsets and lengths within one expert, on the device.
    region_off_dev: DeviceBuffer,
    region_len_dev: DeviceBuffer,
    /// Where `resolve_expert_bases` writes: nine bases per active slot.
    bases_out: DeviceBuffer,
    /// Device-side miss list: (expert, position) pairs, and a counter.
    miss_dev: DeviceBuffer,
    n_miss_dev: DeviceBuffer,
    /// Pinned landing buffer for the miss counter and list.
    miss_host: PinnedBuffer,
    /// Pinned landing buffer for the router's selection.
    sel_host: PinnedBuffer,
    /// Signals the selection readback has completed.
    sel_ready: Event,
    /// Parallel gather. Separate from `zeru-cache`'s read pool: that one
    /// issues pread against a file, which is right for NVMe; here the
    /// artifact is already mapped, so the work is memcpy.
    gather: GatherPool,
    index: Vec<ExpertEntry>,
    n_experts: usize,
    slots: usize,
    expert_bytes: usize,
    /// Per-region byte length for one expert, in the fixed slice order
    /// gate(w,s,b), up(w,s,b), down(w,s,b).
    region_len: [u64; 9],
    /// Where each region starts within one expert's worth of bytes,
    /// before being scaled by the slot count.
    region_base: [u64; 9],
    /// The layer whose transfers [`ExpertStream::gate`] should wait on.
    last_fetch: Option<usize>,
    pub stats: StreamStats,
}

impl ExpertStream {
    /// `slots` is the knob: experts resident per layer, out of
    /// `n_experts`. VRAM cost is `slots * n_layers * expert_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &Device,
        index: Vec<ExpertEntry>,
        n_layers: usize,
        n_experts: usize,
        n_active: usize,
        slots: usize,
        policy: Policy,
        host_weights: &[u8],
    ) -> Result<Self, String> {
        if index.len() != n_layers * n_experts {
            return Err(format!(
                "expert index has {} entries, expected {}",
                index.len(),
                n_layers * n_experts
            ));
        }
        // With fewer slots than a layer activates, a layer's own misses
        // would evict experts it still needs. Refuse rather than corrupt.
        if slots < n_active {
            return Err(format!(
                "slots {slots} is below n_active {n_active}: a layer would evict its own experts"
            ));
        }
        if slots > n_experts {
            return Err(format!("slots {slots} exceeds n_experts {n_experts}"));
        }

        let expert_bytes = index[0].total_len() as usize;
        if expert_bytes == 0 {
            return Err("expert index records zero-length experts".into());
        }
        // Every expert must be the same size, or a slot cannot hold an
        // arbitrary one.
        if let Some((i, e)) = index
            .iter()
            .enumerate()
            .find(|(_, e)| e.total_len() as usize != expert_bytes)
        {
            return Err(format!(
                "expert {i} is {} bytes, expected {expert_bytes}",
                e.total_len()
            ));
        }

        // Region sizes come from the index itself, so the pool matches
        // whatever the compiler laid down.
        let mut region_len = [0u64; 9];
        let mut region_base = [0u64; 9];
        let mut acc = 0u64;
        for (i, sl) in index[0].slices.iter().enumerate() {
            region_base[i] = acc;
            region_len[i] = sl.len;
            acc += sl.len;
        }

        let pool = d.alloc(slots * n_layers * expert_bytes)?;
        // Two staging buffers, each holding one layer's worst case, so
        // the host can gather layer L+1 while layer L is still in flight.
        let staging = (0..2)
            .map(|_| d.alloc_pinned(n_active * expert_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        // One worker per core, capped: more threads than experts in a
        // batch only adds wake-up cost. n_active is the batch size.
        // A batch is one layer's misses, so it never exceeds n_active.
        // More threads than that only adds wake-ups.
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(n_active.max(1));
        // SAFETY: the mapping outlives the artifact, which outlives this.
        let gather = unsafe { GatherPool::new(host_weights, threads) };

        let done = (0..n_layers)
            .map(|_| Event::new())
            .collect::<Result<Vec<_>, _>>()?;
        let compute_drained = Event::new()?;
        // Selections are tiny; one page is ample and keeps it pinned
        // once rather than per layer.
        let sel_host = d.alloc_pinned(4096)?;
        // The slot table: one u32 per (layer, expert). For Qwen3 that is
        // 48 * 128 * 4 = 24 KB, negligible beside the pool.
        let slot_of = vec![NOT_RESIDENT; n_layers * n_experts];
        let slot_of_dev = d.upload(&slot_of)?;
        // Misses are (expert, position) pairs, at most n_active of them.
        let miss_dev = d.alloc(n_active * 2 * 4)?;
        let n_miss_dev = d.alloc(4)?;
        let miss_host = d.alloc_pinned(4096)?;

        // Page-lock the artifact so a kernel can read any expert
        // directly. Measured at 26.71 GB/s, the same rate a DMA
        // achieves, so an absent expert costs bandwidth but no sync.
        //
        // SAFETY: the mapping belongs to the artifact, which outlives
        // this stream, and is never written.
        let host_dev_base = unsafe {
            d.register_host(host_weights.as_ptr(), host_weights.len())?
        };
        // Nine device addresses per (layer, expert), resolved once.
        let mut hb = Vec::with_capacity(n_layers * n_experts * 9);
        for e in &index {
            for sl in e.slices.iter() {
                hb.push(host_dev_base + sl.offset);
            }
        }
        let host_bases = d.upload(&hb)?;
        // Scaled by `slots`, because the pool is projection-major:
        // within a layer, every slot's gate weights come first, then
        // every slot's gate scales, and so on. This must match
        // `region_offset` exactly -- uploading the unscaled bases put
        // eight of the nine regions in the wrong place.
        let region_off_scaled: Vec<u64> =
            region_base.iter().map(|&b| b * slots as u64).collect();
        let region_off_dev = d.upload(&region_off_scaled)?;
        let region_len_dev = d.upload(&region_len)?;
        let bases_out = d.alloc(n_active * 9 * 8)?;
        let sel_ready = Event::new()?;

        Ok(ExpertStream {
            sets: (0..n_layers)
                .map(|_| CacheSet::new(policy, slots as u16, n_experts as u16))
                .collect(),
            pool,
            staging,
            next_stage: 0,
            stage_owner: [None; 2],
            done,
            compute_drained,
            slot_of,
            slot_of_dev,
            slot_dirty: Vec::new(),
            host_bases,
            region_off_dev,
            region_len_dev,
            bases_out,
            miss_dev,
            n_miss_dev,
            miss_host,
            sel_host,
            sel_ready,
            copy: d.stream_nonblocking()?,
            gather,
            index,
            n_experts,
            slots,
            expert_bytes,
            region_len,
            region_base,
            last_fetch: None,
            stats: StreamStats::default(),
        })
    }

    /// Read the router's selection back without a full-context sync.
    ///
    /// `sel.download()` is a `cuMemcpyDtoH` on the null stream, so it
    /// waits for every kernel queued before it -- measured at 13.07
    /// ms/token across 48 layers at 32 slots, more than the gather it
    /// feeds. Issued on the copy stream and awaited with an event, the
    /// host waits for the router alone.
    pub fn read_selection(
        &mut self,
        sel: &DeviceBuffer,
        n: usize,
    ) -> Result<&[u32], String> {
        let bytes = n * 4;
        // The router writes `sel` on the null stream. Reading it from the
        // copy stream without ordering returns whatever was there before
        // -- which looked like a 99.9% hit rate at 8 slots, because every
        // layer saw the previous layer's selection.
        self.compute_drained.record_null()?;
        self.compute_drained.wait(&self.copy)?;
        // SAFETY: sel_host is pinned and not read until the event below
        // is observed; sel holds at least `bytes`.
        unsafe {
            copy_dtoh_async(&self.sel_host, sel.sub_ptr(0, bytes)?, bytes, &self.copy)?;
        }
        self.sel_ready.record(&self.copy)?;
        self.sel_ready.sync()?;
        let raw = self.sel_host.as_slice();
        // SAFETY: the copy has completed and wrote `n` u32 values, which
        // are plain data with no alignment requirement beyond 4; the
        // pinned allocation is 4-aligned by construction.
        Ok(unsafe { core::slice::from_raw_parts(raw.as_ptr() as *const u32, n) })
    }

    /// Write one layer's row of the slot table to the device.
    fn slot_of_dev_write(&self, layer: usize, row: &[u32]) -> Result<(), String> {
        let off = layer * self.n_experts * 4;
        let dst = self.slot_of_dev.sub_ptr(off, row.len() * 4)?;
        // SAFETY: the destination lies inside the table by construction,
        // and `row` is valid for its length. Synchronous because the
        // table must be visible to the kernels launched next, and it is
        // 512 bytes.
        unsafe { crate::device::copy_h2d_raw(dst, row.as_ptr() as *const _, row.len() * 4) }
    }

    /// Device addresses of every expert's nine slices in host memory.
    ///
    /// Built once from the artifact's own index after the mapping is
    /// page-locked, so an absent expert needs no fetch: the kernel reads
    /// it where it already is.
    pub fn host_bases(&self) -> &DeviceBuffer {
        &self.host_bases
    }
    pub fn region_off_dev(&self) -> &DeviceBuffer {
        &self.region_off_dev
    }
    pub fn region_len_dev(&self) -> &DeviceBuffer {
        &self.region_len_dev
    }
    pub fn bases_out(&self) -> &DeviceBuffer {
        &self.bases_out
    }
    pub fn pool_ptr(&self) -> u64 {
        self.pool.device_ptr()
    }
    /// Bytes one layer occupies in the pool.
    pub fn layer_stride(&self) -> u64 {
        self.slots as u64 * self.expert_bytes as u64
    }

    pub fn slot_table(&self) -> &DeviceBuffer {
        &self.slot_of_dev
    }
    pub fn miss_buf(&self) -> &DeviceBuffer {
        &self.miss_dev
    }
    pub fn n_miss_buf(&self) -> &DeviceBuffer {
        &self.n_miss_dev
    }

    /// Read back how many experts the mapping kernel could not resolve.
    ///
    /// Four bytes, and when it is zero -- the common case once the cache
    /// is warm -- nothing else crosses to the host and the layer costs
    /// what a resident layer costs.
    pub fn miss_count(&mut self) -> Result<u32, String> {
        self.compute_drained.record_null()?;
        self.compute_drained.wait(&self.copy)?;
        // SAFETY: miss_host is pinned and not read until the event below
        // is observed; n_miss_dev holds 4 bytes.
        unsafe {
            copy_dtoh_async(&self.miss_host, self.n_miss_dev.sub_ptr(0, 4)?, 4, &self.copy)?;
        }
        self.sel_ready.record(&self.copy)?;
        self.sel_ready.sync()?;
        let b = self.miss_host.as_slice();
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Fetch the experts the mapping kernel reported as absent.
    ///
    /// Returns the (position, slot) pairs the caller must patch into
    /// `sel`, since the kernel left those entries holding expert ids.
    pub fn fetch_misses(
        &mut self,
        layer: usize,
        n_miss: usize,
        hit_slots: &[u16],
        host_weights: &[u8],
        out: &mut Vec<(u32, u32)>,
    ) -> Result<(), String> {
        out.clear();
        if n_miss == 0 {
            return Ok(());
        }
        // The miss list: (expert, position) pairs.
        let bytes = n_miss * 8;
        // SAFETY: miss_host is pinned and large enough; miss_dev holds
        // at least n_miss pairs by construction.
        unsafe {
            copy_dtoh_async(
                &self.miss_host,
                self.miss_dev.sub_ptr(0, bytes)?,
                bytes,
                &self.copy,
            )?;
        }
        self.sel_ready.record(&self.copy)?;
        self.sel_ready.sync()?;
        let raw = self.miss_host.as_slice();
        let pairs: Vec<(u32, u32)> = (0..n_miss)
            .map(|i| {
                let g = |o: usize| {
                    u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
                };
                (g(i * 8), g(i * 8 + 4))
            })
            .collect();

        // Pin the experts this layer resolved on the device. They are
        // live for this layer but absent from `experts`, so without the
        // pin a miss could evict one the kernel just mapped and its
        // recorded slot would hold someone else.
        //
        // Only the SELECTED hits, not every resident expert: pinning all
        // of them left the set with nothing evictable and it correctly
        // reported itself full.
        // Leave room for the misses. At slots == n_active -- the
        // boundary the runtime allows -- pinning every resolved hit
        // leaves nothing evictable and the set reports itself full.
        // The hits that do not fit are safe to leave unpinned: a miss
        // evicts by policy, and the pinned ones are the ones it must
        // not touch.
        // `hit_slots` is `sel` as the kernel left it: resolved positions
        // hold slot ids, missed positions still hold EXPERT ids. Pinning
        // the latter would pin an arbitrary slot, so they are skipped --
        // the miss list says exactly which positions those are.
        let missed_pos: Vec<u32> = pairs.iter().map(|&(_, p)| p).collect();
        let room = self.slots.saturating_sub(n_miss);
        let mut pinned = 0usize;
        for (pos, &slot) in hit_slots.iter().enumerate() {
            if pinned >= room {
                break;
            }
            if missed_pos.contains(&(pos as u32)) {
                continue;
            }
            self.sets[layer].pin(slot);
            pinned += 1;
        }

        let experts: Vec<u32> = pairs.iter().map(|&(e, _)| e).collect();
        let mut slots = Vec::with_capacity(n_miss);
        self.fetch(layer, &experts, host_weights, &mut slots)?;
        for (i, &(_, pos)) in pairs.iter().enumerate() {
            out.push((pos, slots[i] as u32));
        }
        Ok(())
    }

    /// Check the device slot table agrees with the host cache.
    ///
    /// They must say the same thing about every expert, or the mapping
    /// kernel sends a kernel to a slot holding someone else.
    pub fn verify_table(&mut self, layer: usize) -> Result<(), String> {
        let row = self.slot_of_dev.download_at::<u32>(
            layer * self.n_experts * 4,
            self.n_experts,
        )?;
        for e in 0..self.n_experts {
            let dev = row[e];
            let host = (0..self.slots)
                .find(|&sl| self.sets[layer].expert_at(sl as u16) == Some(e as u16))
                .map(|sl| sl as u32)
                .unwrap_or(NOT_RESIDENT);
            if dev != host {
                return Err(format!(
                    "layer {layer} expert {e}: device table says slot {}, host cache says {}",
                    if dev == NOT_RESIDENT { -1 } else { dev as i64 },
                    if host == NOT_RESIDENT { -1 } else { host as i64 }
                ));
            }
        }
        Ok(())
    }

    /// Choose slots for a layer's experts without consulting the device.
    ///
    /// The zero-copy path never learns which experts a layer selected --
    /// that is the point, since asking costs a full sync. So admission
    /// is driven by the trace the host already has: `experts` comes from
    /// the previous token's selection, which predicts this one well
    /// because routing is temporally correlated (36.9% of activations
    /// reuse the previous token's expert on Qwen3).
    ///
    /// Returns (expert, slot) pairs to copy. A miss here costs only a
    /// wasted admission, never a wrong answer: the kernel reads from the
    /// table, and the table is only updated once the copy has landed.
    pub fn plan_admissions(&mut self, layer: usize, experts: &[u32]) -> Vec<(u32, u16)> {
        let mut out = Vec::new();
        for &e in experts {
            if e as usize >= self.n_experts {
                continue;
            }
            if self.slot_of[layer * self.n_experts + e as usize] != NOT_RESIDENT {
                continue;
            }
            match self.sets[layer].access(e as u16) {
                Lookup::Hit { slot } => {
                    self.sets[layer].pin(slot);
                    out.push((e, slot));
                }
                Lookup::Miss { slot, evicted } => {
                    if let Some(old) = evicted {
                        self.slot_of[layer * self.n_experts + old as usize] = NOT_RESIDENT;
                    }
                    self.sets[layer].pin(slot);
                    out.push((e, slot));
                }
                Lookup::Full => break,
            }
        }
        out
    }

    /// Publish admissions into the device table, after their copies land.
    pub fn commit_admissions(
        &mut self,
        layer: usize,
        admitted: &[(u32, u16)],
    ) -> Result<(), String> {
        for &(e, slot) in admitted {
            self.slot_of[layer * self.n_experts + e as usize] = slot as u32;
            self.stats.misses += 1;
        }
        self.sets[layer].release();
        if !admitted.is_empty() {
            let row = &self.slot_of[layer * self.n_experts..][..self.n_experts];
            self.slot_of_dev_write(layer, row)?;
        }
        Ok(())
    }

    /// Hold the copy stream until the compute queued so far finishes,
    /// so an admission cannot overwrite a slot a kernel is reading.
    pub fn gate_copy_on_compute(&self) -> Result<(), String> {
        self.compute_drained.record_null()?;
        self.compute_drained.wait(&self.copy)
    }

    /// Hold compute until the admissions land.
    pub fn gate_compute_on_copy(&self) -> Result<(), String> {
        self.sel_ready.record(&self.copy)?;
        self.sel_ready.wait_null()
    }

    pub fn copy_stream(&self) -> &Stream {
        &self.copy
    }

    /// Record a layer resolved entirely from the device table.
    pub fn stats_hit(&mut self, n: usize) {
        self.stats.hits += n as u64;
    }

    pub fn gather_threads(&self) -> usize {
        self.gather.threads()
    }

    pub fn expert_bytes(&self) -> usize {
        self.expert_bytes
    }
    pub fn pool_bytes(&self) -> usize {
        self.pool.len()
    }
    pub fn pool(&self) -> &DeviceBuffer {
        &self.pool
    }

    /// Byte offset of region `r` of a (layer, slot) within the pool.
    ///
    /// Projection-major: the pool holds, for each layer, all slots'
    /// gate weights, then all slots' gate scales, and so on -- the same
    /// shape as the artifact, so the kernel's `expert * e_rows` indexing
    /// addresses it unchanged with `expert` replaced by `slot`.
    pub fn region_offset(&self, layer: usize, region: usize, slot: u16) -> u64 {
        let layer_base = (layer * self.slots) as u64 * self.expert_bytes as u64;
        layer_base + self.region_base[region] * self.slots as u64
            + self.region_len[region] * slot as u64
    }

    /// Offset of region `r`'s base for a layer, which is what the kernel
    /// is given in place of the artifact's own offset.
    pub fn region_ptr(&self, layer: usize, region: usize) -> u64 {
        let layer_base = (layer * self.slots) as u64 * self.expert_bytes as u64;
        layer_base + self.region_base[region] * self.slots as u64
    }

    /// Make one layer's selected experts resident.
    ///
    /// Returns the slot each expert landed in, in the order given. Misses
    /// are gathered on the host and sent as one DMA per expert on the copy
    /// stream; the caller must call [`ExpertStream::gate`] on its compute
    /// stream before using the slots.
    pub fn fetch(
        &mut self,
        layer: usize,
        experts: &[u32],
        host_weights: &[u8],
        out: &mut Vec<u16>,
    ) -> Result<(), String> {
        out.clear();
        let stage_i = self.next_stage;
        // The staging buffer being reused must have finished its previous
        // transfer, or the gather below would overwrite bytes still being
        // read by the DMA. That transfer belongs to whichever layer last
        // used this buffer.
        if let Some(prev) = self.stage_owner[stage_i] {
            let t = std::time::Instant::now();
            self.done[prev].sync()?;
            self.stats.wait_us += t.elapsed().as_secs_f64() * 1e6;
        }

        // A slot about to be overwritten may still be under a kernel from
        // an earlier layer or token: the gate event orders copy before
        // compute, not compute before copy. Without this the copy stream
        // can DMA into a slot the MoE kernels are reading, which shows up
        // as output that is right for a few tokens and then drifts.
        //
        // Measured: correct at 64 slots and above where nothing is
        // evicted, wrong from 48 down where evictions begin.
        //
        // The copy stream waits on the device for compute to drain, so
        // the host still does not block.
        self.compute_drained.record_null()?;
        self.compute_drained.wait(&self.copy)?;

        let mut staged = 0usize;
        let index = &self.index;
        // (pool slot, staging slot, expert) -- the expert is carried so a
        // diagnostic never has to re-derive the pairing, which is exactly
        // what the first version of this check got wrong.
        let mut pending: Vec<(u16, usize, u32)> = Vec::new();
        let mut jobs = Vec::with_capacity(experts.len());

        for &e in experts {
            let e16 = e as u16;
            match self.sets[layer].access(e16) {
                Lookup::Hit { slot } => {
                    self.stats.hits += 1;
                    // Pinned for the rest of this layer's batch: without
                    // it a later miss can evict an expert admitted a
                    // moment ago and reuse its slot, so two transfers
                    // land on the same bytes.
                    self.sets[layer].pin(slot);
                    out.push(slot);
                }
                Lookup::Full => {
                    return Err(format!(
                        "layer {layer}: cache full with {} slots and {} active experts",
                        self.slots,
                        experts.len()
                    ));
                }
                Lookup::Miss { slot, evicted } => {
                    self.stats.misses += 1;
                    self.sets[layer].pin(slot);
                    out.push(slot);
                    // Mirror the change into the device table, so the
                    // mapping kernel resolves this expert next time
                    // without a round trip. An evicted expert must be
                    // cleared first, or a stale entry would point a
                    // later token at a slot that no longer holds it.
                    if let Some(old) = evicted {
                        self.slot_of[layer * self.n_experts + old as usize] = NOT_RESIDENT;
                        self.slot_dirty.push(layer * self.n_experts + old as usize);
                    }
                    self.slot_of[layer * self.n_experts + e as usize] = slot as u32;
                    self.slot_dirty.push(layer * self.n_experts + e as usize);

                    // Queue the copy rather than doing it here. One
                    // thread memcpys 2.65 MB chunks at 2.32 GB/s on this
                    // host, which made the gather the bottleneck of the
                    // whole streaming path -- 8.13 ms/token at 32 slots
                    // against 0.05 ms of waiting for the DMA. The slices
                    // of different experts are independent and land in
                    // disjoint staging ranges, so they parallelise
                    // exactly.
                    let entry = &index[layer * self.n_experts + e as usize];
                    let mut slices = [(0u64, 0u64); 9];
                    let mut total = 0u64;
                    for (i, sl) in entry.slices.iter().enumerate() {
                        if sl.offset + sl.len > host_weights.len() as u64 {
                            return Err(format!(
                                "expert slice [{}, {}) runs past the weights section",
                                sl.offset,
                                sl.offset + sl.len
                            ));
                        }
                        slices[i] = (sl.offset, sl.len);
                        total += sl.len;
                    }
                    jobs.push(GatherPool::job(slices, staged * self.expert_bytes));
                    self.stats.bytes += total;
                    pending.push((slot, staged, e));
                    staged += 1;
                }
            }
        }

        // Send each region into its own place in the pool. Nine copies
        // per expert, but issued back to back from memory the host has
        // already gathered, so they cost submission rather than seeks.
        // All the copying for this layer.
        //
        // A layer misses at most `n_active` experts, and at useful cache
        // sizes far fewer: 0.64 per layer at 32 slots. Waking a thread
        // pool for a single 2.65 MB copy costs more than the copy --
        // measured 8.13 -> 8.92 ms/token when every layer went through
        // the pool. So small batches are copied inline and only larger
        // ones pay for the hand-off.
        if !jobs.is_empty() {
            let t0 = std::time::Instant::now();
            if jobs.len() < GATHER_MIN_JOBS {
                let dst = self.staging[stage_i].as_mut_slice();
                for j in &jobs {
                    let mut w = j.dst_off();
                    for &(o, l) in j.slices().iter().filter(|s| s.1 > 0) {
                        let (o, l) = (o as usize, l as usize);
                        dst[w..w + l].copy_from_slice(&host_weights[o..o + l]);
                        w += l;
                    }
                }
            } else {
                let st = &mut self.staging[stage_i];
                let (p, n) = (st.as_mut_slice().as_mut_ptr(), st.len());
                // SAFETY: the staging buffer outlives this call, the pool
                // is joined before `run` returns, and jobs write disjoint
                // ranges -- one staging slot per expert.
                unsafe {
                    self.gather.set_dst(p, n);
                    self.gather.run(jobs);
                }
            }
            self.stats.gather_us += t0.elapsed().as_secs_f64() * 1e6;
        }

        if std::env::var("ZERU_STREAM_VERIFY").is_ok() {
            // Does the staging buffer hold what the artifact holds?
            // Separates a bad gather from a bad copy.
            for &(_, st_slot, e) in &pending {
                let entry = &self.index[layer * self.n_experts + e as usize];
                let src = self.staging[stage_i].as_slice();
                let mut w = st_slot * self.expert_bytes;
                for sl in entry.slices.iter().filter(|s| s.len > 0) {
                    let n = (sl.len as usize).min(256);
                    let want = &host_weights[sl.offset as usize..][..n];
                    if &src[w..w + n] != want {
                        return Err(format!(
                            "GATHER wrong: layer {layer} expert {e} stage slot {st_slot}"
                        ));
                    }
                    w += sl.len as usize;
                }
            }
        }

        let pending_count = pending.len();
        let pending_experts: Vec<u32> = pending.iter().map(|&(_, _, e)| e).collect();
        let mut copies_issued = 0usize;
        for (slot, stage_slot, _) in pending {
            let mut src_off = stage_slot * self.expert_bytes;
            for r in 0..9 {
                let len = self.region_len[r] as usize;
                if len == 0 {
                    continue;
                }
                let dst = self
                    .pool
                    .sub_ptr(self.region_offset(layer, r, slot) as usize, len)?;
                // SAFETY: staging is pinned and not rewritten until
                // done[stage_i] is observed; the destination lies inside
                // the pool by construction of region_offset.
                unsafe {
                    copy_async_to(dst, &self.staging[stage_i], len, &self.copy, src_off)?;
                }
                if std::env::var("ZERU_STREAM_VERIFY").is_ok() {
                    // Read back this exact copy before issuing the next,
                    // so a wrong destination is attributed to one call.
                    self.copy.sync()?;
                    let off = self.region_offset(layer, r, slot) as usize;
                    let n = len.min(64);
                    let got = self.pool.download_at::<u8>(off, n)?;
                    let want = &self.staging[stage_i].as_slice()[src_off..src_off + n];
                    if got != want {
                        return Err(format!(
                            "COPY wrong: layer {layer} slot {slot} region {r}: \
dst +{off}, src +{src_off}, len {len}"
                        ));
                    }
                }
                src_off += len;
                copies_issued += 1;
                self.stats.copies += 1;
            }
        }
        // Publish the table changes before any kernel reads it. One
        // row per layer is small enough that re-uploading the layer's
        // row beats tracking scattered writes.
        if !self.slot_dirty.is_empty() {
            let row = &self.slot_of[layer * self.n_experts..][..self.n_experts];
            self.slot_of_dev_write(layer, row)?;
            self.slot_dirty.clear();
        }

        // The batch is complete: these slots may be evicted by a later
        // token.
        self.sets[layer].release();

        self.done[layer].record(&self.copy)?;
        self.stage_owner[stage_i] = Some(layer);
        self.last_fetch = Some(layer);

        if std::env::var("ZERU_STREAM_VERIFY").is_ok() {
            eprintln!(
                "  L{layer}: {} experts, {} missed, {} copies issued, stage {}",
                experts.len(),
                pending_count,
                copies_issued,
                stage_i
            );
        }

        // Verify the pool holds what the artifact holds, for the experts
        // just fetched. Reads back from the device and compares against
        // the mapping, so a wrong address or a short copy is caught here
        // rather than inferred from drifting output.
        if std::env::var("ZERU_STREAM_VERIFY").is_ok() {
            self.done[layer].sync()?;
            for (i, &e) in experts.iter().enumerate() {
                let slot = out[i];
                let was_miss = pending_experts.contains(&e);
                let entry = &self.index[layer * self.n_experts + e as usize];
                for (r, sl) in entry.slices.iter().enumerate() {
                    if sl.len == 0 {
                        continue;
                    }
                    let n = (sl.len as usize).min(4096);
                    let off = self.region_offset(layer, r, slot) as usize;
                    let got = self.pool.download_at::<u8>(off, n)?;
                    let want = &host_weights[sl.offset as usize..][..n];
                    if got != want {
                        let d = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
                        // Where did the bytes actually land? Scanning the
                        // other slots of this region turns "wrong" into a
                        // specific off-by-what.
                        let mut found = String::from("no expert of this layer");
                        for e2 in 0..self.n_experts {
                            let s2 = &self.index[layer * self.n_experts + e2].slices[r];
                            if s2.len == 0 {
                                continue;
                            }
                            if host_weights[s2.offset as usize..][..n] == got[..] {
                                found = format!("expert {e2}");
                                break;
                            }
                        }
                        return Err(format!(
                            "layer {layer} expert {e} slot {slot} region {r} \
({}): pool differs at byte {d} (got {:#04x}, want {:#04x}); \
the slot actually holds {found}",
                            if was_miss { "just copied" } else { "CACHE HIT" },
                            got[d],
                            want[d]
                        ));
                    }
                }
            }
        }

        if std::env::var("ZERU_STREAM_SYNC").is_ok() {
            // Diagnostic only: a full barrier after every fetch.
            self.done[layer].sync()?;
        }
        self.next_stage = (stage_i + 1) % self.staging.len();
        Ok(())
    }

    /// Make `compute` wait for the transfers issued by the last
    /// [`ExpertStream::fetch`].
    ///
    /// A device-side wait: the host does not block, which is what lets
    /// the copy overlap the kernels queued before it.
    pub fn gate(&self, compute: &Stream) -> Result<(), String> {
        match self.last_fetch {
            Some(l) => self.done[l].wait(compute),
            None => Ok(()),
        }
    }

    /// As [`ExpertStream::gate`] but for the null stream, which is where
    /// the decode kernels run.
    pub fn gate_null(&self) -> Result<(), String> {
        match self.last_fetch {
            Some(l) => self.done[l].wait_null(),
            None => Ok(()),
        }
    }
}
