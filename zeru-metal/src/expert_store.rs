//! Streaming expert weights from disk through the cache.
//!
//! `generate` currently uploads every expert of every layer to the GPU:
//! 3.9 GB for OLMoE, and 15.9 GB for Qwen3-30B, which does not fit on a
//! 16 GB machine. That is the problem the expert cache exists to solve.
//!
//! Design, given what the measurements showed:
//!
//!   - The cache holds a bounded number of experts per layer in one
//!     page-aligned arena, filled by threaded `pread` (7.63 GB/s measured,
//!     against 1.80 for mmap page faults).
//!   - On Apple Silicon that arena is GPU-addressable as-is, so a single
//!     `newBufferWithBytesNoCopy` over it gives the kernels access with no
//!     transfer. Verified by `no_copy_buffer_shares_memory_with_cpu`.
//!   - The kernels index experts by slot rather than by expert id, so the
//!     router's choice is translated to slots on the CPU and passed in the
//!     existing `sel` buffer.
//!
//! Measured hit rates on a real OLMoE routing trace: 16 slots/layer 54%,
//! 32 slots 78%, 48 slots 93%.

use std::collections::HashMap;

/// One expert's three matrices, as byte ranges in the backing file.
#[derive(Clone, Copy, Debug)]
pub struct ExpertSpan {
    pub gate_w: u64,
    pub gate_s: u64,
    pub gate_b: u64,
    pub up_w: u64,
    pub up_s: u64,
    pub up_b: u64,
    pub down_w: u64,
    pub down_s: u64,
    pub down_b: u64,
}

/// Sizes, identical for every expert in a model.
#[derive(Clone, Copy, Debug)]
pub struct ExpertSizes {
    pub gate_w: usize,
    pub gate_sb: usize,
    pub up_w: usize,
    pub up_sb: usize,
    pub down_w: usize,
    pub down_sb: usize,
}

impl ExpertSizes {
    /// Bytes one expert occupies when packed contiguously.
    ///
    /// Each projection contributes weights plus `sb` f16 scales plus `sb`
    /// f16 biases, i.e. `w + sb * 4` bytes.
    pub fn packed_bytes(&self) -> usize {
        self.gate_w + self.gate_sb * 4 + self.up_w + self.up_sb * 4 + self.down_w + self.down_sb * 4
    }

    /// Offsets of each piece within a packed expert block.
    ///
    /// Layout written by `pack_experts`, per projection:
    ///   weights, then scales, then biases -- all contiguous.
    ///
    /// Each scale/bias section is therefore `sb * 4` bytes, not `sb * 2`:
    /// `sb` f16 scales AND `sb` f16 biases. An earlier version advanced by
    /// `sb * 2`, so every offset after the first landed inside the previous
    /// projection's biases. The model still ran and produced token 0 for
    /// every position.
    pub fn offsets(&self) -> [usize; 6] {
        let o0 = 0; // gate weights
        let o1 = o0 + self.gate_w; // gate scales (biases at +sb*2)
        let o2 = o1 + self.gate_sb * 4; // up weights
        let o3 = o2 + self.up_w; // up scales
        let o4 = o3 + self.up_sb * 4; // down weights
        let o5 = o4 + self.down_w; // down scales
        [o0, o1, o2, o3, o4, o5]
    }
}

/// Which slot each requested expert landed in, and whether it was a hit.
#[derive(Debug, Default)]
pub struct Residency {
    pub slots: Vec<u32>,
    pub hits: usize,
    pub misses: usize,
}

/// Plans how experts map to a bounded set of GPU-visible slots.
///
/// This is the policy half; the I/O half is `zeru_cache::ExpertCache`.
/// Kept separate so the slot mapping can be tested without touching disk.
pub struct SlotMap {
    /// expert id -> slot, per layer.
    maps: Vec<HashMap<u32, u32>>,
    /// slot -> expert id (u32::MAX = empty), per layer.
    occupants: Vec<Vec<u32>>,
    /// LRU recency stamp per slot, per layer.
    stamps: Vec<Vec<u64>>,
    slots_per_layer: u32,
    clock: u64,
}

impl SlotMap {
    pub fn new(n_layers: usize, slots_per_layer: u32) -> Self {
        assert!(slots_per_layer > 0);
        SlotMap {
            maps: vec![HashMap::new(); n_layers],
            occupants: vec![vec![u32::MAX; slots_per_layer as usize]; n_layers],
            stamps: vec![vec![0u64; slots_per_layer as usize]; n_layers],
            slots_per_layer,
            clock: 0,
        }
    }

    pub fn slots_per_layer(&self) -> u32 {
        self.slots_per_layer
    }

    /// Map a layer's requested experts to slots, evicting LRU on miss.
    ///
    /// Returns the slot for each expert in order, plus which were misses.
    /// A miss means the caller must load that expert's bytes into the slot
    /// before the kernels run.
    pub fn resolve(&mut self, layer: usize, experts: &[u32]) -> (Residency, Vec<(u32, u32)>) {
        let mut res = Residency {
            slots: Vec::with_capacity(experts.len()),
            ..Default::default()
        };
        let mut to_load = Vec::new();

        for &e in experts {
            self.clock += 1;
            if let Some(&slot) = self.maps[layer].get(&e) {
                self.stamps[layer][slot as usize] = self.clock;
                res.hits += 1;
                res.slots.push(slot);
                continue;
            }
            res.misses += 1;

            // Find a free slot, else evict the least recently used one that
            // is not already claimed by this same request.
            let claimed: Vec<u32> = res.slots.clone();
            let mut victim = u32::MAX;
            for s in 0..self.slots_per_layer {
                if self.occupants[layer][s as usize] == u32::MAX {
                    victim = s;
                    break;
                }
            }
            if victim == u32::MAX {
                let mut oldest = u64::MAX;
                for s in 0..self.slots_per_layer {
                    if claimed.contains(&s) {
                        continue;
                    }
                    let st = self.stamps[layer][s as usize];
                    if st < oldest {
                        oldest = st;
                        victim = s;
                    }
                }
            }
            assert_ne!(
                victim,
                u32::MAX,
                "slots_per_layer must exceed n_active, else a single token \
cannot hold its own working set"
            );

            let old = self.occupants[layer][victim as usize];
            if old != u32::MAX {
                self.maps[layer].remove(&old);
            }
            self.occupants[layer][victim as usize] = e;
            self.maps[layer].insert(e, victim);
            self.stamps[layer][victim as usize] = self.clock;

            res.slots.push(victim);
            to_load.push((e, victim));
        }
        (res, to_load)
    }

    pub fn resident(&self, layer: usize) -> impl Iterator<Item = u32> + '_ {
        self.occupants[layer]
            .iter()
            .copied()
            .filter(|&e| e != u32::MAX)
    }
}
