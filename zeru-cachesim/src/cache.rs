//! Expert cache policies.
//!
//! The cache holds whole experts (gate+up+down as one unit, as SSD-LLaMA
//! found works best). Capacity is in experts, not bytes, since all experts
//! in a layer are the same size.
//!
//! Each policy answers one question: given a fixed number of expert slots,
//! which experts do you keep?

use crate::trace::Trace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// No cache. Every activation faults. The floor.
    None,
    /// Least recently used.
    Lru,
    /// Least frequently used, over the whole run.
    Lfu,
    /// Pin the N most popular experts (from a profiling pass), rest is LRU.
    /// `pinned` is how many slots are reserved for pinning.
    PinnedLru { pinned: u32 },
    /// Oracle: knows the future, evicts whatever is used furthest away.
    /// Not implementable; it bounds what any real policy can achieve.
    Belady,
}

pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    /// Cold misses: first ever touch of that expert. Unavoidable.
    pub compulsory: u64,
}

impl Stats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Per-layer cache. Experts from different layers never share slots, since
/// a layer's experts are only live during that layer's op.
struct LayerCache {
    cap: u32,
    /// Resident expert ids, with the policy's bookkeeping value.
    resident: Vec<(u16, u64)>,
    pinned: Vec<u16>,
}

impl LayerCache {
    fn new(cap: u32, pinned: Vec<u16>) -> Self {
        LayerCache {
            cap,
            resident: Vec::with_capacity(cap as usize),
            pinned,
        }
    }

    fn contains(&self, e: u16) -> bool {
        self.pinned.contains(&e) || self.resident.iter().any(|&(x, _)| x == e)
    }

    fn dynamic_cap(&self) -> u32 {
        self.cap.saturating_sub(self.pinned.len() as u32)
    }
}

pub fn simulate(
    trace: &Trace,
    policy: Policy,
    // Expert slots available per layer.
    slots_per_layer: u32,
) -> Stats {
    let n_layers = trace.n_layers as usize;

    // Profiling pass for PinnedLru: count expert popularity over the first
    // 10% of tokens, mirroring the "profile ~10 real tokens" approach the
    // llama.cpp PoC used.
    let pinned_sets: Vec<Vec<u16>> = match policy {
        Policy::PinnedLru { pinned } => {
            let profile_tokens = (trace.n_tokens / 10).max(1);
            (0..trace.n_layers)
                .map(|l| {
                    let mut counts = vec![0u32; trace.n_experts as usize];
                    for t in 0..profile_tokens {
                        for &e in trace.experts_at(t, l) {
                            counts[e as usize] += 1;
                        }
                    }
                    let mut idx: Vec<u16> = (0..trace.n_experts as u16).collect();
                    idx.sort_unstable_by_key(|&e| std::cmp::Reverse(counts[e as usize]));
                    idx.truncate(pinned.min(slots_per_layer) as usize);
                    idx
                })
                .collect()
        }
        _ => vec![Vec::new(); n_layers],
    };

    // LFU needs global frequencies; compute them up front.
    let lfu_counts: Vec<Vec<u32>> = if policy == Policy::Lfu {
        (0..trace.n_layers)
            .map(|l| {
                let mut c = vec![0u32; trace.n_experts as usize];
                for t in 0..trace.n_tokens {
                    for &e in trace.experts_at(t, l) {
                        c[e as usize] += 1;
                    }
                }
                c
            })
            .collect()
    } else {
        Vec::new()
    };

    // Belady needs next-use distance; build per (layer, expert) use lists.
    let next_use: Vec<Vec<Vec<u32>>> = if policy == Policy::Belady {
        (0..trace.n_layers)
            .map(|l| {
                let mut uses = vec![Vec::new(); trace.n_experts as usize];
                for t in 0..trace.n_tokens {
                    for &e in trace.experts_at(t, l) {
                        uses[e as usize].push(t);
                    }
                }
                uses
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut caches: Vec<LayerCache> = (0..n_layers)
        .map(|l| LayerCache::new(slots_per_layer, pinned_sets[l].clone()))
        .collect();
    let mut seen: Vec<Vec<bool>> = vec![vec![false; trace.n_experts as usize]; n_layers];

    let mut st = Stats {
        hits: 0,
        misses: 0,
        compulsory: 0,
    };
    let mut clock: u64 = 0;

    for t in 0..trace.n_tokens {
        for l in 0..n_layers {
            for &e in trace.experts_at(t, l as u32) {
                clock += 1;

                if policy == Policy::None {
                    st.misses += 1;
                    if !seen[l][e as usize] {
                        seen[l][e as usize] = true;
                        st.compulsory += 1;
                    }
                    continue;
                }

                let c = &mut caches[l];
                if c.contains(e) {
                    st.hits += 1;
                    // Refresh recency for LRU-family policies.
                    if let Some(slot) = c.resident.iter_mut().find(|(x, _)| *x == e) {
                        slot.1 = clock;
                    }
                    continue;
                }

                st.misses += 1;
                if !seen[l][e as usize] {
                    seen[l][e as usize] = true;
                    st.compulsory += 1;
                }

                let cap = c.dynamic_cap();
                if cap == 0 {
                    continue;
                }

                if c.resident.len() as u32 >= cap {
                    // Evict per policy.
                    let victim = match policy {
                        Policy::Lru | Policy::PinnedLru { .. } => {
                            // Smallest timestamp.
                            c.resident
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, &(_, ts))| ts)
                                .map(|(i, _)| i)
                        }
                        Policy::Lfu => c
                            .resident
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, &(x, _))| lfu_counts[l][x as usize])
                            .map(|(i, _)| i),
                        Policy::Belady => {
                            // Evict the one used furthest in the future.
                            c.resident
                                .iter()
                                .enumerate()
                                .max_by_key(|(_, &(x, _))| {
                                    next_use[l][x as usize]
                                        .partition_point(|&u| u <= t)
                                        .checked_sub(0)
                                        .and_then(|i| next_use[l][x as usize].get(i).copied())
                                        .unwrap_or(u32::MAX)
                                })
                                .map(|(i, _)| i)
                        }
                        Policy::None => None,
                    };
                    if let Some(v) = victim {
                        c.resident.swap_remove(v);
                    }
                }
                c.resident.push((e, clock));
            }
        }
    }

    st
}
