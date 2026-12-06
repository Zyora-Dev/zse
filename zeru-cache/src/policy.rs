//! Eviction policy.
//!
//! LRU, chosen from measurement rather than intuition. A real routing trace
//! from OLMoE-1B-7B showed:
//!
//!   skew     44.5%  (top quartile of experts' share of activations)
//!   locality 41.0%  (activations reusing an expert from the previous token)
//!
//! Locality dominates skew, so recency beats popularity. Measured hit rates
//! at 16 slots/layer: LRU 54.1%, pinned+LRU 49.9%, LFU 43.3%. Pinning
//! globally-popular experts wastes slots, because the experts a token wants
//! are the ones the previous token wanted, not the ones most tokens want.
//!
//! Implementation: an intrusive doubly-linked list over a slot array, so
//! touch and evict are both O(1) with no allocation after construction.

/// Index of a cache slot. `NONE` is the null link.
pub type Slot = u16;
pub const NONE: Slot = u16::MAX;

/// Expert identifier within one layer.
pub type ExpertId = u16;

#[derive(Clone, Copy)]
struct Entry {
    expert: ExpertId,
    prev: Slot,
    next: Slot,
    /// Generation counter, for detecting stale handles after eviction.
    gen: u32,
}

/// Per-layer LRU over a fixed number of slots.
///
/// One instance per layer: experts from different layers never share slots,
/// since a layer's experts are only live during that layer's op.
pub struct LruSet {
    entries: Vec<Entry>,
    /// expert id -> slot, or NONE. Direct-mapped; experts per layer is small
    /// (64-128), so a flat array beats a hash map.
    by_expert: Vec<Slot>,
    head: Slot, // most recently used
    tail: Slot, // least recently used
    len: u16,
    cap: u16,
}

/// What a lookup found.
#[derive(Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Already resident. No I/O needed.
    Hit { slot: Slot },
    /// Not resident. Caller must load it into `slot`, which is now reserved
    /// for this expert. If `evicted` is Some, that expert was dropped.
    Miss {
        slot: Slot,
        evicted: Option<ExpertId>,
    },
}

impl LruSet {
    pub fn new(capacity: u16, n_experts: u16) -> Self {
        assert!(capacity > 0, "cache capacity must be non-zero");
        assert!(capacity as usize <= NONE as usize, "capacity too large");
        LruSet {
            entries: vec![
                Entry {
                    expert: 0,
                    prev: NONE,
                    next: NONE,
                    gen: 0
                };
                capacity as usize
            ],
            by_expert: vec![NONE; n_experts as usize],
            head: NONE,
            tail: NONE,
            len: 0,
            cap: capacity,
        }
    }

    pub fn capacity(&self) -> u16 {
        self.cap
    }
    pub fn len(&self) -> u16 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn contains(&self, e: ExpertId) -> bool {
        self.by_expert
            .get(e as usize)
            .map(|&s| s != NONE)
            .unwrap_or(false)
    }

    /// Look up an expert, promoting it to most-recently-used.
    ///
    /// On miss, allocates a slot (evicting the LRU entry if full) and marks
    /// it as holding `e`. The caller is responsible for actually loading the
    /// bytes; until it does, the slot's contents are undefined.
    pub fn access(&mut self, e: ExpertId) -> Lookup {
        if (e as usize) >= self.by_expert.len() {
            // Out-of-range expert id. Treat as a miss into the LRU slot
            // rather than panicking: this is reachable from a corrupt tape.
            let slot = self.tail;
            return Lookup::Miss {
                slot,
                evicted: None,
            };
        }

        let existing = self.by_expert[e as usize];
        if existing != NONE {
            self.promote(existing);
            return Lookup::Hit { slot: existing };
        }

        // Miss. Take a free slot, or evict the tail.
        let (slot, evicted) = if self.len < self.cap {
            let s = self.len as Slot;
            self.len += 1;
            (s, None)
        } else {
            let victim = self.tail;
            let old = self.entries[victim as usize].expert;
            self.by_expert[old as usize] = NONE;
            self.unlink(victim);
            self.entries[victim as usize].gen = self.entries[victim as usize].gen.wrapping_add(1);
            (victim, Some(old))
        };

        self.entries[slot as usize].expert = e;
        self.by_expert[e as usize] = slot;
        self.push_front(slot);

        Lookup::Miss { slot, evicted }
    }

    /// Which expert currently occupies a slot.
    pub fn expert_at(&self, slot: Slot) -> Option<ExpertId> {
        if (slot as usize) < self.len as usize {
            Some(self.entries[slot as usize].expert)
        } else {
            None
        }
    }

    /// Resident experts, most-recently-used first. For diagnostics.
    pub fn iter_mru(&self) -> impl Iterator<Item = ExpertId> + '_ {
        let mut cur = self.head;
        std::iter::from_fn(move || {
            if cur == NONE {
                None
            } else {
                let e = self.entries[cur as usize].expert;
                cur = self.entries[cur as usize].next;
                Some(e)
            }
        })
    }

    // --- list surgery ---

    fn promote(&mut self, slot: Slot) {
        if self.head == slot {
            return;
        }
        self.unlink(slot);
        self.push_front(slot);
    }

    fn unlink(&mut self, slot: Slot) {
        let (p, n) = {
            let e = &self.entries[slot as usize];
            (e.prev, e.next)
        };
        if p != NONE {
            self.entries[p as usize].next = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.entries[n as usize].prev = p;
        } else {
            self.tail = p;
        }
        let e = &mut self.entries[slot as usize];
        e.prev = NONE;
        e.next = NONE;
    }

    fn push_front(&mut self, slot: Slot) {
        self.entries[slot as usize].prev = NONE;
        self.entries[slot as usize].next = self.head;
        if self.head != NONE {
            self.entries[self.head as usize].prev = slot;
        }
        self.head = slot;
        if self.tail == NONE {
            self.tail = slot;
        }
    }
}
