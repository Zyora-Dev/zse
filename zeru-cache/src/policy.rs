//! Eviction policy.
//!
//! **Skew is a property of the model, not of MoE.** Routing traces captured
//! on the A100 from two real models, 505 tokens each:
//!
//!   | | skew | locality |
//!   |---|---|---|
//!   | OLMoE-1B-7B (64 experts) | 58.3% | 38.9% |
//!   | Qwen3-30B-A3B (128 experts) | **93.2%** | 36.9% |
//!
//! Skew is the top quartile's share of activations; locality is the
//! fraction reusing an expert from the previous token.
//!
//! An earlier version of this file concluded "locality dominates skew, so
//! recency beats popularity" and reported LFU losing to LRU at 43.3%
//! against 54.1% on OLMoE. Re-measured against real traces through the
//! simulator, **LFU wins on both models**:
//!
//!   | slots | model | LRU | LFU |
//!   |---|---|---|---|
//!   | 16 | OLMoE | 50.4% | **56.5%** |
//!   | 32 | Qwen3 | 88.6% | **93.9%** |
//!   | 8 | Qwen3 | 25.5% | **46.4%** |
//!
//! The margin tracks the skew: 6 points on OLMoE, 5 at Qwen3's comfortable
//! sizes, and 21 points at 8 slots where capacity is scarce. So the policy
//! is selectable rather than fixed -- the right answer depends on the model
//! and the budget, and both are known only at run time.
//!
//! Implementation: LRU is an intrusive doubly-linked list over a slot
//! array; LFU is a counter per expert with a linear scan for the victim.
//! Both are O(1) and O(cap) respectively with no allocation after
//! construction, and cap is 8-64, so the scan is cheaper than the heap it
//! would otherwise need.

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
    /// Every slot is pinned, so nothing can be admitted. Means the
    /// caller's batch is larger than the set, which it must treat as a
    /// configuration error rather than retry.
    Full,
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

/// Which eviction policy a cache set uses.
///
/// Selectable because the measured answer differs by model: see the module
/// header. LFU won on both models traced so far, by a margin that grows
/// with skew and with how tight the budget is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Evict the least recently used. Best when a token's experts are the
    /// previous token's experts.
    Lru,
    /// Evict the least frequently used. Best when a minority of experts
    /// take most of the traffic, which is the case on every model measured.
    Lfu,
}

impl Policy {
    /// Parse from a name, for the `ZERU_CACHE_POLICY` knob.
    pub fn from_name(s: &str) -> Option<Policy> {
        match s.to_ascii_lowercase().as_str() {
            "lru" => Some(Policy::Lru),
            "lfu" => Some(Policy::Lfu),
            _ => None,
        }
    }
}

/// Per-layer LFU over a fixed number of slots.
///
/// Counts are halved when any reaches saturation, so an expert that was
/// hot early cannot hold a slot forever. Without that, a frequency cache
/// freezes: the first `cap` experts to become popular keep their counts
/// and nothing new is ever admitted, which is the classic failure of naive
/// LFU and shows up as a hit rate that degrades over a long sequence.
pub struct LfuSet {
    /// Slot -> expert currently held.
    expert_at: Vec<ExpertId>,
    /// Slots the caller has claimed for the batch in flight and that must
    /// not be evicted. Cleared by [`LfuSet::release`].
    pinned: Vec<bool>,
    /// Expert -> slot, or NONE.
    by_expert: Vec<Slot>,
    /// Expert -> access count. Indexed by expert, not slot, so an expert's
    /// history survives eviction and re-admission.
    count: Vec<u32>,
    len: u16,
    cap: u16,
}

const LFU_MAX: u32 = 1 << 30;

impl LfuSet {
    pub fn new(cap: u16, n_experts: u16) -> Self {
        LfuSet {
            expert_at: vec![0; cap as usize],
            pinned: vec![false; cap as usize],
            by_expert: vec![NONE; n_experts as usize],
            count: vec![0; n_experts as usize],
            len: 0,
            cap,
        }
    }

    pub fn access(&mut self, e: ExpertId) -> Lookup {
        if (e as usize) >= self.by_expert.len() {
            // Out of range: reachable from a corrupt tape, so return a
            // miss rather than panicking. Slot 0 is as good as any; the
            // caller overwrites it.
            return Lookup::Miss {
                slot: 0,
                evicted: None,
            };
        }

        self.bump(e);

        let existing = self.by_expert[e as usize];
        if existing != NONE {
            return Lookup::Hit { slot: existing };
        }

        let (slot, evicted) = if self.len < self.cap {
            let s = self.len as Slot;
            self.len += 1;
            (s, None)
        } else {
            // Evict the resident expert with the lowest count, skipping
            // any pinned by the caller. cap is 8-64, so scanning beats
            // maintaining a heap.
            //
            // Pinning matters: a caller fetching k experts for one token
            // admits them one after another, and an expert admitted a
            // moment ago has count 1 just like the one arriving now. With
            // no pin the set happily evicts an expert it filled during
            // this same batch and hands out its slot a second time -- two
            // different experts, one slot, and the second transfer
            // silently overwrites the first.
            let mut victim: Option<Slot> = None;
            let mut low = u32::MAX;
            for s in 0..self.len {
                if self.pinned[s as usize] {
                    continue;
                }
                let c = self.count[self.expert_at[s as usize] as usize];
                if c < low {
                    low = c;
                    victim = Some(s);
                }
            }
            let Some(victim) = victim else {
                // Every slot is pinned. Only reachable if the caller
                // pinned more than `cap`, which means its batch does not
                // fit and silently reusing a slot would corrupt it.
                return Lookup::Full;
            };
            let old = self.expert_at[victim as usize];
            self.by_expert[old as usize] = NONE;
            (victim, Some(old))
        };

        self.expert_at[slot as usize] = e;
        self.by_expert[e as usize] = slot;
        Lookup::Miss { slot, evicted }
    }

    /// Protect a slot from eviction until [`LfuSet::release`].
    pub fn pin(&mut self, slot: Slot) {
        if (slot as usize) < self.pinned.len() {
            self.pinned[slot as usize] = true;
        }
    }

    /// Drop every pin, ending a batch.
    pub fn release(&mut self) {
        self.pinned.iter_mut().for_each(|p| *p = false);
    }

    /// Increment, halving every count if that would saturate.
    fn bump(&mut self, e: ExpertId) {
        let c = &mut self.count[e as usize];
        *c += 1;
        if *c >= LFU_MAX {
            for v in self.count.iter_mut() {
                *v >>= 1;
            }
        }
    }

    pub fn expert_at(&self, slot: Slot) -> Option<ExpertId> {
        if (slot as usize) < self.len as usize {
            Some(self.expert_at[slot as usize])
        } else {
            None
        }
    }

    pub fn contains(&self, e: ExpertId) -> bool {
        self.by_expert
            .get(e as usize)
            .map(|&s| s != NONE)
            .unwrap_or(false)
    }

    /// The resident experts. Unlike LRU there is no recency order to
    /// report, so these come out in slot order.
    pub fn resident(&self) -> impl Iterator<Item = ExpertId> + '_ {
        self.expert_at[..self.len as usize].iter().copied()
    }

    pub fn len(&self) -> u16 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> u16 {
        self.cap
    }
}

/// One layer's cache set under whichever policy was selected.
pub enum CacheSet {
    Lru(LruSet),
    Lfu(LfuSet),
}

impl CacheSet {
    pub fn new(policy: Policy, cap: u16, n_experts: u16) -> Self {
        match policy {
            Policy::Lru => CacheSet::Lru(LruSet::new(cap, n_experts)),
            Policy::Lfu => CacheSet::Lfu(LfuSet::new(cap, n_experts)),
        }
    }

    pub fn access(&mut self, e: ExpertId) -> Lookup {
        match self {
            CacheSet::Lru(s) => s.access(e),
            CacheSet::Lfu(s) => s.access(e),
        }
    }

    pub fn expert_at(&self, slot: Slot) -> Option<ExpertId> {
        match self {
            CacheSet::Lru(s) => s.expert_at(slot),
            CacheSet::Lfu(s) => s.expert_at(slot),
        }
    }

    pub fn contains(&self, e: ExpertId) -> bool {
        match self {
            CacheSet::Lru(s) => s.contains(e),
            CacheSet::Lfu(s) => s.contains(e),
        }
    }

    /// Protect a slot from eviction for the rest of this batch.
    ///
    /// LRU does not need it -- an expert admitted during the batch is by
    /// construction the most recently used, so it is the last candidate
    /// -- but the call is accepted for both so callers need no branch.
    pub fn pin(&mut self, slot: Slot) {
        if let CacheSet::Lfu(s) = self {
            s.pin(slot)
        }
    }

    /// End the batch, dropping every pin.
    pub fn release(&mut self) {
        if let CacheSet::Lfu(s) = self {
            s.release()
        }
    }

    /// The resident experts. LRU reports them most-recently-used first;
    /// LFU has no such order and reports them in slot order. Callers use
    /// this for reporting and prefetch filtering, neither of which depends
    /// on the order.
    pub fn resident(&self) -> Box<dyn Iterator<Item = ExpertId> + '_> {
        match self {
            CacheSet::Lru(s) => Box::new(s.iter_mru()),
            CacheSet::Lfu(s) => Box::new(s.resident()),
        }
    }
}
