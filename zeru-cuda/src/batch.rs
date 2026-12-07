//! Many sequences sharing one weight read.
//!
//! Decode at batch 1 runs at **14% of the A100's 1607 GB/s roofline**:
//! a Qwen3 token reads 1.65 GB of weights, which is 1.03 ms at the
//! roofline against 7.14 ms measured. The gap is ~812 kernel launches
//! per token, most of them 4-24 us, which is launch-overhead territory
//! rather than bandwidth.
//!
//! Batching does not reduce that launch count -- the same kernels run
//! with more rows each -- it amortises it. B sequences advance per step,
//! so fixed cost is paid once for B tokens instead of once per token.
//!
//! The KV cache was already paged with a block table, which is the piece
//! that makes this tractable: sequences need not be contiguous, so one
//! can finish and be replaced without moving anyone else's pages. That
//! is what makes the batching *continuous* rather than static.
//!
//! What this module owns: the page pool, per-sequence block tables, and
//! admitting and retiring sequences. The kernels and the decode loop are
//! elsewhere.

/// A page of KV, shared by all sequences through the block tables.
pub type PageId = u32;

/// Why a sequence left the batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// Produced its stop token.
    Stopped,
    /// Reached the caller's token budget.
    Length,
    /// No free page when it needed to grow.
    OutOfPages,
}

/// One sequence in flight.
pub struct Seq {
    pub id: u64,
    /// Tokens produced so far, including the prompt.
    pub len: u32,
    /// Pages holding this sequence's KV, in order.
    pub pages: Vec<PageId>,
    /// The token to feed next.
    pub next_token: u32,
    /// Stop when `len` reaches this.
    pub max_len: u32,
    pub finished: Option<Finish>,
}

impl Seq {
    /// Capacity in tokens, given the page size.
    pub fn capacity(&self, page: u32) -> u32 {
        self.pages.len() as u32 * page
    }
}

/// A pool of KV pages and the sequences drawing on it.
///
/// Pages are handed out one at a time as sequences grow, and returned
/// when a sequence finishes. A sequence that cannot get a page is
/// retired rather than truncated: a wrong answer is worse than a
/// refused one, and the caller can resubmit it.
pub struct Batch {
    free: Vec<PageId>,
    seqs: Vec<Seq>,
    page: u32,
    /// How many sequences may run at once. Beyond this, admission waits.
    width: usize,
    next_id: u64,
    pub stats: BatchStats,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct BatchStats {
    pub admitted: u64,
    pub finished: u64,
    pub steps: u64,
    /// Sum of batch width over steps, for the mean occupancy.
    pub width_sum: u64,
    pub out_of_pages: u64,
}

impl BatchStats {
    /// Mean sequences per step. The number that says whether batching
    /// is actually happening, as opposed to one sequence at a time.
    pub fn mean_width(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.width_sum as f64 / self.steps as f64
        }
    }
}

impl Batch {
    pub fn new(total_pages: u32, page: u32, width: usize) -> Batch {
        Batch {
            // Handed out from the back, so the first sequence gets page
            // 0 and traces stay readable.
            free: (0..total_pages).rev().collect(),
            seqs: Vec::with_capacity(width),
            page,
            width,
            next_id: 0,
            stats: BatchStats::default(),
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }
    pub fn len(&self) -> usize {
        self.seqs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }
    pub fn seqs(&self) -> &[Seq] {
        &self.seqs
    }

    /// Admit a sequence, if there is room and a page for it.
    ///
    /// Returns its id, or None when the batch is full or out of pages.
    /// Callers treat None as back-pressure rather than an error.
    pub fn admit(&mut self, first_token: u32, prompt_len: u32, max_len: u32) -> Option<u64> {
        if self.seqs.len() >= self.width {
            return None;
        }
        // Enough pages for the prompt, which is already in the KV cache
        // by the time a sequence joins the decode loop.
        let need = prompt_len.div_ceil(self.page).max(1) as usize;
        if self.free.len() < need {
            return None;
        }
        let pages: Vec<PageId> = (0..need).filter_map(|_| self.free.pop()).collect();
        let id = self.next_id;
        self.next_id += 1;
        self.seqs.push(Seq {
            id,
            len: prompt_len,
            pages,
            next_token: first_token,
            max_len,
            finished: None,
        });
        self.stats.admitted += 1;
        Some(id)
    }

    /// Record a step's output and grow or retire each sequence.
    ///
    /// `tokens` is one per live sequence, in `seqs()` order. `stop` says
    /// whether a token ends its sequence.
    pub fn advance(&mut self, tokens: &[u32], stop: &dyn Fn(u32) -> bool) {
        debug_assert_eq!(tokens.len(), self.seqs.len());
        self.stats.steps += 1;
        self.stats.width_sum += self.seqs.len() as u64;

        for (s, &t) in self.seqs.iter_mut().zip(tokens) {
            s.next_token = t;
            s.len += 1;

            if stop(t) {
                s.finished = Some(Finish::Stopped);
            } else if s.len >= s.max_len {
                s.finished = Some(Finish::Length);
            } else if s.len >= s.capacity(self.page) {
                // Needs another page to hold the next token's KV.
                match self.free.pop() {
                    Some(p) => s.pages.push(p),
                    None => {
                        s.finished = Some(Finish::OutOfPages);
                        self.stats.out_of_pages += 1;
                    }
                }
            }
        }
    }

    /// Remove finished sequences and return their pages to the pool.
    ///
    /// This is what makes the batching continuous: a finished sequence
    /// leaves immediately and its slot is reusable on the next step,
    /// rather than the whole batch waiting for its slowest member.
    pub fn retire(&mut self) -> Vec<(u64, Finish)> {
        let mut out = Vec::new();
        let (free, stats) = (&mut self.free, &mut self.stats);
        self.seqs.retain(|s| match s.finished {
            None => true,
            Some(why) => {
                free.extend_from_slice(&s.pages);
                stats.finished += 1;
                out.push((s.id, why));
                false
            }
        });
        out
    }

    /// The block tables, flattened for upload: `width * max_pages`
    /// entries, row `i` holding sequence `i`'s pages.
    ///
    /// Unused entries repeat the sequence's last page rather than being
    /// left undefined: the attention kernel bounds its reads by the
    /// sequence length, so those slots are never used, and a repeated
    /// valid page cannot fault if that bound is ever wrong.
    pub fn block_tables(&self, max_pages: usize) -> Vec<u32> {
        let mut t = vec![0u32; self.width * max_pages];
        for (i, s) in self.seqs.iter().enumerate() {
            let last = *s.pages.last().unwrap_or(&0);
            for j in 0..max_pages {
                t[i * max_pages + j] = *s.pages.get(j).unwrap_or(&last);
            }
        }
        t
    }

    /// Each live sequence's length, for the attention kernel.
    pub fn lengths(&self) -> Vec<u32> {
        self.seqs.iter().map(|s| s.len).collect()
    }

    /// Each live sequence's next input token.
    pub fn tokens(&self) -> Vec<u32> {
        self.seqs.iter().map(|s| s.next_token).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn never_stop(_: u32) -> bool {
        false
    }

    #[test]
    fn admits_up_to_the_width() {
        let mut b = Batch::new(64, 16, 4);
        for _ in 0..4 {
            assert!(b.admit(1, 16, 100).is_some());
        }
        assert_eq!(b.admit(1, 16, 100), None, "the fifth must wait");
        assert_eq!(b.len(), 4);
    }

    #[test]
    fn admission_needs_pages_for_the_prompt() {
        // 4 pages of 16 tokens. A 48-token prompt needs 3 of them.
        let mut b = Batch::new(4, 16, 8);
        assert!(b.admit(1, 48, 100).is_some());
        assert_eq!(b.free_pages(), 1);
        // Only one page left, so a second 48-token prompt cannot start.
        assert_eq!(b.admit(1, 48, 100), None);
        // But a short one can.
        assert!(b.admit(1, 16, 100).is_some());
        assert_eq!(b.free_pages(), 0);
    }

    /// The property that makes the batching continuous: a finished
    /// sequence frees its slot and its pages immediately.
    #[test]
    fn retiring_returns_pages_and_frees_the_slot() {
        let mut b = Batch::new(8, 16, 2);
        b.admit(1, 16, 100).unwrap();
        b.admit(1, 16, 100).unwrap();
        assert_eq!(b.free_pages(), 6);
        assert_eq!(b.admit(1, 16, 100), None, "full");

        // Stop the first sequence. The second survives and grows onto a
        // new page in the same step, so the free count moves for two
        // reasons -- assert the property, not a guessed total.
        let before = b.free_pages();
        let held_by_seq0 = b.seqs()[0].pages.len();
        b.advance(&[42, 7], &|t| t == 42);
        let grew = b.free_pages();
        let done = b.retire();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].1, Finish::Stopped);
        assert_eq!(
            b.free_pages(),
            grew + held_by_seq0,
            "the stopped sequence's pages came back"
        );
        assert!(b.free_pages() <= before, "growth consumed at least as much");
        assert!(b.admit(1, 16, 100).is_some(), "its slot is reusable");
    }

    #[test]
    fn a_sequence_grows_a_page_at_a_time() {
        let mut b = Batch::new(8, 4, 1);
        b.admit(1, 4, 100).unwrap(); // one page, full
        assert_eq!(b.seqs()[0].pages.len(), 1);
        b.advance(&[9], &never_stop); // len 5 > capacity 4
        assert_eq!(b.seqs()[0].pages.len(), 2, "grew when it had to");
        assert_eq!(b.free_pages(), 6);
    }

    /// Running out of pages retires the sequence rather than letting it
    /// write past its last page. A refused answer beats a wrong one.
    #[test]
    fn exhausting_pages_retires_rather_than_corrupts() {
        let mut b = Batch::new(1, 4, 1);
        b.admit(1, 4, 100).unwrap();
        assert_eq!(b.free_pages(), 0);
        b.advance(&[9], &never_stop);
        assert_eq!(b.seqs()[0].finished, Some(Finish::OutOfPages));
        assert_eq!(b.stats.out_of_pages, 1);
        let done = b.retire();
        assert_eq!(done[0].1, Finish::OutOfPages);
        assert_eq!(b.free_pages(), 1, "the page came back");
    }

    #[test]
    fn length_limit_stops_a_sequence() {
        let mut b = Batch::new(16, 16, 1);
        b.admit(1, 4, 6).unwrap();
        b.advance(&[2], &never_stop); // len 5
        assert!(b.seqs()[0].finished.is_none());
        b.advance(&[3], &never_stop); // len 6 == max
        assert_eq!(b.seqs()[0].finished, Some(Finish::Length));
    }

    /// Pages must never be double-issued: two sequences writing the same
    /// page would corrupt each other's KV, which shows up as fluent
    /// nonsense rather than a crash.
    #[test]
    fn pages_are_never_issued_twice() {
        let mut b = Batch::new(12, 2, 4);
        for _ in 0..4 {
            b.admit(1, 2, 100).unwrap();
        }
        for _ in 0..4 {
            b.advance(&[1, 1, 1, 1], &never_stop);
            let mut seen = std::collections::HashSet::new();
            for s in b.seqs() {
                for p in &s.pages {
                    assert!(seen.insert(*p), "page {p} issued twice");
                }
            }
        }
    }

    /// Pages are conserved: free + held always equals the pool.
    #[test]
    fn pages_are_conserved_across_churn() {
        const TOTAL: u32 = 16;
        let mut b = Batch::new(TOTAL, 2, 3);
        let mut rng: u64 = 0x2545F4914F6CDD1D;
        for _ in 0..200 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            if (rng >> 60) % 2 == 0 {
                b.admit(1, 2, 20);
            }
            let toks: Vec<u32> = (0..b.len())
                .map(|i| if (rng >> (i + 8)) % 7 == 0 { 42 } else { 1 })
                .collect();
            b.advance(&toks, &|t| t == 42);
            b.retire();

            let held: usize = b.seqs().iter().map(|s| s.pages.len()).sum();
            assert_eq!(
                held + b.free_pages(),
                TOTAL as usize,
                "pages leaked or were duplicated"
            );
        }
    }

    /// Unused block-table entries repeat the last valid page, so a
    /// stray read cannot fault.
    #[test]
    fn block_table_pads_with_a_valid_page() {
        let mut b = Batch::new(8, 4, 2);
        b.admit(1, 4, 100).unwrap();
        let t = b.block_tables(4);
        assert_eq!(t.len(), 2 * 4, "width x max_pages");
        let p0 = b.seqs()[0].pages[0];
        assert!(t[..4].iter().all(|&x| x == p0), "padded with page {p0}");
    }

    #[test]
    fn mean_width_reports_actual_batching() {
        let mut b = Batch::new(32, 16, 4);
        b.admit(1, 16, 100).unwrap();
        b.advance(&[1], &never_stop);
        b.admit(1, 16, 100).unwrap();
        b.advance(&[1, 1], &never_stop);
        b.advance(&[1, 1], &never_stop);
        // widths 1, 2, 2 -> mean 5/3
        assert!((b.stats.mean_width() - 5.0 / 3.0).abs() < 1e-9);
    }
}
