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
    /// Positions whose KV is written. The next write goes here.
    pub len: u32,
    /// Pages holding this sequence's KV, in order.
    pub pages: Vec<PageId>,
    /// The token to feed next.
    pub next_token: u32,
    /// Stop when `len` reaches this.
    pub max_len: u32,
    pub finished: Option<Finish>,
    /// Prompt tokens not yet written to the KV cache.
    ///
    /// The scheduler owns this rather than the caller. Prefill moves
    /// three pieces of state together -- how much KV exists, what the
    /// sequence feeds next, and how much prompt is left -- and keeping
    /// them in one place is what makes them impossible to leave
    /// inconsistent. Patching them from outside is how prefill was
    /// got wrong twice.
    pub pending: Vec<u32>,
}

impl Seq {
    /// Is this sequence still writing its prompt?
    pub fn prefilling(&self) -> bool {
        !self.pending.is_empty()
    }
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
    /// Admit a sequence whose prompt KV is already resident.
    ///
    /// `prompt_len` positions are taken as written, so the pages for
    /// them are reserved up front. `admit_prompt` is the other case:
    /// nothing resident, the prompt written a position per pass.
    pub fn admit(&mut self, first_token: u32, prompt_len: u32, max_len: u32) -> Option<u64> {
        if self.seqs.len() >= self.width {
            return None;
        }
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
            pending: Vec::new(),
        });
        self.stats.admitted += 1;
        Some(id)
    }

    /// Admit a sequence with its whole prompt.
    ///
    /// Nothing is resident yet: `len` is 0 and every prompt token is
    /// pending. `take_prefill` walks them into the KV cache, however
    /// many fit in a pass.
    pub fn admit_prompt(&mut self, prompt: &[u32], _hint: u32, max_len: u32) -> Option<u64> {
        if self.seqs.len() >= self.width || prompt.is_empty() {
            return None;
        }
        if self.free.is_empty() {
            return None;
        }
        let pages: Vec<PageId> = vec![self.free.pop()?];
        let id = self.next_id;
        self.next_id += 1;
        self.seqs.push(Seq {
            id,
            len: 0,
            pages,
            next_token: prompt[0],
            max_len,
            finished: None,
            pending: prompt[1..].to_vec(),
        });
        self.stats.admitted += 1;
        Some(id)
    }

    /// Take a sequence's next prompt token, if it still has one.
    ///
    /// Returns None once the prompt is fully written, which is the
    /// signal that a sampled token is real output. The scheduler owns
    /// the prompt so that "how much KV exists" and "what is left to
    /// write" cannot drift apart -- keeping them in separate maps is
    /// what made prefill wrong twice.
    pub fn consume_prompt(&mut self, id: u64) -> Option<u32> {
        let s = self.seqs.iter_mut().find(|s| s.id == id)?;
        if s.pending.is_empty() {
            return None;
        }
        Some(s.pending.remove(0))
    }

    /// A chunk of one sequence's prompt, for a dedicated prefill pass.
    ///
    /// Returns `(id, tokens, first_position)`. `tokens[0]` is what the
    /// sequence feeds next and the rest follow it, so slot *k* writes
    /// position `first_position + k`. At most `width` of them, since
    /// that is how many slots a pass has.
    ///
    /// Only sequences that still have prompt left are offered: a
    /// decoding sequence has nothing to prefill.
    pub fn take_prefill(&self, width: usize) -> Option<(u64, Vec<u32>, u32)> {
        let s = self
            .seqs
            .iter()
            .find(|s| s.prefilling() && s.finished.is_none())?;
        let mut toks = vec![s.next_token];
        let take = s.pending.len().min(width.saturating_sub(1));
        toks.extend_from_slice(&s.pending[..take]);
        Some((s.id, toks, s.len))
    }

    /// Every sequence that still has prompt to write, each with the
    /// chunk it would take, packed to fill ONE pass of `width` slots.
    ///
    /// `take_prefill` hands the whole pass to a single sequence. That is
    /// right when one request is in flight -- it is the fastest path to
    /// first token -- and badly wrong at width: admitting 32 sequences
    /// costs 32 passes with 31 of 32 slots idle, measured as a ~184 ms
    /// stall and about 63% of throughput at batch 32 on a 7B model.
    /// Batch 8 showed no such tail, which is the control.
    ///
    /// Each entry is `(id, tokens, first_position, slot_offset)`: the
    /// caller writes `tokens[k]` of that sequence at slot
    /// `slot_offset + k`, position `first_position + k`, against that
    /// sequence's own block table row.
    ///
    /// Sequences are taken in order and each is given at most
    /// `per_seq` slots, so one long prompt cannot starve the rest.
    pub fn take_prefill_batch(
        &self,
        width: usize,
        per_seq: usize,
    ) -> Vec<(u64, Vec<u32>, u32, usize)> {
        let mut out = Vec::new();
        let mut used = 0usize;
        if width == 0 || per_seq == 0 {
            return out;
        }
        for s in self.seqs.iter() {
            if used >= width {
                break;
            }
            if !s.prefilling() || s.finished.is_some() {
                continue;
            }
            // next_token plus as much pending as fits, bounded by the
            // per-sequence cap and by what is left in the pass.
            let room = (width - used).min(per_seq);
            if room == 0 {
                break;
            }
            let mut toks = vec![s.next_token];
            let take = s.pending.len().min(room.saturating_sub(1));
            toks.extend_from_slice(&s.pending[..take]);
            let n = toks.len();
            out.push((s.id, toks, s.len, used));
            used += n;
        }
        out
    }

    /// Record a finished prefill pass.
    ///
    /// `wrote` positions are now resident. `sampled` is the prediction
    /// from the last of them, which the sequence continues from once
    /// its prompt is exhausted -- taking the last prompt token instead
    /// would write a position that is already written.
    ///
    /// Returns true when the prompt is finished, which is the signal
    /// that `sampled` is real output.
    pub fn finish_prefill(&mut self, id: u64, wrote: u32, sampled: u32) -> bool {
        let page = self.page;
        let Some(idx) = self.seqs.iter().position(|s| s.id == id) else {
            return false;
        };
        for _ in 0..wrote {
            if self.seqs[idx].len + 1 >= self.seqs[idx].capacity(page) {
                match self.free.pop() {
                    Some(p) => self.seqs[idx].pages.push(p),
                    None => {
                        self.seqs[idx].finished = Some(Finish::OutOfPages);
                        self.stats.out_of_pages += 1;
                        return false;
                    }
                }
            }
            self.seqs[idx].len += 1;
        }
        let s = &mut self.seqs[idx];
        // The pass wrote next_token plus `wrote - 1` pending tokens.
        let consumed = (wrote.saturating_sub(1) as usize).min(s.pending.len());
        s.pending.drain(..consumed);
        if s.pending.is_empty() {
            s.next_token = sampled;
            if s.len >= s.max_len {
                s.finished = Some(Finish::Length);
            }
            true
        } else {
            // Prompt remains: feed the next prompt token, not the
            // model's guess.
            s.next_token = s.pending.remove(0);
            false
        }
    }

    /// End a sequence on its own stop token.
    pub fn stop(&mut self, id: u64) {
        if let Some(s) = self.seqs.iter_mut().find(|s| s.id == id) {
            s.finished = Some(Finish::Stopped);
        }
    }

    pub fn advance(&mut self, tokens: &[u32], stop: &dyn Fn(u32) -> bool) {
        debug_assert_eq!(tokens.len(), self.seqs.len());
        self.stats.steps += 1;
        self.stats.width_sum += self.seqs.len() as u64;

        for (s, &t) in self.seqs.iter_mut().zip(tokens) {
            // A sequence still writing its prompt is being fed the
            // prompt, not its own output, so a stop token IN the
            // prompt must not end it. Gemma's chat template contains
            // <end_of_turn> between the user turn and the model turn:
            // testing it here ended every chat request at the template
            // boundary and returned an empty reply.
            let reading_prompt = s.prefilling();
            s.next_token = t;
            s.len += 1;

            if stop(t) && !reading_prompt {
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

    /// Several sequences share one prefill pass, packed end to end.
    ///
    /// The bug this guards: `take_prefill` gives the whole pass to one
    /// sequence, so admitting N costs N passes with N-1 slots idle.
    #[test]
    fn prefill_batch_packs_several_sequences() {
        let mut b = Batch::new(64, 16, 8);
        for _ in 0..3 {
            b.admit_prompt(&[1, 2, 3], 0, 64).unwrap();
        }
        let got = b.take_prefill_batch(8, 3);
        assert_eq!(got.len(), 3, "all three should share the pass");

        // Slot offsets must tile the pass with no gap and no overlap:
        // two sequences writing the same slot would mix their KV.
        let mut expect = 0usize;
        for (_, toks, pos, off) in &got {
            assert_eq!(*off, expect, "slots must be contiguous");
            assert_eq!(*pos, 0, "a fresh sequence starts at position 0");
            expect += toks.len();
        }
        assert!(expect <= 8, "must not exceed the pass width");
    }

    /// One long prompt cannot take the whole pass when others wait.
    #[test]
    fn prefill_batch_caps_each_sequence() {
        let mut b = Batch::new(64, 16, 8);
        b.admit_prompt(&(1..=20).collect::<Vec<u32>>(), 0, 64)
            .unwrap();
        b.admit_prompt(&[7, 8], 0, 64).unwrap();
        let got = b.take_prefill_batch(8, 4);
        assert_eq!(got.len(), 2, "the short prompt must still get a slot");
        assert_eq!(got[0].1.len(), 4, "the long prompt is capped at per_seq");
    }

    /// A decoding sequence has nothing to prefill and must not appear.
    #[test]
    fn prefill_batch_skips_decoding_sequences() {
        let mut b = Batch::new(64, 16, 8);
        let id = b.admit_prompt(&[1], 0, 64).unwrap();
        // One token of prompt: admitting it leaves `pending` empty, so
        // the sequence is already decoding.
        assert!(b.take_prefill_batch(8, 4).is_empty());
        let _ = id;
    }

    /// Width zero yields nothing rather than panicking.
    #[test]
    fn prefill_batch_handles_zero_width() {
        let mut b = Batch::new(64, 16, 8);
        b.admit_prompt(&[1, 2, 3], 0, 64).unwrap();
        assert!(b.take_prefill_batch(0, 4).is_empty());
        assert!(b.take_prefill_batch(8, 0).is_empty());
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

    /// Prompt residency and KV length advance together.
    ///
    /// These were separate pieces of state -- `Batch` held the length,
    /// a map beside it held the prompt -- and prefill was got wrong
    /// twice because a caller updated one without the other. Holding
    /// them in one place is the fix; this pins that they stay in step.
    #[test]
    fn the_prompt_is_consumed_exactly_once() {
        let prompt = [11u32, 22, 33, 44];
        let mut b = Batch::new(16, 16, 4);
        let id = b.admit_prompt(&prompt, 0, 64).expect("admitted");

        // Nothing is resident yet, and the first token is what the
        // sequence feeds.
        assert_eq!(b.seqs()[0].len, 0);
        assert_eq!(b.seqs()[0].next_token, prompt[0]);
        assert!(b.seqs()[0].prefilling());

        // Each pass writes one position and takes the next prompt
        // token, until none are left.
        let mut fed = vec![prompt[0]];
        for _ in 0..prompt.len() {
            match b.consume_prompt(id) {
                Some(t) => {
                    b.advance(&[t], &|_| false);
                    fed.push(t);
                }
                None => {
                    // Prompt resident: the sampled token is output.
                    b.advance(&[999], &|_| false);
                    break;
                }
            }
        }
        assert_eq!(fed, vec![11, 22, 33, 44], "every prompt token, once");
        assert!(!b.seqs()[0].prefilling(), "and no prompt left");
        // Four passes wrote the four prompt positions. The fifth,
        // which turns the last prompt token into the first output,
        // has not run yet -- `consume_prompt` returning None is what
        // tells the loop that the next sample is real output.
        assert_eq!(
            b.seqs()[0].len as usize,
            prompt.len(),
            "one position per pass, one per prompt token"
        );
        assert_eq!(b.consume_prompt(id), None, "and it stays consumed");
    }

    /// A stop token inside the prompt must not end the sequence.
    ///
    /// Gemma's chat template puts <end_of_turn> between the user turn
    /// and the model turn, so the prompt contains a stop token by
    /// construction. Testing every fed token ended the request at that
    /// boundary and the client got an empty reply.
    #[test]
    fn a_stop_token_in_the_prompt_does_not_stop_it() {
        const STOP: u32 = 107;
        let prompt = [2u32, 106, 1841, STOP, 106, 2516];
        let mut b = Batch::new(16, 16, 4);
        let id = b.admit_prompt(&prompt, 0, 64).expect("admitted");

        while let Some(t) = b.consume_prompt(id) {
            b.advance(&[t], &|x| x == STOP);
            assert!(
                b.seqs()[0].finished.is_none(),
                "the prompt's own stop token must not end it"
            );
        }
        // Once the prompt is written, a sampled stop DOES end it.
        b.advance(&[STOP], &|x| x == STOP);
        assert_eq!(b.seqs()[0].finished, Some(Finish::Stopped));
    }
}
