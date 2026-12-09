//! Sanity checks. A simulator that produces plausible-looking wrong numbers
//! is worse than no simulator, so these pin the invariants.

use crate::cache::{simulate, Policy};
use crate::trace::Trace;

fn tr(skew: f64, locality: f64) -> Trace {
    Trace::synth(4, 32, 4, 500, skew, locality, 42)
}

#[test]
fn no_cache_never_hits() {
    let t = tr(0.8, 0.3);
    let st = simulate(&t, Policy::None, 8);
    assert_eq!(st.hits, 0);
    assert_eq!(st.hit_rate(), 0.0);
}

#[test]
fn total_accesses_match_trace_length() {
    let t = tr(0.8, 0.3);
    let expected = t.n_tokens as u64 * t.n_layers as u64 * t.n_active as u64;
    for p in [Policy::None, Policy::Lru, Policy::Lfu, Policy::Belady] {
        let st = simulate(&t, p, 8);
        assert_eq!(st.hits + st.misses, expected, "{p:?} lost accesses");
    }
}

#[test]
fn cache_holding_everything_only_misses_compulsory() {
    let t = tr(0.8, 0.3);
    // 32 experts, 32 slots: nothing is ever evicted.
    let st = simulate(&t, Policy::Lru, 32);
    assert_eq!(
        st.misses, st.compulsory,
        "with full capacity, every miss must be compulsory"
    );
    // And compulsory misses are bounded by layers * experts.
    assert!(st.compulsory <= (t.n_layers * t.n_experts) as u64);
}

#[test]
fn belady_is_an_upper_bound() {
    let t = tr(0.8, 0.3);
    for slots in [4u32, 8, 16] {
        let bel = simulate(&t, Policy::Belady, slots).hit_rate();
        for p in [
            Policy::Lru,
            Policy::Lfu,
            Policy::PinnedLru { pinned: slots / 2 },
        ] {
            let hr = simulate(&t, p, slots).hit_rate();
            assert!(
                hr <= bel + 1e-9,
                "{p:?} hit {hr:.4} > Belady {bel:.4} at {slots} slots"
            );
        }
    }
}

#[test]
fn more_slots_never_hurt() {
    let t = tr(0.8, 0.3);
    let mut prev = 0.0;
    for slots in [4u32, 8, 16, 24, 32] {
        let hr = simulate(&t, Policy::Lru, slots).hit_rate();
        assert!(
            hr >= prev - 1e-9,
            "LRU got worse with more slots: {prev} -> {hr}"
        );
        prev = hr;
    }
}

#[test]
fn skew_increases_hit_rate() {
    // The core assumption: skewed routing is what makes caching work.
    let flat = simulate(&tr(0.0, 0.0), Policy::Lru, 8).hit_rate();
    let skewed = simulate(&tr(1.2, 0.0), Policy::Lru, 8).hit_rate();
    assert!(
        skewed > flat + 0.05,
        "skew should help caching: flat={flat:.3} skewed={skewed:.3}"
    );
}

#[test]
fn locality_increases_hit_rate() {
    let none = simulate(&tr(0.4, 0.0), Policy::Lru, 8).hit_rate();
    let some = simulate(&tr(0.4, 0.6), Policy::Lru, 8).hit_rate();
    assert!(
        some > none + 0.05,
        "locality should help LRU: none={none:.3} some={some:.3}"
    );
}

#[test]
fn generator_actually_produces_skew() {
    let flat = tr(0.0, 0.0).top_quartile_share(0);
    let skewed = tr(1.2, 0.0).top_quartile_share(0);
    // Uniform: top quartile should be near 25%.
    assert!((flat - 0.25).abs() < 0.08, "uniform skew was {flat:.3}");
    assert!(
        skewed > 0.40,
        "zipf 1.2 gave only {skewed:.3} top-quartile share"
    );
}

#[test]
fn trace_indexing_is_consistent() {
    let t = tr(0.8, 0.3);
    for token in [0u32, 1, 250, 499] {
        for layer in 0..t.n_layers {
            let e = t.experts_at(token, layer);
            assert_eq!(e.len(), t.n_active as usize);
            // No duplicate experts within one routing decision.
            let mut v = e.to_vec();
            v.sort_unstable();
            v.dedup();
            assert_eq!(v.len(), e.len(), "duplicate expert at t={token} l={layer}");
            assert!(e.iter().all(|&x| x < t.n_experts as u16));
        }
    }
}
