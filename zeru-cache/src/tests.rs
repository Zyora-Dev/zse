//! Tests. The LRU invariants are cheap to check and expensive to get wrong;
//! the I/O tests run against a real file because the whole point is the
//! syscall path.

use crate::policy::{Lookup, LruSet};
use crate::*;
use std::io::Write;

// ---------------- policy ----------------

#[test]
fn hit_after_insert() {
    let mut c = LruSet::new(4, 16);
    assert!(matches!(c.access(3), Lookup::Miss { .. }));
    assert!(matches!(c.access(3), Lookup::Hit { .. }));
    assert!(c.contains(3));
}

#[test]
fn evicts_least_recently_used() {
    let mut c = LruSet::new(3, 16);
    for e in [1u16, 2, 3] {
        c.access(e);
    }
    c.access(1); // 1 is now MRU; 2 is LRU
    match c.access(4) {
        Lookup::Miss { evicted, .. } => assert_eq!(evicted, Some(2)),
        other => panic!("expected miss, got {other:?}"),
    }
    assert!(c.contains(1) && c.contains(3) && c.contains(4));
    assert!(!c.contains(2));
}

#[test]
fn mru_order_is_maintained() {
    let mut c = LruSet::new(4, 16);
    for e in [1u16, 2, 3, 4] {
        c.access(e);
    }
    assert_eq!(c.iter_mru().collect::<Vec<_>>(), vec![4, 3, 2, 1]);
    c.access(2);
    assert_eq!(c.iter_mru().collect::<Vec<_>>(), vec![2, 4, 3, 1]);
    c.access(1);
    assert_eq!(c.iter_mru().collect::<Vec<_>>(), vec![1, 2, 4, 3]);
}

#[test]
fn slots_are_reused_not_leaked() {
    let mut c = LruSet::new(2, 64);
    let mut seen = std::collections::HashSet::new();
    for e in 0u16..50 {
        if let Lookup::Miss { slot, .. } = c.access(e) {
            seen.insert(slot);
        }
    }
    // Only two slots exist; 50 misses must cycle through them.
    assert_eq!(seen.len(), 2, "slots leaked: {seen:?}");
    assert_eq!(c.len(), 2);
}

#[test]
fn repeated_access_never_evicts() {
    let mut c = LruSet::new(2, 16);
    c.access(1);
    c.access(2);
    for _ in 0..100 {
        assert!(matches!(c.access(1), Lookup::Hit { .. }));
        assert!(matches!(c.access(2), Lookup::Hit { .. }));
    }
    assert_eq!(c.len(), 2);
}

#[test]
fn full_capacity_never_misses_twice() {
    // Capacity == expert count: after the compulsory pass, all hits.
    let mut c = LruSet::new(8, 8);
    for e in 0u16..8 {
        assert!(matches!(c.access(e), Lookup::Miss { .. }));
    }
    for _round in 0..10 {
        for e in 0u16..8 {
            assert!(matches!(c.access(e), Lookup::Hit { .. }), "expert {e}");
        }
    }
}

#[test]
fn out_of_range_expert_does_not_panic() {
    // Reachable from a corrupt tape; must degrade, not crash.
    let mut c = LruSet::new(4, 8);
    c.access(3);
    let _ = c.access(9999);
}

#[test]
fn list_stays_consistent_under_random_access() {
    // Fuzz the linked list: after every op, MRU order must contain exactly
    // the resident set, with no duplicates and no cycles.
    let mut c = LruSet::new(8, 32);
    let mut state = 12345u64;
    for _ in 0..5000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let e = ((state >> 33) % 32) as u16;
        c.access(e);

        let order: Vec<u16> = c.iter_mru().collect();
        assert_eq!(order.len(), c.len() as usize, "MRU length mismatch");
        let mut uniq = order.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), order.len(), "duplicate in MRU list: {order:?}");
        for &x in &order {
            assert!(c.contains(x));
        }
    }
}

// ---------------- cache + io ----------------

/// Build a file where expert (layer,e) is `len` bytes all equal to a known
/// byte, so a read landing in the wrong slot is detectable.
fn make_artifact(path: &str, n_layers: usize, n_experts: usize, len: usize) -> Vec<ExpertLocation> {
    let mut f = std::fs::File::create(path).unwrap();
    let mut locs = Vec::with_capacity(n_layers * n_experts);
    let mut off = 0u64;
    for l in 0..n_layers {
        for e in 0..n_experts {
            let tag = ((l * n_experts + e) % 251 + 1) as u8;
            f.write_all(&vec![tag; len]).unwrap();
            locs.push(ExpertLocation {
                offset: off,
                len: len as u32,
            });
            off += len as u64;
        }
    }
    f.sync_all().unwrap();
    locs
}

fn tag_for(l: usize, e: usize, n_experts: usize) -> u8 {
    ((l * n_experts + e) % 251 + 1) as u8
}

#[test]
fn reads_land_in_the_right_slot() {
    let path = "/tmp/zeru_cache_test_a.bin";
    let (nl, ne, len) = (4usize, 16usize, 8192usize);
    let locs = make_artifact(path, nl, ne, len);

    let mut c = ExpertCache::open(path, nl, ne, 8, len, locs, 4).unwrap();
    let mut slots = Vec::new();

    for layer in 0..nl {
        let experts: Vec<u16> = vec![1, 5, 9, 13];
        c.request(layer, &experts, &mut slots);
        c.wait();
        for (i, &s) in slots.iter().enumerate() {
            // SAFETY: slot came from request() and wait() has returned.
            let bytes = unsafe { c.slot_bytes(layer, s) };
            let want = tag_for(layer, experts[i] as usize, ne);
            assert_eq!(bytes[0], want, "layer {layer} expert {}", experts[i]);
            assert_eq!(bytes[len - 1], want, "tail byte wrong");
        }
    }
    std::fs::remove_file(path).ok();
}

#[test]
fn hits_avoid_io() {
    let path = "/tmp/zeru_cache_test_b.bin";
    let (nl, ne, len) = (2usize, 8usize, 4096usize);
    let locs = make_artifact(path, nl, ne, len);

    let mut c = ExpertCache::open(path, nl, ne, 8, len, locs, 2).unwrap();
    let mut slots = Vec::new();

    c.request(0, &[1, 2, 3], &mut slots);
    c.wait();
    let (reads_after_first, _, _, _) = c.pool.as_ref().unwrap().stats.snapshot();
    assert_eq!(reads_after_first, 3);

    // Same experts again: all hits, no new reads.
    for _ in 0..10 {
        c.request(0, &[1, 2, 3], &mut slots);
        c.wait();
    }
    let (reads_after_repeat, _, _, _) = c.pool.as_ref().unwrap().stats.snapshot();
    assert_eq!(reads_after_repeat, 3, "hits triggered I/O");
    assert!(c.stats.hit_rate() > 0.8);
    std::fs::remove_file(path).ok();
}

#[test]
fn eviction_then_reload_gives_correct_bytes() {
    // The dangerous path: a slot is reused for a different expert. If the
    // read is skipped or lands late, we would serve stale bytes.
    let path = "/tmp/zeru_cache_test_c.bin";
    let (nl, ne, len) = (1usize, 32usize, 16384usize);
    let locs = make_artifact(path, nl, ne, len);

    let mut c = ExpertCache::open(path, nl, ne, 4, len, locs, 4).unwrap();
    let mut slots = Vec::new();

    for round in 0..20 {
        // Cycle through more experts than fit, forcing constant eviction.
        let experts: Vec<u16> = (0..4).map(|i| ((round * 4 + i) % ne) as u16).collect();
        c.request(0, &experts, &mut slots);
        c.wait();
        for (i, &s) in slots.iter().enumerate() {
            // SAFETY: slot from request(), wait() returned.
            let bytes = unsafe { c.slot_bytes(0, s) };
            let want = tag_for(0, experts[i] as usize, ne);
            assert_eq!(
                bytes[0], want,
                "round {round}: stale bytes for expert {}",
                experts[i]
            );
            assert_eq!(bytes[len / 2], want);
        }
    }
    std::fs::remove_file(path).ok();
}

#[test]
fn parallel_reads_all_complete() {
    let path = "/tmp/zeru_cache_test_d.bin";
    let (nl, ne, len) = (8usize, 64usize, 65536usize);
    let locs = make_artifact(path, nl, ne, len);

    let mut c = ExpertCache::open(path, nl, ne, 16, len, locs, 8).unwrap();
    let mut slots = Vec::new();

    // Issue many reads across layers before waiting once.
    let mut expected = 0u64;
    for layer in 0..nl {
        let experts: Vec<u16> = (0..16).map(|i| (i * 3 % ne) as u16).collect();
        c.request(layer, &experts, &mut slots);
        expected += slots.len() as u64;
    }
    c.wait();

    let (reads, bytes, short, errs) = c.pool.as_ref().unwrap().stats.snapshot();
    assert_eq!(errs, 0, "pread errors");
    assert_eq!(short, 0, "short reads");
    assert_eq!(reads, expected, "lost reads");
    assert_eq!(bytes, expected * len as u64, "byte count mismatch");
    std::fs::remove_file(path).ok();
}

#[test]
fn rejects_bad_configuration() {
    let path = "/tmp/zeru_cache_test_e.bin";
    let locs = make_artifact(path, 2, 8, 1024);
    assert!(
        ExpertCache::open(path, 2, 8, 0, 1024, locs.clone(), 2).is_err(),
        "zero slots must be rejected"
    );
    assert!(
        ExpertCache::open(path, 2, 8, 99, 1024, locs.clone(), 2).is_err(),
        "slots > experts must be rejected"
    );
    assert!(
        ExpertCache::open(path, 2, 9, 4, 1024, locs, 2).is_err(),
        "location count mismatch must be rejected"
    );
    std::fs::remove_file(path).ok();
}

#[test]
fn arena_size_is_what_we_promised() {
    let path = "/tmp/zeru_cache_test_f.bin";
    let (nl, ne, len) = (16usize, 64usize, 3_145_728usize); // OLMoE expert size
    let locs = make_artifact(path, nl, ne, 4096); // small file, big slots
    let c = ExpertCache::open(path, nl, ne, 32, len, locs, 2).unwrap();
    // 16 layers * 32 slots * 3.15 MB = 1.61 GB, matching the simulator.
    let gb = c.arena_bytes() as f64 / 1e9;
    assert!(
        (gb - 1.61).abs() < 0.01,
        "arena is {gb:.2} GB, expected 1.61"
    );
    std::fs::remove_file(path).ok();
}

#[test]
fn prefetch_issues_reads_for_absent_experts() {
    let path = "/tmp/zeru_cache_test_pf.bin";
    let (nl, ne, len) = (2usize, 16usize, 4096usize);
    let locs = make_artifact(path, nl, ne, len);
    let mut c = ExpertCache::open(path, nl, ne, 8, len, locs, 2).unwrap();

    let before = c
        .stats
        .speculative
        .load(std::sync::atomic::Ordering::Relaxed);
    let already = c.prefetch(0, &[1, 2, 3, 4]);
    c.wait();
    let after = c
        .stats
        .speculative
        .load(std::sync::atomic::Ordering::Relaxed);

    assert_eq!(already, 0, "nothing should be resident yet");
    assert_eq!(
        after - before,
        4,
        "prefetch issued {} reads, expected 4",
        after - before
    );

    // Second prefetch of the same set: all resident, no new reads.
    let already2 = c.prefetch(0, &[1, 2, 3, 4]);
    let after2 = c
        .stats
        .speculative
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(already2, 4);
    assert_eq!(after2, after, "re-prefetch should issue no reads");
    std::fs::remove_file(path).ok();
}
