//! Metal backend tests.
//!
//! Several loops index parallel arrays by position (GPU output against a
//! CPU reference, expert ids against their slots), so the index is the
//! point rather than an accident.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

//! Does the hand-written Objective-C bridge actually work?
//!
//! These run real kernels on the real GPU. A bridge bug here would show up
//! as wrong numbers or a crash, not a compile error, so the tests check
//! computed values rather than just "it didn't explode".

use crate::*;

const ADD_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vec_add(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* out     [[buffer(2)]],
                    constant uint& n      [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = a[i] + b[i];
}

kernel void scale(device float* x    [[buffer(0)]],
                  constant float& k  [[buffer(1)]],
                  constant uint& n   [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = x[i] * k;
}
"#;

#[test]
fn device_opens_and_reports_sane_limits() {
    let d = Device::new().expect("no Metal device");
    assert!(!d.name().is_empty());
    assert!(
        d.has_unified_memory(),
        "expected unified memory on Apple Silicon"
    );
    let max = d.max_buffer_len();
    assert!(max > (1 << 30), "max buffer suspiciously small: {max}");
    // The constraint that forced multi-arena planning: the per-buffer cap is
    // BELOW total RAM on M-series.
    assert!(max < 64u64 << 30, "max buffer suspiciously large: {max}");
}

#[test]
fn compile_rejects_bad_source() {
    let d = Device::new().unwrap();
    let err = d.compile("kernel void broken( { }").unwrap_err();
    assert!(!err.is_empty(), "compile error should carry a message");
}

#[test]
fn missing_kernel_name_is_an_error() {
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    assert!(d.pipeline(&lib, "no_such_kernel").is_err());
}

#[test]
fn pipeline_reports_simd_width_32() {
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    let p = d.pipeline(&lib, "vec_add").unwrap();
    // 32 on Apple Silicon, same as an NVIDIA warp. Tiling choices that
    // assume this should port to the CUDA backend.
    assert_eq!(p.thread_execution_width(), 32);
    assert!(p.max_threads_per_group() >= 256);
}

#[test]
fn vector_add_produces_correct_values() {
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    let pipe = d.pipeline(&lib, "vec_add").unwrap();

    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();

    let ba = d.buffer_from(&a, Storage::Shared).unwrap();
    let bb = d.buffer_from(&b, Storage::Shared).unwrap();
    let bo = d.new_buffer(n * 4, Storage::Shared).unwrap();

    let cb = d.command_buffer();
    let enc = cb.encoder();
    enc.set_pipeline(&pipe);
    enc.set_buffer(0, &ba);
    enc.set_buffer(1, &bb);
    enc.set_buffer(2, &bo);
    enc.set_bytes(3, &(n as u32));
    let tg = 256;
    enc.dispatch((n / tg, 1, 1), (tg, 1, 1));
    enc.end();
    cb.commit_and_wait();

    // SAFETY: Shared buffer, GPU work complete, f32 values written.
    let out: &[f32] = unsafe { bo.as_slice() };
    for i in 0..n {
        assert_eq!(out[i], (i * 3) as f32, "mismatch at {i}");
    }
}

#[test]
fn set_bytes_passes_scalars_correctly() {
    // If set_bytes had the wrong signature, `k` would be garbage and this
    // would produce nonsense rather than crashing.
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    let pipe = d.pipeline(&lib, "scale").unwrap();

    let n = 1024usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let bx = d.buffer_from(&x, Storage::Shared).unwrap();

    let cb = d.command_buffer();
    let enc = cb.encoder();
    enc.set_pipeline(&pipe);
    enc.set_buffer(0, &bx);
    enc.set_bytes(1, &2.5f32);
    enc.set_bytes(2, &(n as u32));
    enc.dispatch((n / 128, 1, 1), (128, 1, 1));
    enc.end();
    cb.commit_and_wait();

    // SAFETY: as above.
    let out: &[f32] = unsafe { bx.as_slice() };
    for i in 0..n {
        assert_eq!(out[i], i as f32 * 2.5, "scale wrong at {i}");
    }
}

#[test]
fn oversized_buffer_is_rejected_not_crashed() {
    let d = Device::new().unwrap();
    let too_big = d.max_buffer_len() as usize + 1;
    assert!(d.new_buffer(too_big, Storage::Shared).is_err());
    assert!(d.new_buffer(0, Storage::Shared).is_err());
}

#[test]
fn repeated_dispatch_does_not_leak_or_corrupt() {
    // Catches retain/release mistakes in the bridge: a missing release
    // leaks, an extra one crashes or corrupts on a later iteration.
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    let pipe = d.pipeline(&lib, "scale").unwrap();

    let n = 256usize;
    let bx = d.buffer_from(&vec![1.0f32; n], Storage::Shared).unwrap();

    for round in 0..200 {
        let cb = d.command_buffer();
        let enc = cb.encoder();
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &bx);
        enc.set_bytes(1, &1.0f32); // identity, so values must stay 1.0
        enc.set_bytes(2, &(n as u32));
        enc.dispatch((1, 1, 1), (n, 1, 1));
        enc.end();
        cb.commit_and_wait();

        // SAFETY: Shared buffer, work complete.
        let out: &[f32] = unsafe { bx.as_slice() };
        assert_eq!(out[0], 1.0, "corrupted at round {round}");
        assert_eq!(out[n - 1], 1.0, "corrupted at round {round}");
    }
}

// ---------------- paged attention ----------------

use crate::attention::*;

/// CPU reference. Deliberately the naive formulation -- materialise all
/// scores, softmax, weighted sum -- so it shares no code or structure with
/// the kernel's online-softmax version. If both agree, the online algebra
/// is right.
fn cpu_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    head: usize,
    len: usize,
    p: &AttnParams,
    block_table: &[u32],
) -> Vec<f32> {
    let hd = p.head_dim as usize;
    let group = (p.n_heads / p.n_kv_heads) as usize;
    let kv_head = head / group;
    let qoff = (seq * p.n_heads as usize + head) * hd;

    let mut scores = Vec::with_capacity(len);
    for pos in 0..len {
        let page = block_table[seq * p.max_pages as usize + pos / p.page_size as usize] as usize;
        let slot = pos % p.page_size as usize;
        let base = ((page * p.page_size as usize + slot) * p.n_kv_heads as usize + kv_head) * hd;
        let dot: f32 = (0..hd).map(|d| q[qoff + d] * k[base + d]).sum();
        scores.push(dot * p.scale);
    }
    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
    let sum: f32 = exps.iter().sum();

    let mut out = vec![0.0f32; hd];
    for pos in 0..len {
        let page = block_table[seq * p.max_pages as usize + pos / p.page_size as usize] as usize;
        let slot = pos % p.page_size as usize;
        let base = ((page * p.page_size as usize + slot) * p.n_kv_heads as usize + kv_head) * hd;
        let w = exps[pos] / sum;
        for d in 0..hd {
            out[d] += w * v[base + d];
        }
    }
    out
}

fn f32_to_f16_bits(x: f32) -> u16 {
    // Round-to-nearest-even f32 -> f16. Written out rather than pulled from
    // a crate, and exercised by every attention test below.
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        // Subnormal: fixed step of 2^-24, no implicit leading 1.
        let scaled = x.abs() * 16_777_216.0;
        let m = scaled.round() as u32;
        if m == 0 {
            return sign;
        }
        if m > 0x3FF {
            return sign | (1 << 10);
        }
        return sign | m as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to infinity
    }
    let mut m = (mant >> 13) as u16;
    // Round to nearest even.
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp as u16) << 10) | m
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: mant * 2^-24, no implicit leading 1.
        let v = mant as f32 * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

struct AttnCase {
    params: AttnParams,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    block_table: Vec<u32>,
    seq_lens: Vec<u32>,
}

fn build_case(
    n_seqs: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    page_size: u32,
    lens: &[u32],
    shuffle_pages: bool,
) -> AttnCase {
    let max_pages = lens
        .iter()
        .map(|&l| l.div_ceil(page_size))
        .max()
        .unwrap()
        .max(1);
    let params = AttnParams::new(n_seqs, n_heads, n_kv_heads, head_dim, page_size, max_pages)
        .expect("valid params");

    // Allocate distinct physical pages per sequence, optionally interleaved
    // so the block table is NOT the identity -- that is the whole point of
    // paging, and an indexing bug would pass with identity mapping.
    let mut block_table = vec![0u32; (n_seqs * max_pages) as usize];
    let mut next = 0u32;
    let mut assign: Vec<(usize, usize)> = Vec::new();
    for s in 0..n_seqs as usize {
        let np = lens[s].div_ceil(page_size);
        for lp in 0..np as usize {
            assign.push((s, lp));
        }
    }
    if shuffle_pages {
        // Deterministic interleave: reverse order.
        assign.reverse();
    }
    for (s, lp) in assign {
        block_table[s * max_pages as usize + lp] = next;
        next += 1;
    }
    let n_pages = next.max(1) as usize;

    let hd = head_dim as usize;
    let mut rng = 0x12345678u64;
    let mut rnd = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0
    };

    let q: Vec<f32> = (0..n_seqs as usize * n_heads as usize * hd)
        .map(|_| rnd())
        .collect();
    let kv_elems = n_pages * page_size as usize * n_kv_heads as usize * hd;
    let k: Vec<f32> = (0..kv_elems).map(|_| rnd()).collect();
    let v: Vec<f32> = (0..kv_elems).map(|_| rnd()).collect();

    AttnCase {
        params,
        q,
        k,
        v,
        block_table,
        seq_lens: lens.to_vec(),
    }
}

fn run_attention(d: &Device, pipe: &Pipeline, c: &AttnCase, threads: usize) -> Vec<f32> {
    let p = c.params;
    let hd = p.head_dim as usize;

    let qh: Vec<u16> = c.q.iter().map(|&x| f32_to_f16_bits(x)).collect();
    let kh: Vec<u16> = c.k.iter().map(|&x| f32_to_f16_bits(x)).collect();
    let vh: Vec<u16> = c.v.iter().map(|&x| f32_to_f16_bits(x)).collect();

    let bq = d.buffer_from(&qh, Storage::Shared).unwrap();
    let bk = d.buffer_from(&kh, Storage::Shared).unwrap();
    let bv = d.buffer_from(&vh, Storage::Shared).unwrap();
    let bt = d.buffer_from(&c.block_table, Storage::Shared).unwrap();
    let bl = d.buffer_from(&c.seq_lens, Storage::Shared).unwrap();
    let out_elems = p.n_seqs as usize * p.n_heads as usize * hd;
    let bo = d.new_buffer(out_elems * 2, Storage::Shared).unwrap();

    let cb = d.command_buffer();
    let enc = cb.encoder();
    enc.set_pipeline(pipe);
    enc.set_buffer(0, &bq);
    enc.set_buffer(1, &bk);
    enc.set_buffer(2, &bv);
    enc.set_buffer(3, &bt);
    enc.set_buffer(4, &bl);
    enc.set_buffer(5, &bo);
    enc.set_bytes(6, &p);
    enc.dispatch((p.n_seqs as usize, p.n_heads as usize, 1), (threads, 1, 1));
    enc.end();
    cb.commit_and_wait();

    // SAFETY: Shared buffer, GPU work complete, half values written.
    let raw: &[u16] = unsafe { bo.as_slice() };
    raw.iter().map(|&h| f16_bits_to_f32(h)).collect()
}

fn check_against_cpu(c: &AttnCase, gpu: &[f32], tol: f32) {
    let p = c.params;
    let hd = p.head_dim as usize;
    for s in 0..p.n_seqs as usize {
        for h in 0..p.n_heads as usize {
            let want = cpu_attention(
                &c.q,
                &c.k,
                &c.v,
                s,
                h,
                c.seq_lens[s] as usize,
                &p,
                &c.block_table,
            );
            let off = (s * p.n_heads as usize + h) * hd;
            for d in 0..hd {
                let got = gpu[off + d];
                assert!(
                    (got - want[d]).abs() < tol,
                    "seq {s} head {h} dim {d}: gpu {got:.5} vs cpu {:.5}",
                    want[d]
                );
            }
        }
    }
}

#[test]
fn attention_params_validate() {
    assert!(
        AttnParams::new(1, 32, 5, 128, 16, 8).is_err(),
        "32 % 5 != 0"
    );
    assert!(AttnParams::new(1, 32, 4, 0, 16, 8).is_err(), "head_dim 0");
    // 256 is Gemma 2's head_dim and the largest the kernels' fixed-size
    // accumulators hold; anything past MAX_HEAD_DIM must be refused
    // rather than silently writing past the end of a stack array.
    assert!(
        AttnParams::new(1, 32, 4, crate::attention::MAX_HEAD_DIM, 16, 8).is_ok(),
        "head_dim == MAX_HEAD_DIM is Gemma 2 and must be accepted"
    );
    assert!(
        AttnParams::new(1, 32, 4, crate::attention::MAX_HEAD_DIM + 4, 16, 8).is_err(),
        "head_dim past MAX_HEAD_DIM"
    );
    assert!(AttnParams::new(1, 32, 4, 128, 0, 8).is_err(), "page_size 0");
    let p = AttnParams::new(1, 32, 4, 128, 16, 8).unwrap();
    assert!((p.scale - 1.0 / 128f32.sqrt()).abs() < 1e-6);
}

#[test]
fn attention_kernel_compiles() {
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).expect("kernel must compile");
    let p = d.pipeline(&lib, "paged_attention").expect("pipeline");
    assert!(p.max_threads_per_group() >= 32);
}

#[test]
fn attention_matches_cpu_single_head() {
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    let c = build_case(1, 1, 1, 64, 16, &[40], false);
    let gpu = run_attention(&d, &pipe, &c, 32);
    check_against_cpu(&c, &gpu, 2e-2);
}

#[test]
fn attention_matches_cpu_with_gqa() {
    // The Qwen3-30B ratio: 32 query heads over 4 KV heads.
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    let c = build_case(2, 8, 2, 64, 16, &[33, 50], false);
    let gpu = run_attention(&d, &pipe, &c, 64);
    check_against_cpu(&c, &gpu, 2e-2);
}

#[test]
fn attention_handles_noncontiguous_pages() {
    // The point of paging: physical pages are NOT in logical order. An
    // indexing bug would still pass with an identity block table.
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    let c = build_case(3, 4, 2, 64, 8, &[20, 35, 8], true);
    let gpu = run_attention(&d, &pipe, &c, 32);
    check_against_cpu(&c, &gpu, 2e-2);
}

#[test]
fn attention_handles_partial_last_page() {
    // seq_len not a multiple of page_size: reading past the end would pull
    // in garbage from the next sequence's page.
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    for len in [1u32, 7, 15, 17, 31] {
        let c = build_case(1, 2, 1, 64, 16, &[len], false);
        let gpu = run_attention(&d, &pipe, &c, 32);
        check_against_cpu(&c, &gpu, 2e-2);
    }
}

#[test]
fn attention_is_stable_across_threadgroup_sizes() {
    // The online-softmax reduction must give the same answer regardless of
    // how positions are split across threads. Differences here mean the
    // merge algebra is wrong.
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    let c = build_case(1, 2, 1, 64, 16, &[100], false);
    let base = run_attention(&d, &pipe, &c, 32);
    for threads in [64usize, 128, 256] {
        let other = run_attention(&d, &pipe, &c, threads);
        for (i, (a, b)) in base.iter().zip(other.iter()).enumerate() {
            assert!(
                (a - b).abs() < 2e-2,
                "threads={threads} differs at {i}: {a:.5} vs {b:.5}"
            );
        }
    }
}

#[test]
fn attention_handles_long_sequence() {
    // Online softmax must not need [seq_len] scratch. 2048 positions over
    // 16-entry pages = 128 pages for one sequence.
    let d = Device::new().unwrap();
    let lib = d.compile(PAGED_ATTENTION_SRC).unwrap();
    let pipe = d.pipeline(&lib, "paged_attention").unwrap();

    let c = build_case(1, 2, 1, 64, 16, &[2048], false);
    let gpu = run_attention(&d, &pipe, &c, 256);
    check_against_cpu(&c, &gpu, 3e-2);
}

#[test]
fn f16_roundtrip_is_sane() {
    // The conversion helpers are load-bearing for every test above.
    // Normal-range values: zero, exact powers of two, values needing
    // rounding, and f16's maximum.
    for &x in &[
        0.0f32, 1.0, -1.0, 0.5, -0.25, 3.3751, -2.6667, 1e-3, 65504.0,
    ] {
        let back = f16_bits_to_f32(f32_to_f16_bits(x));
        let tol = (x.abs() * 1e-3).max(1e-6);
        assert!((back - x).abs() <= tol, "roundtrip {x} -> {back}");
    }

    // Subnormals, checked separately because they genuinely lose relative
    // precision: below 2^-14 (~6.104e-5) f16 has no implicit leading 1, so
    // the step size is a fixed 2^-24 rather than a fraction of the value.
    //
    // These are not an edge case to avoid. Real checkpoint weights are full
    // of them, and mishandling them was the bug that made the embedding
    // read 340,000x too large (see BENCH.md).
    for i in 1u16..=64 {
        let v = f16_bits_to_f32(i);
        let back = f16_bits_to_f32(f32_to_f16_bits(v));
        assert_eq!(
            back.to_bits(),
            v.to_bits(),
            "subnormal bits {i} did not round-trip: {v:e} -> {back:e}"
        );
    }
    // The exact value of the smallest subnormal.
    assert_eq!(f16_bits_to_f32(1), 2.0f32.powi(-24));
}

// ---------------- Q4 matmul ----------------

use crate::matmul::*;

#[test]
fn q4_params_validate() {
    assert!(Q4Params::new(0, 128, 64).is_err());
    assert!(Q4Params::new(128, 0, 64).is_err());
    assert!(Q4Params::new(128, 128, 0).is_err());
    assert!(
        Q4Params::new(128, 128, 7).is_err(),
        "group must be multiple of 8"
    );
    assert!(Q4Params::new(128, 100, 64).is_err(), "n_cols % group != 0");
    let p = Q4Params::new(768, 2048, 64).unwrap();
    assert_eq!(p.weight_bytes(), 768 * 2048 / 2);
    assert_eq!(p.scale_count(), 768 * 32);
}

#[test]
fn q4_quantize_dequantize_roundtrip() {
    // Error must stay within what 4 bits can represent: 16 levels over
    // [-max, max] means worst case ~ max/14.
    let (rows, cols, group) = (4usize, 128usize, 64usize);
    let mut rng = 0x1234_5678u64;
    let w: Vec<f32> = (0..rows * cols)
        .map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
        })
        .collect();

    let (packed, scales) = quantize_q4(&w, rows, cols, group);
    assert_eq!(packed.len(), rows * cols / 2);
    assert_eq!(scales.len(), rows * cols / group);

    let back = dequantize_q4(&packed, &scales, rows, cols, group);
    for g in 0..(rows * cols / group) {
        let base = g * group;
        let amax = w[base..base + group]
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        let tol = amax / 13.0;
        for i in 0..group {
            let e = (back[base + i] - w[base + i]).abs();
            assert!(e <= tol, "group {g} idx {i}: err {e:.5} > tol {tol:.5}");
        }
    }
}

#[test]
fn q4_packing_is_little_nibble_first() {
    // Pin the packing convention: index 0 in the low nibble, index 1 in the
    // high nibble. The kernel's unpack depends on this exactly.
    // max|w| = 7.0 -> scale = 1.0, so the mapping is exact and the nibble
    // positions are unambiguous.
    let w = vec![7.0f32, -7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (packed, scales) = quantize_q4(&w, 1, 8, 8);
    let s = f16_to_f32(scales[0]);
    assert!(
        (s - 1.0).abs() < 0.01,
        "scale should be max/7 = 1.0, got {s}"
    );
    // 7.0/1.0 + 8 = 15 (low nibble), -7.0/1.0 + 8 = 1 (high nibble)
    assert_eq!(packed[0] & 0x0F, 15, "index 0 must be the low nibble");
    assert_eq!(packed[0] >> 4, 1, "index 1 must be the high nibble");
    // Index 2 lands in the next byte's low nibble: 0.0 -> 8.
    assert_eq!(packed[1] & 0x0F, 8, "zero encodes as the bias value 8");
}

#[test]
fn q4_symmetric_range_is_asymmetric_by_design() {
    // scale = max|w| / 7 means the nibble range [0,15] maps to [-8,+7]*scale,
    // but only [-7,+7] is reachable from real data. A weight at exactly
    // -max quantises to -7, not -8, losing one level.
    //
    // This matches llama.cpp Q4_0 and MLX 4-bit, so checkpoints import
    // directly. Recording it because it is a real (small) accuracy cost
    // that an asymmetric scheme with a zero-point would avoid.
    let w = vec![-4.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (packed, scales) = quantize_q4(&w, 1, 8, 8);
    let back = dequantize_q4(&packed, &scales, 1, 8, 8);
    assert!((back[0] - (-4.0)).abs() < 0.3, "got {}", back[0]);
    assert!((back[1] - 4.0).abs() < 0.3, "got {}", back[1]);
    // The -8 level exists in the encoding but no input maps to it.
    assert!(packed[0] & 0x0F > 0, "never exactly 0 from symmetric data");
}

fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
        .collect()
}

fn run_q4(
    d: &Device,
    pipe: &Pipeline,
    p: Q4Params,
    packed: &[u8],
    scales: &[u16],
    x: &[f32],
    threads: usize,
) -> Vec<f32> {
    let xh: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();
    let bw = d.buffer_from(packed, Storage::Shared).unwrap();
    let bs = d.buffer_from(scales, Storage::Shared).unwrap();
    let bx = d.buffer_from(&xh, Storage::Shared).unwrap();
    let bo = d
        .new_buffer(p.n_rows as usize * 4, Storage::Shared)
        .unwrap();

    let cb = d.command_buffer();
    let e = cb.encoder();
    e.set_pipeline(pipe);
    e.set_buffer(0, &bw);
    e.set_buffer(1, &bs);
    e.set_buffer(2, &bx);
    e.set_buffer(3, &bo);
    e.set_bytes(4, &p);
    e.dispatch((p.n_rows as usize, 1, 1), (threads, 1, 1));
    e.end();
    cb.commit_and_wait();

    // SAFETY: Shared buffer, GPU work complete, f32 written.
    unsafe { bo.as_slice::<f32>() }.to_vec()
}

#[test]
fn q4_matvec_matches_cpu() {
    let d = Device::new().unwrap();
    let lib = d.compile(Q4_MATMUL_SRC).expect("Q4 kernel must compile");
    let pipe = d.pipeline(&lib, "q4_matvec").unwrap();

    let (rows, cols, group) = (64usize, 256usize, 64usize);
    let mut rng = 0xDEAD_BEEFu64;
    let mut rnd = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();

    let (packed, scales) = quantize_q4(&w, rows, cols, group);
    // Compare against the DEQUANTISED weights, not the originals: the
    // kernel cannot beat its own quantisation error, and mixing the two
    // would hide a real kernel bug behind quantisation noise.
    let wq = dequantize_q4(&packed, &scales, rows, cols, group);
    let want = cpu_matvec(&wq, &x, rows, cols);

    let p = Q4Params::new(rows as u32, cols as u32, group as u32).unwrap();
    let got = run_q4(&d, &pipe, p, &packed, &scales, &x, 64);

    for r in 0..rows {
        let tol = want[r].abs() * 1e-2 + 1e-2;
        assert!(
            (got[r] - want[r]).abs() < tol,
            "row {r}: gpu {:.5} vs cpu {:.5}",
            got[r],
            want[r]
        );
    }
}

#[test]
fn q4_matvec_qwen_expert_shape() {
    // The real shape: ffn 768 x hidden 2048.
    let d = Device::new().unwrap();
    let lib = d.compile(Q4_MATMUL_SRC).unwrap();
    let pipe = d.pipeline(&lib, "q4_matvec").unwrap();

    let (rows, cols, group) = (768usize, 2048usize, 64usize);
    let mut rng = 0xC0FFEEu64;
    let mut rnd = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.2
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();

    let (packed, scales) = quantize_q4(&w, rows, cols, group);
    let wq = dequantize_q4(&packed, &scales, rows, cols, group);
    let want = cpu_matvec(&wq, &x, rows, cols);

    let p = Q4Params::new(rows as u32, cols as u32, group as u32).unwrap();
    let got = run_q4(&d, &pipe, p, &packed, &scales, &x, 64);

    let mut worst = 0.0f32;
    for r in 0..rows {
        worst = worst.max((got[r] - want[r]).abs() / want[r].abs().max(1e-3));
    }
    assert!(worst < 0.05, "worst relative error {worst:.4}");
}

#[test]
fn q4_matvec_stable_across_threadgroup_sizes() {
    // The simd_sum + threadgroup reduction must be order-independent.
    let d = Device::new().unwrap();
    let lib = d.compile(Q4_MATMUL_SRC).unwrap();
    let pipe = d.pipeline(&lib, "q4_matvec").unwrap();

    let (rows, cols, group) = (32usize, 512usize, 64usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 6.0).collect();
    let (packed, scales) = quantize_q4(&w, rows, cols, group);
    let p = Q4Params::new(rows as u32, cols as u32, group as u32).unwrap();

    let base = run_q4(&d, &pipe, p, &packed, &scales, &x, 32);
    for t in [64usize, 128, 256] {
        let other = run_q4(&d, &pipe, p, &packed, &scales, &x, t);
        for r in 0..rows {
            let tol = base[r].abs() * 1e-3 + 1e-3;
            assert!(
                (base[r] - other[r]).abs() < tol,
                "threads={t} row {r}: {:.5} vs {:.5}",
                base[r],
                other[r]
            );
        }
    }
}

#[test]
fn q4_handles_zero_weights() {
    // All-zero group: scale would be 0/7 = 0, which must not divide by zero
    // or produce NaN.
    let d = Device::new().unwrap();
    let lib = d.compile(Q4_MATMUL_SRC).unwrap();
    let pipe = d.pipeline(&lib, "q4_matvec").unwrap();

    let (rows, cols, group) = (8usize, 64usize, 64usize);
    let w = vec![0.0f32; rows * cols];
    let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.01).collect();
    let (packed, scales) = quantize_q4(&w, rows, cols, group);
    let p = Q4Params::new(rows as u32, cols as u32, group as u32).unwrap();
    let got = run_q4(&d, &pipe, p, &packed, &scales, &x, 64);
    for r in 0..rows {
        assert!(got[r].is_finite(), "row {r} is {}", got[r]);
        assert!(
            got[r].abs() < 1e-3,
            "zero weights should give ~0, got {}",
            got[r]
        );
    }
}

// ---------------- safetensors ----------------

use crate::safetensors::*;

#[test]
fn safetensors_reads_real_checkpoint() {
    let path = "/Users/a/Projects/aries/trace-capture/model-olmoe/model.safetensors";
    let Ok(st) = SafeTensors::open(path) else {
        eprintln!("skipping: checkpoint not present");
        return;
    };
    assert!(st.len() > 9000, "expected ~9527 tensors, got {}", st.len());

    // Shapes must match what the Python inspection reported.
    let w = st
        .info("model.layers.0.mlp.experts.0.gate_proj.weight")
        .expect("gate weight");
    assert_eq!(w.dtype, Dtype::U32);
    assert_eq!(w.shape, vec![1024, 256]);

    let s = st
        .info("model.layers.0.mlp.experts.0.gate_proj.scales")
        .expect("scales");
    assert_eq!(s.dtype, Dtype::F16);
    assert_eq!(s.shape, vec![1024, 32]);

    let n = st
        .info("model.layers.0.input_layernorm.weight")
        .expect("norm");
    assert_eq!(n.shape, vec![2048]);

    // And the data must actually load.
    let words: Vec<u32> = st
        .typed("model.layers.0.mlp.experts.0.gate_proj.weight", Dtype::U32)
        .unwrap();
    assert_eq!(words.len(), 1024 * 256);
}

#[test]
fn safetensors_rejects_dtype_mismatch() {
    let path = "/Users/a/Projects/aries/trace-capture/model-olmoe/model.safetensors";
    let Ok(st) = SafeTensors::open(path) else {
        return;
    };
    // The weight is U32; asking for F16 must fail rather than reinterpret.
    assert!(st
        .typed::<u16>("model.layers.0.mlp.experts.0.gate_proj.weight", Dtype::F16)
        .is_err());
}

#[test]
fn safetensors_rejects_missing_tensor() {
    let path = "/Users/a/Projects/aries/trace-capture/model-olmoe/model.safetensors";
    let Ok(st) = SafeTensors::open(path) else {
        return;
    };
    assert!(st.bytes("no.such.tensor").is_err());
}

#[test]
fn no_copy_buffer_shares_memory_with_cpu() {
    // The bridge from the expert cache to the kernels. If this does not
    // genuinely share memory, every expert would need a copy per token and
    // the cache would be pointless.
    let d = Device::new().unwrap();
    let lib = d.compile(ADD_SRC).unwrap();
    let pipe = d.pipeline(&lib, "scale").unwrap();

    let n = 1024usize;
    let bytes = n * 4;
    let layout = std::alloc::Layout::from_size_align(bytes.max(16384), 16384).unwrap();
    // SAFETY: non-zero size, valid alignment.
    let mem = unsafe { std::alloc::alloc(layout) };
    assert!(!mem.is_null());

    // Write from the CPU.
    // SAFETY: mem has room for n f32 values.
    unsafe {
        let p = mem as *mut f32;
        for i in 0..n {
            *p.add(i) = i as f32;
        }
    }

    // SAFETY: mem is 16 KB aligned, valid for `bytes`, and outlives buf.
    let buf = unsafe { d.buffer_no_copy(mem as *mut core::ffi::c_void, bytes) }.unwrap();

    let cb = d.command_buffer();
    let e = cb.encoder();
    e.set_pipeline(&pipe);
    e.set_buffer(0, &buf);
    e.set_bytes(1, &3.0f32);
    e.set_bytes(2, &(n as u32));
    e.dispatch((n / 128, 1, 1), (128, 1, 1));
    e.end();
    cb.commit_and_wait();

    // Read back through the ORIGINAL CPU pointer, not the Metal buffer:
    // proves they are the same memory.
    // SAFETY: GPU work complete, mem still valid.
    unsafe {
        let p = mem as *const f32;
        for i in 0..n {
            assert_eq!(
                *p.add(i),
                i as f32 * 3.0,
                "GPU write not visible at CPU pointer, index {i}"
            );
        }
    }

    drop(buf);
    // SAFETY: buf dropped, GPU done, same layout as the allocation.
    unsafe { std::alloc::dealloc(mem, layout) };
}

#[test]
fn no_copy_rejects_misaligned_pointer() {
    let d = Device::new().unwrap();
    let layout = std::alloc::Layout::from_size_align(32768, 16384).unwrap();
    // SAFETY: valid layout.
    let mem = unsafe { std::alloc::alloc(layout) };
    // Offset by 8 bytes: no longer page aligned.
    // SAFETY: mem+8 is within the allocation.
    let off = unsafe { mem.add(8) };
    // SAFETY: we only check that the call rejects it; no buffer is created.
    let r = unsafe { d.buffer_no_copy(off as *mut core::ffi::c_void, 1024) };
    assert!(r.is_err(), "misaligned pointer must be rejected");
    // SAFETY: nothing took ownership.
    unsafe { std::alloc::dealloc(mem, layout) };
}

// ---------------- expert slot mapping ----------------

use crate::expert_store::*;

#[test]
fn slotmap_hits_on_repeat() {
    let mut m = SlotMap::new(1, 16);
    let (r1, load1) = m.resolve(0, &[3, 7, 11]);
    assert_eq!(r1.misses, 3);
    assert_eq!(load1.len(), 3);

    let (r2, load2) = m.resolve(0, &[3, 7, 11]);
    assert_eq!(r2.hits, 3, "repeat must hit");
    assert!(load2.is_empty(), "no reload for resident experts");
    assert_eq!(r1.slots, r2.slots, "same expert must map to same slot");
}

#[test]
fn slotmap_never_assigns_one_slot_twice_in_a_request() {
    // The dangerous case: 8 active experts, 8 slots, all missing. If two
    // experts shared a slot the kernel would read the wrong weights.
    let mut m = SlotMap::new(1, 8);
    let (r, load) = m.resolve(0, &[10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(r.misses, 8);
    assert_eq!(load.len(), 8);
    let mut s = r.slots.clone();
    s.sort_unstable();
    s.dedup();
    assert_eq!(
        s.len(),
        8,
        "slots collided within one request: {:?}",
        r.slots
    );
}

#[test]
fn slotmap_evicts_least_recently_used() {
    let mut m = SlotMap::new(1, 3);
    m.resolve(0, &[1]);
    m.resolve(0, &[2]);
    m.resolve(0, &[3]);
    m.resolve(0, &[1]); // 1 is now MRU, 2 is LRU
    let (_, load) = m.resolve(0, &[4]);
    assert_eq!(load.len(), 1);
    let resident: Vec<u32> = m.resident(0).collect();
    assert!(resident.contains(&1) && resident.contains(&3) && resident.contains(&4));
    assert!(
        !resident.contains(&2),
        "LRU expert 2 should have been evicted"
    );
}

#[test]
fn slotmap_layers_are_independent() {
    let mut m = SlotMap::new(2, 4);
    let (ra, _) = m.resolve(0, &[5]);
    let (rb, _) = m.resolve(1, &[5]);
    // Same expert id in different layers is a different expert; both are
    // misses and both occupy a slot in their own layer.
    assert_eq!(ra.misses, 1);
    assert_eq!(rb.misses, 1);
    assert_eq!(m.resident(0).collect::<Vec<_>>(), vec![5]);
    assert_eq!(m.resident(1).collect::<Vec<_>>(), vec![5]);
}

#[test]
fn slotmap_hit_rate_matches_simulated_trace() {
    // Replay the real OLMoE routing trace and check the hit rate lands
    // where the simulator said: 16 slots -> ~54%.
    let path = "/Users/a/Projects/aries/trace-capture/trace-olmoe.bin";
    let Ok(raw) = std::fs::read(path) else {
        eprintln!("skipping: trace not present");
        return;
    };
    assert_eq!(&raw[0..4], b"ZTRC");
    let g = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as usize;
    let (nl, _ne, na, nt) = (g(4), g(8), g(12), g(16));

    let mut m = SlotMap::new(nl, 16);
    let (mut hits, mut total) = (0usize, 0usize);
    for t in 0..nt {
        for l in 0..nl {
            let base = 20 + ((t * nl + l) * na) * 2;
            let ids: Vec<u32> = (0..na)
                .map(|i| u16::from_le_bytes([raw[base + i * 2], raw[base + i * 2 + 1]]) as u32)
                .collect();
            let (r, _) = m.resolve(l, &ids);
            hits += r.hits;
            total += r.hits + r.misses;
        }
    }
    let rate = hits as f64 / total as f64;
    assert!(
        (rate - 0.541).abs() < 0.02,
        "hit rate {rate:.3}, simulator measured 0.541 at 16 slots"
    );
}

#[test]
fn expert_sizes_offsets_are_contiguous() {
    let sz = ExpertSizes {
        gate_w: 1024 * 2048 / 2,
        gate_sb: 1024 * 32,
        up_w: 1024 * 2048 / 2,
        up_sb: 1024 * 32,
        down_w: 2048 * 1024 / 2,
        down_sb: 2048 * 16,
    };
    // Each projection is weights + scales + biases, so a scale/bias
    // section is sb*4 bytes (sb f16 scales AND sb f16 biases).
    let o = sz.offsets();
    assert_eq!(o[0], 0, "gate weights at 0");
    assert_eq!(o[1], sz.gate_w, "gate scales after gate weights");
    assert_eq!(
        o[2],
        sz.gate_w + sz.gate_sb * 4,
        "up weights after gate scales AND biases"
    );
    assert_eq!(o[3], o[2] + sz.up_w);
    assert_eq!(o[4], o[3] + sz.up_sb * 4);
    assert_eq!(o[5], o[4] + sz.down_w);
    // The last section's scales+biases must end exactly at packed_bytes.
    assert_eq!(
        o[5] + sz.down_sb * 4,
        sz.packed_bytes(),
        "offsets must exactly cover the packed block"
    );
}
