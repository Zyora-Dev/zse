//! Old attention kernel against the new one, on the real Qwen3 shape.
//!
//! The profile showed attention at 268 us per layer, 67% of a Qwen3 token,
//! against a 0.3 us bandwidth floor. This measures whether removing the
//! per-thread acc[128] array and the 16 KB shared reduction buffer closes
//! that gap.

use zeru_cuda::*;

const PTX_OFF: &str = include_str!("../../kernels/offset.ptx");
const PTX_DEC: &str = include_str!("../../kernels/decode.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnFastParams {
    n_heads: u32, n_kv_heads: u32, head_dim: u32,
    page_size: u32, max_pages: u32, scale: f32,
}

fn main() {
    // Qwen3-30B attention shape.
    let (nh, nkv, hd) = (32u32, 4u32, 128u32);
    let page = 16u32;

    let d = Device::new(0).unwrap();
    let moff = d.load_module(PTX_OFF.as_bytes()).unwrap();
    let mdec = d.load_module(PTX_DEC.as_bytes()).unwrap();
    let f_old = mdec.function("paged_attention_split").unwrap();
    let f_merge = mdec.function("attention_merge").unwrap();
    let f_new = moff.function("paged_attention_fast").unwrap();
    let f_warp = moff.function("paged_attention_warp").unwrap();
    let f_new_merge = moff.function("attention_merge_fast").unwrap();

    println!("Qwen3 attention: {nh} heads / {nkv} kv, head_dim {hd}");
    println!("roofline 1607 GB/s\n");
    // If duration stays flat as KV grows, the kernel is latency-bound and
    // the lever is parallelism. If it tracks KV bytes at high sustained
    // bandwidth, the lever is memory access. This is the distinction the
    // ncu counters would have given; the timing shows it directly.
    println!("{:>6} {:>9} {:>10} {:>10} {:>10} {:>8} {:>8}",
             "ctx", "KV MB", "old us", "128t us", "warp us", "128 GB/s", "w GB/s");
    println!("{:->6} {:->9} {:->10} {:->10} {:->10} {:->8} {:->8}",
             "", "", "", "", "", "", "");

    for &ctx in &[64u32, 128, 256, 512, 1024, 2048, 4096] {
        let pages = ctx.div_ceil(page);
        let kvel = pages as usize * page as usize * nkv as usize * hd as usize;
        // Distinct values: a constant buffer is cached and reports
        // bandwidth the real model never sees.
        let kd: Vec<u16> = (0..kvel)
            .map(|i| ((i.wrapping_mul(2654435761)) >> 13) as u16 & 0x3BFF).collect();
        let vd: Vec<u16> = (0..kvel)
            .map(|i| ((i.wrapping_mul(40503)) >> 7) as u16 & 0x3BFF).collect();
        let qv: Vec<u16> = (0..(nh*hd) as usize)
            .map(|i| (0x3000 + (i & 0x1FF)) as u16).collect();

        let mut bq = d.upload(&qv).unwrap();
        let mut bk = d.upload(&kd).unwrap();
        let mut bv = d.upload(&vd).unwrap();
        let mut bt = d.upload(&(0..pages).collect::<Vec<u32>>()).unwrap();
        let mut bo = d.alloc((nh*hd) as usize * 2).unwrap();
        let mut dseq = d.upload(&[ctx]).unwrap();

        let n_chunks = 8u32;
        let mut pacc = d.alloc((nh*n_chunks*hd) as usize * 4).unwrap();
        let mut pm = d.alloc((nh*n_chunks) as usize * 4).unwrap();
        let mut pl = d.alloc((nh*n_chunks) as usize * 4).unwrap();

        let mut ap = AttnParams {
            n_heads: nh, n_kv_heads: nkv, head_dim: hd,
            page_size: page, max_pages: pages, seq_len: ctx,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let mut nc = n_chunks;
        let t = Timer::new().unwrap();

        let mut old = f64::MAX;
        for _ in 0..100 {
            t.tic();
            // SAFETY: matches paged_attention_split then attention_merge.
            unsafe {
                f_old.launch((nh, n_chunks, 1), (64,1,1), 0, &mut [
                    bq.as_arg(), bk.as_arg(), bv.as_arg(), bt.as_arg(),
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                    arg(&mut ap), arg(&mut nc), dseq.as_arg()]).unwrap();
                f_merge.launch((nh,1,1),(1,1,1),0, &mut [
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(), bo.as_arg(),
                    arg(&mut ap), arg(&mut nc)]).unwrap();
            }
            d.sync().unwrap();
            old = old.min(t.toc());
        }

        let mut fp = AttnFastParams {
            n_heads: nh, n_kv_heads: nkv, head_dim: hd,
            page_size: page, max_pages: pages,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let mut new = f64::MAX;
        for _ in 0..100 {
            t.tic();
            // SAFETY: matches paged_attention_fast then merge.
            unsafe {
                f_new.launch((nh, n_chunks, 1),(hd,1,1),0, &mut [
                    bq.as_arg(), bk.as_arg(), bv.as_arg(), bt.as_arg(),
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(),
                    arg(&mut fp), arg(&mut nc), dseq.as_arg()]).unwrap();
                f_new_merge.launch((nh,1,1),(hd,1,1),0, &mut [
                    pacc.as_arg(), pm.as_arg(), pl.as_arg(), bo.as_arg(),
                    arg(&mut fp), arg(&mut nc)]).unwrap();
            }
            d.sync().unwrap();
            new = new.min(t.toc());
        }

        // Warp version: 32 threads, more chunks to keep the grid full.
        let wchunks = (ctx / 32).clamp(8, 64);
        let mut wp = fp;
        let mut wnc = wchunks;
        let mut wpacc = d.alloc((nh*wchunks*hd) as usize * 4).unwrap();
        let mut wpm = d.alloc((nh*wchunks) as usize * 4).unwrap();
        let mut wpl = d.alloc((nh*wchunks) as usize * 4).unwrap();
        let mut warp = f64::MAX;
        for _ in 0..100 {
            t.tic();
            // SAFETY: matches paged_attention_warp then merge.
            unsafe {
                f_warp.launch((nh, wchunks, 1),(32,1,1),0, &mut [
                    bq.as_arg(), bk.as_arg(), bv.as_arg(), bt.as_arg(),
                    wpacc.as_arg(), wpm.as_arg(), wpl.as_arg(),
                    arg(&mut wp), arg(&mut wnc), dseq.as_arg()]).unwrap();
                f_new_merge.launch((nh,1,1),(hd,1,1),0, &mut [
                    wpacc.as_arg(), wpm.as_arg(), wpl.as_arg(), bo.as_arg(),
                    arg(&mut wp), arg(&mut wnc)]).unwrap();
            }
            d.sync().unwrap();
            warp = warp.min(t.toc());
        }

        let kv_mb = 2.0 * ctx as f64 * nkv as f64 * hd as f64 * 2.0 / 1e6;
        println!("{:>6} {:>9.2} {:>10.2} {:>10.2} {:>10.2} {:>8.1} {:>8.1}",
                 ctx, kv_mb, old*1e6, new*1e6, warp*1e6,
                 kv_mb/1e3/new, kv_mb/1e3/warp);
    }
}
