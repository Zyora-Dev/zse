//! Acceptance test for the batched q/k norm.
//!
//! Each head gets a DISTINCT magnitude and a nonzero offset. Equal-valued
//! inputs would hide exactly the failures that matter: accidental
//! cross-head normalisation (one sum of squares spanning heads) and
//! indexing mistakes that read the wrong head's weight.
//!
//! Whole-projection normalisation applied per head was already a real bug
//! in this engine, so the test is written to catch that specific shape of
//! error rather than to confirm the kernel runs.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/offset.ptx");

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        let m = (x.abs() * 16_777_216.0).round() as u32;
        if m == 0 { return sign; }
        if m > 0x3FF { return sign | (1 << 10); }
        return sign | m as u16;
    }
    if exp >= 0x1f { return sign | 0x7c00; }
    let mut m = (mant >> 13) as u16;
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 { m = 0; exp += 1; if exp >= 0x1f { return sign | 0x7c00; } }
    }
    sign | ((exp as u16) << 10) | m
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 { return f32::from_bits(sign); }
        let v = m as f32 * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if e == 0x1f { return f32::from_bits(sign | 0x7f80_0000 | (m << 13)); }
    f32::from_bits(sign | ((e + 127 - 15) << 23) | (m << 13))
}

fn main() {
    let (nh, nkv, hd) = (32usize, 4usize, 128usize);
    let eps = 1e-6f32;

    let d = Device::new(0).unwrap();
    let m = d.load_module(PTX.as_bytes()).unwrap();
    let f_heads = m.function("rmsnorm_heads_off").unwrap();
    let f_qk = m.function("rmsnorm_qk_off").unwrap();

    // DISTINCT magnitude per head, plus a nonzero offset. If the kernel
    // computed one sum of squares across heads, or read the wrong head,
    // these values would disagree; equal magnitudes would not reveal it.
    let qv: Vec<u16> = (0..nh*hd).map(|i| {
        let head = i / hd;
        let j = i % hd;
        // Geometric spread with the offset scaled to match, so the sum of
        // squares really does differ per head. A fixed offset dominates
        // the small heads and flattens the ratio -- an earlier version
        // spread magnitudes 100x and still only moved the sum 4x.
        let mag = 0.05 * 1.16f32.powi(head as i32);  // 0.05 .. ~5.0
        let off = mag * 0.3 * ((head % 3) as f32 - 1.0);  // nonzero, signed
        f32_to_f16(mag * ((j as f32 / hd as f32) - 0.5) + off)
    }).collect();
    let kv: Vec<u16> = (0..nkv*hd).map(|i| {
        let head = i / hd;
        let j = i % hd;
        let mag = 2.0 * (head as f32 + 1.0);      // deliberately unlike q
        let off = -0.3 * (head as f32 + 1.0);
        f32_to_f16(mag * ((j as f32 / hd as f32) - 0.5) + off)
    }).collect();

    // Weights also distinct per element, so a wrong weight offset shows.
    let qw: Vec<u16> = (0..hd).map(|i| f32_to_f16(1.0 + i as f32 * 0.01)).collect();
    let kw: Vec<u16> = (0..hd).map(|i| f32_to_f16(0.5 - i as f32 * 0.002)).collect();

    let mut blob: Vec<u8> = Vec::new();
    for v in &qw { blob.extend_from_slice(&v.to_le_bytes()); }
    let k_off = blob.len() as u64;
    for v in &kw { blob.extend_from_slice(&v.to_le_bytes()); }
    let mut dw = d.upload(&blob).unwrap();

    let mut dq = d.upload(&qv).unwrap();
    let mut dk = d.upload(&kv).unwrap();
    let mut q_sep = d.alloc(nh*hd*2).unwrap();
    let mut k_sep = d.alloc(nkv*hd*2).unwrap();
    let mut q_bat = d.alloc(nh*hd*2).unwrap();
    let mut k_bat = d.alloc(nkv*hd*2).unwrap();

    // Separate launches: the existing path.
    let (mut nhu, mut nkvu, mut hdu) = (nh as u32, nkv as u32, hd as u32);
    let (mut qo, mut ko) = (0u64, k_off);
    let mut e = eps;
    // SAFETY: matches rmsnorm_heads_off.
    unsafe {
        f_heads.launch((nh as u32,1,1),(hd as u32,1,1),0, &mut [
            dq.as_arg(), dw.ptr_arg(), q_sep.as_arg(),
            arg(&mut qo), arg(&mut nhu), arg(&mut hdu), arg(&mut e)]).unwrap();
        f_heads.launch((nkv as u32,1,1),(hd as u32,1,1),0, &mut [
            dk.as_arg(), dw.ptr_arg(), k_sep.as_arg(),
            arg(&mut ko), arg(&mut nkvu), arg(&mut hdu), arg(&mut e)]).unwrap();
    }
    d.sync().unwrap();

    // Batched: one launch covering both.
    // SAFETY: matches rmsnorm_qk_off.
    unsafe {
        f_qk.launch(((nh+nkv) as u32,1,1),(hd as u32,1,1),0, &mut [
            dq.as_arg(), dk.as_arg(), dw.ptr_arg(),
            q_bat.as_arg(), k_bat.as_arg(),
            arg(&mut qo), arg(&mut ko),
            arg(&mut nhu), arg(&mut nkvu), arg(&mut hdu), arg(&mut e)]).unwrap();
    }
    d.sync().unwrap();

    let qs: Vec<u16> = q_sep.download(nh*hd).unwrap();
    let qb: Vec<u16> = q_bat.download(nh*hd).unwrap();
    let ks: Vec<u16> = k_sep.download(nkv*hd).unwrap();
    let kb: Vec<u16> = k_bat.download(nkv*hd).unwrap();

    let mut worst = 0.0f32;
    let mut worst_at = (0usize, 0usize, 'q');
    for i in 0..nh*hd {
        let dd = (f16_to_f32(qs[i]) - f16_to_f32(qb[i])).abs();
        if dd > worst { worst = dd; worst_at = (i/hd, i%hd, 'q'); }
    }
    for i in 0..nkv*hd {
        let dd = (f16_to_f32(ks[i]) - f16_to_f32(kb[i])).abs();
        if dd > worst { worst = dd; worst_at = (i/hd, i%hd, 'k'); }
    }

    println!("batched q/k norm vs separate launches");
    println!("  {nh} q heads + {nkv} kv heads, head_dim {hd}");
    println!("  distinct magnitude and offset per head");
    println!("  max absolute difference: {worst:.8}");
    println!("  worst at {} head {} element {}", worst_at.2, worst_at.0, worst_at.1);

    // Bit-identical is the right bar: the batched kernel does the same
    // arithmetic in the same order, only the launch differs.
    let exact = qs == qb && ks == kb;
    println!("  bit-identical: {exact}");
    assert!(exact, "batched output differs from separate launches");

    // Guard against the failure equal inputs would hide: confirm the test
    // data really does vary per head, so a cross-head sum would show.
    let h0: f32 = (0..hd).map(|j| f16_to_f32(qv[j]).powi(2)).sum();
    let h31: f32 = (0..hd).map(|j| f16_to_f32(qv[31*hd + j]).powi(2)).sum();
    println!("\n  sanity: head 0 sum-of-squares {h0:.4}, head 31 {h31:.4}");
    assert!((h31 / h0) > 50.0,
        "test inputs too similar to detect cross-head normalisation: \
ratio {:.1}x", h31 / h0);
    println!("  ratio {:.1}x -- a shared sum would be visible", h31/h0);
}
