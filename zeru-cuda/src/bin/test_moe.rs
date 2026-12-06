//! Fused MoE kernels: correct, and how close to the 1607 GB/s roofline?
//!
//! This is the shape that dominates MoE decode. A single expert matvec is
//! too small to measure on an A100 (0.7 us of memory work against ~12 us
//! of launch overhead); 8 experts in one launch is the real unit.

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/moe.ptx");

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeParams { d_model: u32, ffn_dim: u32, group_size: u32, n_active: u32 }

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
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 { return f32::from_bits(sign); }
        let v = mant as f32 * (1.0/16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f { return f32::from_bits(sign | 0x7f80_0000 | (mant << 13)); }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

struct Q4 { words: Vec<u32>, scales: Vec<u16>, biases: Vec<u16>, deq: Vec<f32> }

fn make_q4(rows: usize, cols: usize, group: usize, rng: &mut u64) -> Q4 {
    let mut rnd = |r: &mut u64| {
        *r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*r >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    };
    let wpr = cols/8; let gpr = cols/group;
    let mut words = vec![0u32; rows*wpr];
    let mut scales = vec![0u16; rows*gpr];
    let mut biases = vec![0u16; rows*gpr];
    let mut deq = vec![0.0f32; rows*cols];
    for r in 0..rows {
        for g in 0..gpr {
            // Magnitudes chosen so the SwiGLU chain stays inside f16.
            //
            // The first version used scale ~0.01 and bias ~0.05, which made
            // gate outputs ~410; silu(410)*up(410) is ~168,000, far past
            // f16's 65,504 maximum, so `acts` overflowed to inf. That was
            // bad test data, not a bad kernel -- real OLMoE scales are
            // around 5e-3 with biases near 5e-2 but weights that cancel,
            // giving gate outputs near unity.
            //
            // Dividing by sqrt(cols) keeps the summed magnitude O(1), which
            // is what a trained model actually looks like.
            let norm = 1.0 / (cols as f32).sqrt();
            let s = f32_to_f16(rnd(rng) * 0.05 * norm);
            let b = f32_to_f16(rnd(rng) * 0.05 * norm);
            scales[r*gpr+g] = s; biases[r*gpr+g] = b;
            let (sf, bf) = (f16_to_f32(s), f16_to_f32(b));
            for i in 0..group {
                let c = g*group+i;
                let nib = ((rnd(rng).abs()*16.0) as u32).min(15);
                words[r*wpr + c/8] |= nib << (4*(c%8));
                deq[r*cols+c] = nib as f32 * sf + bf;
            }
        }
    }
    Q4 { words, scales, biases, deq }
}

// Indices walk several parallel arrays, so the loop variable is the
// point rather than an accident.
#[allow(clippy::needless_range_loop)]
fn main() {
    // OLMoE layer shape, all 64 experts stacked as the real model holds them.
    let (dm, ffn, ne, na, group) = (2048usize, 1024usize, 64usize, 8usize, 64usize);

    let d = Device::new(0).expect("device");
    let m = d.load_module(PTX.as_bytes()).expect("load moe.ptx");
    let f_gu = m.function("moe_gate_up").unwrap();
    let f_dn = m.function("moe_down").unwrap();
    let f_rd = m.function("moe_reduce").unwrap();

    let mut rng = 0xBEEF_1234u64;
    println!("building {ne} experts ({:.2} GB) ...",
             (ne*(ffn*dm + ffn*dm + dm*ffn)/2) as f64/1e9);
    let gate = make_q4(ffn*ne, dm, group, &mut rng);
    let up   = make_q4(ffn*ne, dm, group, &mut rng);
    let down = make_q4(dm*ne, ffn, group, &mut rng);

    let mut rnd = |r: &mut u64| {
        *r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*r >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    };
    let x: Vec<f32> = (0..dm).map(|_| rnd(&mut rng)).collect();
    let xh: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();
    let sel: Vec<u32> = (0..na as u32).map(|i| i*7 % ne as u32).collect();
    let wts: Vec<f32> = vec![0.125f32; na];

    let mut dgw = d.upload(&gate.words).unwrap();
    let mut dgs = d.upload(&gate.scales).unwrap();
    let mut dgb = d.upload(&gate.biases).unwrap();
    let mut duw = d.upload(&up.words).unwrap();
    let mut dus = d.upload(&up.scales).unwrap();
    let mut dub = d.upload(&up.biases).unwrap();
    let mut ddw = d.upload(&down.words).unwrap();
    let mut dds = d.upload(&down.scales).unwrap();
    let mut ddb = d.upload(&down.biases).unwrap();
    let mut dx = d.upload(&xh).unwrap();
    let mut dsel = d.upload(&sel).unwrap();
    let mut dwts = d.upload(&wts).unwrap();
    let mut dacts = d.alloc(na*ffn*2).unwrap();
    let mut dparts = d.alloc(na*dm*4).unwrap();
    let mut dres = d.alloc(dm*2).unwrap();
    dres.zero().unwrap();
    let mut p = MoeParams { d_model: dm as u32, ffn_dim: ffn as u32,
                            group_size: group as u32, n_active: na as u32 };

    // CPU reference for the full chain.
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let mut want = vec![0.0f32; dm];
    for (si, &e) in sel.iter().enumerate() {
        let e = e as usize;
        let mut act = vec![0.0f32; ffn];
        for r in 0..ffn {
            let gr = e*ffn + r;
            let g: f32 = (0..dm).map(|c| gate.deq[gr*dm+c]*xf[c]).sum();
            let u: f32 = (0..dm).map(|c| up.deq[gr*dm+c]*xf[c]).sum();
            act[r] = (g/(1.0+(-g).exp())) * u;
        }
        // f16 round-trip, as the kernel stores acts in half.
        let acth: Vec<f32> = act.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        for r in 0..dm {
            let dr = e*dm + r;
            let v: f32 = (0..ffn).map(|c| down.deq[dr*ffn+c]*acth[c]).sum();
            want[r] += wts[si] * v;
        }
    }

    let gu_bytes = 2.0*((na*ffn*dm/2) as f64 + (na*ffn*(dm/group)*4) as f64);
    let dn_bytes = (na*dm*ffn/2) as f64 + (na*dm*(ffn/group)*4) as f64;

    println!("\nper layer: gate+up reads {:.2} MB, down reads {:.2} MB",
             gu_bytes/1e6, dn_bytes/1e6);
    println!("roofline 1607 GB/s\n");
    println!("{:>8} {:>10} {:>9} {:>10} {:>9} {:>11}",
             "threads", "gu ms", "gu GB/s", "dn ms", "dn GB/s", "total ms");
    println!("{:->8} {:->10} {:->9} {:->10} {:->9} {:->11}", "","","","","","");

    let mut checked = false;
    for &t in &[32u32, 64, 96, 128, 192, 256, 512] {
        let tm = Timer::new().unwrap();
        let mut bg = f64::MAX;
        for _ in 0..100 {
            tm.tic();
            // SAFETY: matches moe_gate_up's signature.
            unsafe { f_gu.launch(((ffn as u32).div_ceil(4), na as u32,1),(t,1,1),0,&mut [
                dgw.as_arg(), dgs.as_arg(), dgb.as_arg(),
                duw.as_arg(), dus.as_arg(), dub.as_arg(),
                dx.as_arg(), dsel.as_arg(), dacts.as_arg(),
                &mut p as *mut MoeParams as *mut core::ffi::c_void]).unwrap(); }
            d.sync().unwrap();
            bg = bg.min(tm.toc());
        }
        let mut bd = f64::MAX;
        for _ in 0..100 {
            tm.tic();
            // SAFETY: matches moe_down's signature.
            unsafe { f_dn.launch(((dm as u32).div_ceil(2), na as u32,1),(t,1,1),0,&mut [
                ddw.as_arg(), dds.as_arg(), ddb.as_arg(),
                dacts.as_arg(), dsel.as_arg(), dparts.as_arg(),
                &mut p as *mut MoeParams as *mut core::ffi::c_void]).unwrap(); }
            d.sync().unwrap();
            bd = bd.min(tm.toc());
        }
        println!("{:>8} {:>10.4} {:>9.1} {:>10.4} {:>9.1} {:>11.4}",
                 t, bg*1e3, gu_bytes/bg/1e9, bd*1e3, dn_bytes/bd/1e9, (bg+bd)*1e3);

        if !checked {
            dres.zero().unwrap();
            // SAFETY: matches moe_reduce's signature.
            unsafe { f_rd.launch(((dm as u32).div_ceil(256),1,1),(256,1,1),0,&mut [
                dparts.as_arg(), dwts.as_arg(), dres.as_arg(),
                &mut p as *mut MoeParams as *mut core::ffi::c_void]).unwrap(); }
            d.sync().unwrap();
            let got: Vec<u16> = dres.download(dm).unwrap();
            // Compare on an absolute scale relative to the output's own
            // magnitude. A per-element relative error divides by values
            // that pass through zero, which reports inf for a correct
            // kernel -- that was the first version of this check.
            let scale = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let mut worst = 0.0f32;
            let mut worst_i = 0usize;
            for i in 0..dm {
                let g = f16_to_f32(got[i]);
                let e = (g - want[i]).abs();
                if e > worst { worst = e; worst_i = i; }
            }
            println!("  correctness: max abs error {worst:.6} on a scale of {scale:.4} \
({:.3}%)", worst/scale*100.0);
            println!("    worst at {worst_i}: gpu {:.6} vs cpu {:.6}",
                     f16_to_f32(got[worst_i]), want[worst_i]);
            assert!(worst < scale * 0.02,
                "MoE chain disagrees with CPU: {worst} on scale {scale}");
            checked = true;
        }
    }
}
