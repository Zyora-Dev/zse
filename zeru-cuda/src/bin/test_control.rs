//! Is moe_gate_up limited by memory or by arithmetic?
//!
//! Runs a control kernel that reads exactly the same bytes in the same
//! pattern but only XORs them. Comparing the two separates "the access
//! pattern cannot go faster" from "the dequantisation is the cost".

use zeru_cuda::*;

const PTX: &str = include_str!("../../kernels/moe_stream.ptx");

fn main() {
    let (dm, ffn, ne, na) = (2048usize, 1024usize, 64usize, 8usize);
    let d = Device::new(0).unwrap();
    let m = d.load_module(PTX.as_bytes()).unwrap();
    let f = m.function("moe_stream_control").unwrap();

    let words = ne * ffn * dm / 8;
    let mut wg = d.alloc(words*4).unwrap(); wg.zero().unwrap();
    let mut wu = d.alloc(words*4).unwrap(); wu.zero().unwrap();
    let sel: Vec<u32> = (0..na as u32).map(|i| i*7 % ne as u32).collect();
    let mut dsel = d.upload(&sel).unwrap();
    let mut sink = d.alloc(1024).unwrap();

    // Only the 8 selected experts' rows are read.
    let bytes = 2.0 * (na*ffn*dm/2) as f64;
    println!("control kernel reads {:.2} MB (same as moe_gate_up's weights)", bytes/1e6);
    println!("moe_gate_up measured: 428.7 GB/s\n");
    println!("{:>8} {:>10} {:>10}", "threads", "ms", "GB/s");

    for &t in &[32u32, 64, 128, 256] {
        let tm = Timer::new().unwrap();
        let mut best = f64::MAX;
        let (mut a, mut b, mut c) = (ffn as u32, dm as u32, na as u32);
        for _ in 0..200 {
            tm.tic();
            // SAFETY: matches moe_stream_control's signature.
            unsafe { f.launch((ffn as u32, na as u32,1),(t,1,1),0,&mut [
                wg.as_arg(), wu.as_arg(), dsel.as_arg(), sink.as_arg(),
                &mut a as *mut u32 as *mut core::ffi::c_void,
                &mut b as *mut u32 as *mut core::ffi::c_void,
                &mut c as *mut u32 as *mut core::ffi::c_void]).unwrap(); }
            d.sync().unwrap();
            best = best.min(tm.toc());
        }
        println!("{:>8} {:>10.4} {:>10.1}", t, best*1e3, bytes/best/1e9);
    }
}
