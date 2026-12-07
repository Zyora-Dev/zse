//! Does a host-to-device copy actually overlap compute?
//!
//! Every later number on the streaming curve depends on this being true.
//! If the copy serialises, the measured throughput of a streaming model
//! would be blamed on PCIe when the real cause was a pageable staging
//! buffer -- the exact mistake that makes a benchmark curve meaningless.
//!
//! The test runs a long kernel and a large copy together, then compares
//! the wall clock against each alone. Overlap shows up as a combined time
//! near the slower of the two rather than their sum.
//!
//! Pinned and pageable sources are both measured, because the difference
//! between them is the thing worth proving.

use zeru_cuda::device::copy_async;
use zeru_cuda::*;

fn arg<T>(v: &mut T) -> *mut core::ffi::c_void {
    v as *mut T as *mut core::ffi::c_void
}

const PTX: &str = include_str!("../../kernels/offset.ptx");

fn main() {
    let d = Device::new(
        std::env::var("ZERU_DEV").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
    )
    .expect("device");
    eprintln!("device: {}", d.name());

    // 256 MB: large enough that the copy takes long enough to observe,
    // small enough to allocate comfortably.
    let bytes = 256 << 20;
    let elems = bytes / 2;

    let m = d.load_module(PTX.as_bytes()).expect("module");
    // A plain elementwise kernel is enough: this measures scheduling
    // overlap, not kernel efficiency.
    let f = m.function("scale_embed").expect("scale_embed");

    let dst = d.alloc(bytes).expect("dst");
    let work = d.alloc(bytes).expect("work");
    let mut pinned = d.alloc_pinned(bytes).expect("pinned");
    for (i, b) in pinned.as_mut_slice().iter_mut().enumerate() {
        *b = (i & 0xff) as u8;
    }
    let pageable: Vec<u8> = (0..bytes).map(|i| (i & 0xff) as u8).collect();

    let copy_s = d.stream_nonblocking().expect("copy stream");
    let comp_s = d.stream_nonblocking().expect("compute stream");

    // Enough iterations that the kernel runs comfortably longer than the
    // copy; otherwise the copy's own time dominates and hides the answer.
    let iters = 220;

    let launch_work = |st: &Stream| {
        let mut n = elems as u32;
        let mut mul = 1.000001f32;
        for _ in 0..iters {
            // SAFETY: argument list matches
            // scale_embed(__half*, unsigned, float), and st is valid.
            unsafe {
                f.launch_on(st.raw(), (1024, 1, 1), (256, 1, 1), 0,
                            &mut [work.ptr_arg(), arg(&mut n), arg(&mut mul)])
                    .expect("launch");
            }
        }
    };

    let ms = |f: &dyn Fn()| -> f64 {
        d.sync().unwrap();
        let t = std::time::Instant::now();
        f();
        d.sync().unwrap();
        t.elapsed().as_secs_f64() * 1e3
    };

    // Warm up: first touch of a context pays one-time costs.
    launch_work(&comp_s);
    // SAFETY: pinned is page-locked and not written during the copy.
    unsafe { copy_async(&dst, &pinned, bytes, &copy_s, 0).unwrap() };
    d.sync().unwrap();

    let t_kernel = ms(&|| launch_work(&comp_s));
    let t_pinned = ms(&|| {
        // SAFETY: as above.
        unsafe { copy_async(&dst, &pinned, bytes, &copy_s, 0).unwrap() };
    });
    let t_both = ms(&|| {
        // SAFETY: as above.
        unsafe { copy_async(&dst, &pinned, bytes, &copy_s, 0).unwrap() };
        launch_work(&comp_s);
    });
    // The control: a pageable source cannot DMA directly, so the driver
    // stages it internally and the copy serialises.
    let t_pageable = ms(&|| {
        d.copy_in(&dst, &pageable).unwrap();
    });
    let t_both_pageable = ms(&|| {
        d.copy_in(&dst, &pageable).unwrap();
        launch_work(&comp_s);
    });

    let gb = bytes as f64 / 1e9;
    println!();
    println!("transfer of {gb:.2} GB against {iters} kernel launches");
    println!();
    println!("  kernel alone            {t_kernel:8.2} ms");
    println!("  copy alone, pinned      {t_pinned:8.2} ms   {:6.2} GB/s", gb / (t_pinned / 1e3));
    println!("  copy alone, pageable    {t_pageable:8.2} ms   {:6.2} GB/s", gb / (t_pageable / 1e3));
    println!();
    let serial_p = t_kernel + t_pinned;
    println!("  together, pinned        {t_both:8.2} ms   (serial would be {serial_p:.2})");
    let serial_g = t_kernel + t_pageable;
    println!("  together, pageable      {t_both_pageable:8.2} ms   (serial would be {serial_g:.2})");
    println!();

    // Overlap means the combined time is closer to the slower operation
    // than to their sum. Reported as the fraction of the copy that was
    // hidden behind compute.
    let hidden = |both: f64, k: f64, c: f64| -> f64 {
        if c <= 0.0 { return 0.0; }
        (((k + c) - both) / c * 100.0).clamp(0.0, 100.0)
    };
    let hp = hidden(t_both, t_kernel, t_pinned);
    let hg = hidden(t_both_pageable, t_kernel, t_pageable);
    println!("  copy hidden behind compute, pinned:    {hp:5.1}%");
    println!("  copy hidden behind compute, pageable:  {hg:5.1}%");
    println!();

    if hp < 50.0 {
        eprintln!("FAIL: pinned copy did not overlap compute ({hp:.1}% hidden).");
        eprintln!("Streaming cannot hide transfer behind the prefetch window.");
        std::process::exit(1);
    }
    println!("PASS: pinned transfer overlaps compute.");
}
