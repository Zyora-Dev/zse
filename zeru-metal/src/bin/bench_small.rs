//! What do the tiny single-threadgroup kernels cost?
//!
//! RMSNorm and the router's top-k each dispatch ONE threadgroup. They read
//! almost no data, but the GPU still pays a full launch and runs at ~1/N of
//! its width. With 7 of them per layer x 16 layers that may dominate.

use zeru_metal::*;

fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(DECODE_SRC).unwrap();
    let p_norm = d.pipeline(&lib, "rmsnorm").unwrap();
    let p_router = d.pipeline(&lib, "router_topk").unwrap();

    let dm = 2048usize;
    let x = d
        .buffer_from(&vec![0x3000u16; dm], Storage::Shared)
        .unwrap();
    let w = d
        .buffer_from(&vec![0x3C00u16; dm], Storage::Shared)
        .unwrap();
    let o = d.new_buffer(dm * 2, Storage::Shared).unwrap();
    let eps = 1e-5f32;

    let logits = d.buffer_from(&vec![0.5f32; 64], Storage::Shared).unwrap();
    let se = d.new_buffer(8 * 4, Storage::Shared).unwrap();
    let sw = d.new_buffer(8 * 4, Storage::Shared).unwrap();

    // One rmsnorm, measured alone.
    let mut best = f64::MAX;
    for _ in 0..200 {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&p_norm);
        e.set_buffer(0, &x);
        e.set_buffer(1, &w);
        e.set_buffer(2, &o);
        e.set_bytes(3, &(dm as u32));
        e.set_bytes(4, &eps);
        e.dispatch((1, 1, 1), (256, 1, 1));
        e.end();
        cb.commit_and_wait();
        best = best.min(cb.gpu_time());
    }
    println!("1 rmsnorm:        {:.4} ms", best * 1e3);

    // 48 of them in one buffer (3 per layer x 16 layers).
    let mut b48 = f64::MAX;
    for _ in 0..100 {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&p_norm);
        e.set_buffer(0, &x);
        e.set_buffer(1, &w);
        e.set_buffer(2, &o);
        e.set_bytes(3, &(dm as u32));
        e.set_bytes(4, &eps);
        for _ in 0..48 {
            e.dispatch((1, 1, 1), (256, 1, 1));
        }
        e.end();
        cb.commit_and_wait();
        b48 = b48.min(cb.gpu_time());
    }
    println!(
        "48 rmsnorms:      {:.4} ms  ({:.4} ms each)",
        b48 * 1e3,
        b48 * 1e3 / 48.0
    );

    // Router top-k, 16 of them.
    let mut br = f64::MAX;
    for _ in 0..100 {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&p_router);
        e.set_buffer(0, &logits);
        e.set_buffer(1, &se);
        e.set_buffer(2, &sw);
        e.set_bytes(3, &64u32);
        e.set_bytes(4, &8u32);
        e.set_bytes(5, &0u32);
        for _ in 0..16 {
            e.dispatch((1, 1, 1), (64, 1, 1));
        }
        e.end();
        cb.commit_and_wait();
        br = br.min(cb.gpu_time());
    }
    println!(
        "16 router top-k:  {:.4} ms  ({:.4} ms each)",
        br * 1e3,
        br * 1e3 / 16.0
    );

    // Q/K/V/O projections: 4 matvecs of 2048x2048 per layer.
    let lq = d.compile(Q4_MLX_MATMUL_SRC).unwrap();
    let pq = d.pipeline(&lq, "q4_mlx_matvec").unwrap();
    let words = 2048 * 2048 / 8;
    let scn = 2048 * (2048 / 64);
    let wq = d
        .buffer_from(&vec![0x5A5A5A5Au32; words], Storage::Shared)
        .unwrap();
    let sq = d
        .buffer_from(&vec![0x2C00u16; scn], Storage::Shared)
        .unwrap();
    let bq = d.buffer_from(&vec![0u16; scn], Storage::Shared).unwrap();
    let out = d.new_buffer(2048 * 4, Storage::Shared).unwrap();
    let qp = Q4MlxParams::new(2048, 2048, 64).unwrap();

    let mut bp = f64::MAX;
    for _ in 0..50 {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&pq);
        e.set_buffer(0, &wq);
        e.set_buffer(1, &sq);
        e.set_buffer(2, &bq);
        e.set_buffer(3, &x);
        e.set_buffer(4, &out);
        e.set_bytes(5, &qp);
        for _ in 0..64 {
            e.dispatch((2048, 1, 1), (32, 1, 1));
        } // 4 proj x16 layers
        e.end();
        cb.commit_and_wait();
        bp = bp.min(cb.gpu_time());
    }
    let proj_bytes = 64.0 * (2048.0 * 2048.0 / 2.0 + 2048.0 * 32.0 * 4.0);
    println!(
        "64 projections:   {:.4} ms  ({:.1} GB/s)",
        bp * 1e3,
        proj_bytes / bp / 1e9
    );

    // LM head: 50304 x 2048.
    let lw = 50304 * 2048 / 8;
    let ls = 50304 * 32;
    let wl = d
        .buffer_from(&vec![0x5A5A5A5Au32; lw], Storage::Shared)
        .unwrap();
    let sl = d
        .buffer_from(&vec![0x2C00u16; ls], Storage::Shared)
        .unwrap();
    let bl = d.buffer_from(&vec![0u16; ls], Storage::Shared).unwrap();
    let lo = d.new_buffer(50304 * 4, Storage::Shared).unwrap();
    let lp = Q4MlxParams::new(50304, 2048, 64).unwrap();
    let mut bh = f64::MAX;
    for _ in 0..50 {
        let cb = d.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&pq);
        e.set_buffer(0, &wl);
        e.set_buffer(1, &sl);
        e.set_buffer(2, &bl);
        e.set_buffer(3, &x);
        e.set_buffer(4, &lo);
        e.set_bytes(5, &lp);
        e.dispatch((50304, 1, 1), (32, 1, 1));
        e.end();
        cb.commit_and_wait();
        bh = bh.min(cb.gpu_time());
    }
    let lm_bytes = 50304.0 * 2048.0 / 2.0 + 50304.0 * 32.0 * 4.0;
    println!(
        "lm_head:          {:.4} ms  ({:.1} GB/s)",
        bh * 1e3,
        lm_bytes / bh / 1e9
    );

    println!();
    println!("BUDGET per token:");
    println!("  experts     4.88 ms");
    println!("  projections {:.2} ms", bp * 1e3);
    println!("  lm_head     {:.2} ms", bh * 1e3);
    println!("  norms+router {:.2} ms", (b48 + br) * 1e3);
    println!(
        "  SUM         {:.2} ms   vs measured 11.68 ms",
        (4.88e-3 + bp + bh + b48 + br) * 1e3
    );
    println!();
    println!(
        "per token: 48 norms + 16 routers = {:.2} ms",
        (b48 + br) * 1e3
    );
    println!("expert kernels (bench_moe):        4.88 ms");
    println!("measured total GPU:               11.68 ms");
}
