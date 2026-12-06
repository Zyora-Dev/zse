//! Which MoE stage is slow, and is it bandwidth or launch overhead?

use zeru_metal::matmul::BEST_THREADS_PER_GROUP as Q4_T;
use zeru_metal::*;

fn main() {
    let d = Device::new().unwrap();
    let lib = d.compile(MOE_FUSED_SRC).expect("moe");
    let p_gu = d.pipeline(&lib, "moe_gate_up").unwrap();
    let p_dn = d.pipeline(&lib, "moe_down").unwrap();
    let p_rd = d.pipeline(&lib, "moe_reduce").unwrap();

    let (dm, ffn, ne, na, g) = (2048usize, 1024usize, 64usize, 8usize, 64usize);
    let mp = MoeParams {
        d_model: dm as u32,
        ffn_dim: ffn as u32,
        group_size: g as u32,
        n_active: na as u32,
    };

    // Stacked expert weights, as the real model holds them.
    let gu_words = ne * ffn * dm / 8;
    let gu_sc = ne * ffn * (dm / g);
    let dn_words = ne * dm * ffn / 8;
    let dn_sc = ne * dm * (ffn / g);

    let wg = d
        .buffer_from(&vec![0x5A5A5A5Au32; gu_words], Storage::Shared)
        .unwrap();
    let sg = d
        .buffer_from(&vec![0x2C00u16; gu_sc], Storage::Shared)
        .unwrap();
    let bg = d.buffer_from(&vec![0u16; gu_sc], Storage::Shared).unwrap();
    let wu = d
        .buffer_from(&vec![0x5A5A5A5Au32; gu_words], Storage::Shared)
        .unwrap();
    let su = d
        .buffer_from(&vec![0x2C00u16; gu_sc], Storage::Shared)
        .unwrap();
    let bu = d.buffer_from(&vec![0u16; gu_sc], Storage::Shared).unwrap();
    let wd = d
        .buffer_from(&vec![0x5A5A5A5Au32; dn_words], Storage::Shared)
        .unwrap();
    let sd = d
        .buffer_from(&vec![0x2C00u16; dn_sc], Storage::Shared)
        .unwrap();
    let bd = d.buffer_from(&vec![0u16; dn_sc], Storage::Shared).unwrap();

    let x = d
        .buffer_from(&vec![0x3000u16; dm], Storage::Shared)
        .unwrap();
    let sel = d
        .buffer_from(&(0..na as u32).collect::<Vec<_>>(), Storage::Shared)
        .unwrap();
    let wts = d.buffer_from(&vec![0.125f32; na], Storage::Shared).unwrap();
    let acts = d.new_buffer(na * ffn * 2, Storage::Shared).unwrap();
    let partials = d.new_buffer(na * dm * 4, Storage::Shared).unwrap();
    let resid = d.new_buffer(dm * 2, Storage::Shared).unwrap();

    // Bytes each stage reads, per layer.
    let gu_bytes = 2.0 * (na * ffn * dm / 2) as f64 + 2.0 * (na * ffn * (dm / g) * 4) as f64;
    let dn_bytes = (na * dm * ffn / 2) as f64 + (na * dm * (ffn / g) * 4) as f64;

    println!(
        "per layer: gate+up reads {:.2} MB, down reads {:.2} MB",
        gu_bytes / 1e6,
        dn_bytes / 1e6
    );
    println!();

    for (name, threads) in [("32", 32usize), ("64", 64), ("128", 128)] {
        let mut t_gu = f64::MAX;
        let mut t_dn = f64::MAX;
        for _ in 0..30 {
            let cb = d.command_buffer();
            let e = cb.encoder();
            e.set_pipeline(&p_gu);
            e.set_buffer(0, &wg);
            e.set_buffer(1, &sg);
            e.set_buffer(2, &bg);
            e.set_buffer(3, &wu);
            e.set_buffer(4, &su);
            e.set_buffer(5, &bu);
            e.set_buffer(6, &x);
            e.set_buffer(7, &sel);
            e.set_buffer(8, &acts);
            e.set_bytes(9, &mp);
            e.dispatch((ffn, na, 1), (threads, 1, 1));
            e.end();
            cb.commit_and_wait();
            t_gu = t_gu.min(cb.gpu_time());

            let cb2 = d.command_buffer();
            let e2 = cb2.encoder();
            e2.set_pipeline(&p_dn);
            e2.set_buffer(0, &wd);
            e2.set_buffer(1, &sd);
            e2.set_buffer(2, &bd);
            e2.set_buffer(3, &acts);
            e2.set_buffer(4, &sel);
            e2.set_buffer(5, &partials);
            e2.set_bytes(6, &mp);
            e2.dispatch((dm.div_ceil(2), na, 1), (threads, 1, 1));
            e2.set_pipeline(&p_rd);
            e2.set_buffer(0, &partials);
            e2.set_buffer(1, &wts);
            e2.set_buffer(2, &resid);
            e2.set_bytes(3, &mp);
            e2.dispatch((dm.div_ceil(256), 1, 1), (256, 1, 1));
            e2.end();
            cb2.commit_and_wait();
            t_dn = t_dn.min(cb2.gpu_time());
        }
        println!(
            "{name:>4} threads: gate_up {:.3} ms ({:.1} GB/s), down {:.3} ms ({:.1} GB/s)",
            t_gu * 1e3,
            gu_bytes / t_gu / 1e9,
            t_dn * 1e3,
            dn_bytes / t_dn / 1e9
        );
        println!(
            "            total/layer {:.3} ms -> x16 layers = {:.2} ms/token",
            (t_gu + t_dn) * 1e3,
            (t_gu + t_dn) * 16.0 * 1e3
        );
    }
    println!("\nroofline is 129 GB/s");
}
