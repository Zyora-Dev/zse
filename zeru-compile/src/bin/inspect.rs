//! Read back a .zeru artifact and check it is well-formed.
//!
//! The compiler and runtime agree only if the artifact validates and its
//! tensor ranges stay inside the weights section. Checking that here
//! catches layout mistakes before a backend tries to execute them.

use zeru_format::header::*;
use zeru_format::plan::MemoryPlan;
use zeru_format::tape::*;

fn main() {
    let path = std::env::args().nth(1).unwrap_or("/tmp/olmoe.zeru".into());
    let raw = std::fs::read(&path).expect("read artifact");
    let len = raw.len() as u64;

    // SAFETY: Header is repr(C) POD; validate() tolerates arbitrary bits.
    let h: Header = unsafe { core::ptr::read_unaligned(raw.as_ptr() as *const Header) };
    match h.validate(len) {
        Ok(()) => println!("header: VALID (version {})", h.format_version),
        Err(e) => {
            println!("header: INVALID -- {e:?}");
            std::process::exit(1);
        }
    }

    println!(
        "shape: {} layers, d_model {}, {}/{} experts, vocab {}",
        h.shape.n_layers,
        h.shape.d_model,
        h.shape.n_experts_active,
        h.shape.n_experts,
        h.shape.vocab_size
    );
    println!(
        "attention: {:?}, {} heads / {} kv",
        h.attn, h.shape.n_heads, h.shape.n_kv_heads
    );
    println!("quant: {:?}, group {}", h.quant, h.shape.quant_group);

    let po = h.memory_plan.offset as usize;
    // SAFETY: the section was validated to lie inside the file.
    let plan: MemoryPlan =
        unsafe { core::ptr::read_unaligned(raw[po..].as_ptr() as *const MemoryPlan) };
    println!("\nmemory plan:");
    println!("  arena        {:>8.2} GB", plan.arena_bytes as f64 / 1e9);
    println!("  kv cache     {:>8.2} GB", plan.kv_bytes as f64 / 1e9);
    println!(
        "  weights      {:>8.2} GB (mapped)",
        plan.mapped_weight_bytes as f64 / 1e9
    );
    println!(
        "  peak resident{:>8.2} GB",
        plan.peak_resident_bytes as f64 / 1e9
    );
    println!("  arenas       {:>8}", plan.n_arenas);
    for gb in [16u64, 80] {
        let avail = gb * 1_000_000_000;
        println!(
            "  fits in {gb} GB: {}",
            if plan.fits_in(avail) { "yes" } else { "no" }
        );
    }

    let to = h.tape.offset as usize;
    // SAFETY: validated section.
    let th: TapeHeader =
        unsafe { core::ptr::read_unaligned(raw[to..].as_ptr() as *const TapeHeader) };
    let ops_at = to + core::mem::size_of::<TapeHeader>();
    let mut counts = std::collections::BTreeMap::new();
    let mut max_tensor = 0u32;
    for i in 0..th.n_ops as usize {
        // SAFETY: n_ops entries follow the header inside the section.
        let op: Op = unsafe {
            core::ptr::read_unaligned(
                raw[ops_at + i * core::mem::size_of::<Op>()..].as_ptr() as *const Op
            )
        };
        *counts.entry(format!("{:?}", op.kind)).or_insert(0usize) += 1;
        for t in op.tensors {
            if t != INVALID_TENSOR {
                max_tensor = max_tensor.max(t);
            }
        }
    }
    println!("\ntape: {} ops", th.n_ops);
    for (k, v) in &counts {
        println!("  {k:<12} {v}");
    }

    let tbo = h.tensor_table.offset as usize;
    let n_tensors = h.tensor_table.len as usize / core::mem::size_of::<TensorDesc>();
    println!("\ntensor table: {n_tensors} entries");
    assert!(
        max_tensor < n_tensors as u32,
        "op references tensor {max_tensor} but table has {n_tensors}"
    );

    let mut by_role = std::collections::BTreeMap::new();
    let mut total = 0u64;
    let mut worst_end = 0u64;
    for i in 0..n_tensors {
        // SAFETY: table section holds n_tensors descriptors.
        let td: TensorDesc = unsafe {
            core::ptr::read_unaligned(
                raw[tbo + i * core::mem::size_of::<TensorDesc>()..].as_ptr() as *const TensorDesc
            )
        };
        *by_role.entry(format!("{:?}", td.role)).or_insert(0usize) += 1;
        total += td.data_len + td.scales_len + td.biases_len;
        worst_end = worst_end.max(td.end());
    }
    for (k, v) in &by_role {
        println!("  {k:<14} {v}");
    }

    // Dimensions of the first of each role. A shape that is wrong here
    // produces an artifact that loads cleanly and computes nonsense, so it
    // is worth printing rather than inferring from byte counts.
    println!("\nfirst tensor of each role (rows x cols):");
    let mut shown = std::collections::BTreeSet::new();
    for i in 0..n_tensors {
        // SAFETY: the table holds n_tensors descriptors.
        let td: TensorDesc = unsafe {
            core::ptr::read_unaligned(
                raw[tbo + i * core::mem::size_of::<TensorDesc>()..].as_ptr() as *const TensorDesc
            )
        };
        let role = format!("{:?}", td.role);
        if shown.insert(role.clone()) {
            println!(
                "  {role:<14} {} x {}  (w {:.1} MB, s {:.1} MB, b {:.1} MB)",
                td.rows,
                td.cols,
                td.data_len as f64 / 1e6,
                td.scales_len as f64 / 1e6,
                td.biases_len as f64 / 1e6
            );
        }
    }
    println!("  total tensor bytes {:.2} GB", total as f64 / 1e9);

    // The check that matters: no tensor may point past the weights section.
    if worst_end > h.weights.len {
        println!(
            "\nFAIL: a tensor ends at {worst_end} but weights section is {} bytes",
            h.weights.len
        );
        std::process::exit(1);
    }
    println!(
        "\nall {n_tensors} tensors lie inside the {:.2} GB weights section",
        h.weights.len as f64 / 1e9
    );

    // The expert index: what streaming reads to gather one expert in a
    // single transfer. An index that merely exists but points at the
    // wrong bytes would stream the wrong expert, so check it tiles the
    // regions exactly rather than just reporting its size.
    if h.expert_index.len > 0 {
        let esz = core::mem::size_of::<ExpertEntry>();
        let n = h.expert_index.len as usize / esz;
        let idx = &raw[h.expert_index.offset as usize..][..h.expert_index.len as usize];
        let entries: Vec<ExpertEntry> = (0..n)
            .map(|i| {
                // SAFETY: ExpertEntry is repr(C) POD and the slice holds
                // exactly n of them.
                unsafe { core::ptr::read_unaligned(idx[i * esz..].as_ptr() as *const ExpertEntry) }
            })
            .collect();

        let ne = h.shape.n_experts as usize;
        println!(
            "\nexpert index: {n} entries ({} layers x {ne} experts), {:.2} MB",
            n / ne.max(1),
            h.expert_index.len as f64 / 1e6
        );
        if let Some(e0) = entries.first() {
            println!(
                "  one expert: {} slices, {:.3} MB gathered",
                e0.slices.iter().filter(|s| s.len > 0).count(),
                e0.total_len() as f64 / 1e6
            );
        }

        // Every slice must lie inside the weights section, and one
        // layer's experts must tile each region without gap or overlap.
        let mut bad = 0usize;
        for e in &entries {
            for sl in e.slices.iter().filter(|s| s.len > 0) {
                if sl.offset + sl.len > h.weights.len {
                    bad += 1;
                }
            }
        }
        if bad > 0 {
            println!("\nFAIL: {bad} expert slices run past the weights section");
            std::process::exit(1);
        }
        if ne > 1 && entries.len() >= ne {
            // Check layer 0's gate weights tile contiguously.
            let mut end = entries[0].slices[0].offset;
            let mut gaps = 0;
            for e in &entries[..ne] {
                if e.slices[0].offset != end {
                    gaps += 1;
                }
                end = e.slices[0].offset + e.slices[0].len;
            }
            if gaps > 0 {
                println!("\nFAIL: {gaps} gaps or overlaps in layer 0's expert slices");
                std::process::exit(1);
            }
            println!("  layer 0's {ne} experts tile their region exactly");
        }
    } else {
        println!("\nexpert index: absent (dense model, or compiled before indexing)");
    }

    println!("artifact is well-formed");
}
