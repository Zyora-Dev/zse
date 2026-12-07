//! Report a decode timeline from an nsys CSV export.
//!
//! Replaces the hand-rolled profiler, which timed each kernel in its own
//! loop with its own sync and so charged every call a full launch-and-sync
//! round trip. It overstated attention by 4.4x and sent two target choices
//! at the wrong kernel.
//!
//! Every percentage names its denominator. Share of kernel-active time and
//! share of elapsed time differ by the idle fraction, which was 12.1% in
//! the reference trace -- enough to change a decision.
//!
//! Produce the input with:
//!   nsys profile -o t --trace=cuda ./run model.zeru <ids> <n>
//!   QdstrmImporter -i t.qdstrm -o t.nsys-rep      # if nsys cannot find it
//!   nsys stats --report gputrace --format csv -o t t.nsys-rep

use std::collections::BTreeMap;

#[derive(Default)]
struct Kern {
    n: u64,
    total_ns: u64,
    grid: String,
    block: String,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: trace_report <gputrace.csv> [tokens_generated]");
        eprintln!();
        eprintln!("  nsys stats --report gputrace --format csv -o t t.nsys-rep");
        eprintln!("  trace_report t_gputrace.csv 51");
        std::process::exit(2);
    }
    let tokens: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);

    let text = std::fs::read_to_string(&a[1])
        .unwrap_or_else(|e| { eprintln!("read {}: {e}", a[1]); std::process::exit(1) });
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let col = |name: &str| header.iter().position(|h| h.trim() == name);

    let (c_start, c_dur, c_name) = match (col("Start (ns)"), col("Duration (ns)"), col("Name")) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => { eprintln!("unexpected CSV header: {header:?}"); std::process::exit(1) }
    };
    let c_grid = col("GrdX");
    let c_blk = col("BlkX");

    let mut kernels: BTreeMap<String, Kern> = BTreeMap::new();
    let mut ivs: Vec<(u64, u64)> = Vec::new();

    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() <= c_name { continue; }
        let name = f[c_name].trim().to_string();
        // Memory operations have no grid; they are not kernels.
        if name.starts_with("[CUDA") { continue; }
        let (Ok(s), Ok(d)) = (f[c_start].trim().parse::<u64>(),
                              f[c_dur].trim().parse::<u64>()) else { continue };
        ivs.push((s, s + d));
        let k = kernels.entry(name).or_default();
        k.n += 1;
        k.total_ns += d;
        if k.grid.is_empty() {
            if let (Some(g), Some(b)) = (c_grid, c_blk) {
                if f.len() > g + 2 && f.len() > b + 2 {
                    k.grid = format!("{}x{}x{}",
                        f[g].trim(), f[g+1].trim(), f[g+2].trim());
                    k.block = format!("{}x{}x{}",
                        f[b].trim(), f[b+1].trim(), f[b+2].trim());
                }
            }
        }
    }

    if ivs.is_empty() {
        eprintln!("no kernels found in {}", a[1]);
        std::process::exit(1);
    }
    ivs.sort_unstable();

    let sum_ns: u64 = kernels.values().map(|k| k.total_ns).sum();
    let mut union_ns = 0u64;
    let (mut cs, mut ce) = ivs[0];
    for &(s, e) in &ivs[1..] {
        if s > ce { union_ns += ce - cs; cs = s; ce = e; }
        else if e > ce { ce = e; }
    }
    union_ns += ce - cs;
    let span_ns = ivs.iter().map(|&(_, e)| e).max().unwrap() - ivs[0].0;
    let idle_ns = span_ns.saturating_sub(union_ns);

    let ms = |n: u64| n as f64 / 1e6;
    println!("TIMELINE");
    println!("  kernels launched        {:>12}", ivs.len());
    println!("  sum of kernel durations {:>12.2} ms", ms(sum_ns));
    println!("  kernel-active (union)   {:>12.2} ms", ms(union_ns));
    println!("  first-to-last span      {:>12.2} ms", ms(span_ns));
    println!("  idle within span        {:>12.2} ms  ({:.1}% of elapsed)",
             ms(idle_ns), idle_ns as f64 / span_ns as f64 * 100.0);
    println!("  overlap factor          {:>12.2}x", sum_ns as f64 / union_ns as f64);
    println!();
    println!("  per token ({tokens:.0} tokens)");
    println!("    kernel-active         {:>12.3} ms", ms(union_ns) / tokens);
    println!("    elapsed (span)        {:>12.3} ms", ms(span_ns) / tokens);
    println!("    launches              {:>12.0}", ivs.len() as f64 / tokens);
    println!();

    let mut v: Vec<(&String, &Kern)> = kernels.iter().collect();
    v.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns));

    println!("PER KERNEL");
    println!("  {:<24} {:>7} {:>9} {:>8} {:>8} {:>9} {:>12}",
             "kernel", "n/token", "us/token", "avg us", "% active", "% elapsed", "grid x blk");
    println!("  {:-<24} {:->7} {:->9} {:->8} {:->8} {:->9} {:->12}",
             "", "", "", "", "", "", "");
    for (name, k) in &v {
        println!("  {:<24} {:>7.0} {:>9.1} {:>8.2} {:>7.1}% {:>8.1}%  {} {}",
                 &name[..name.len().min(24)],
                 k.n as f64 / tokens,
                 k.total_ns as f64 / 1e3 / tokens,
                 k.total_ns as f64 / 1e3 / k.n as f64,
                 k.total_ns as f64 / union_ns as f64 * 100.0,
                 k.total_ns as f64 / span_ns as f64 * 100.0,
                 k.grid, k.block);
    }

    let group = |pat: &[&str]| -> u64 {
        v.iter().filter(|(n, _)| pat.iter().any(|p| n.contains(p)))
            .map(|(_, k)| k.total_ns).sum()
    };
    println!();
    println!("GROUPED   ms/token    % kernel-active / % elapsed");
    for (label, ns) in [
        ("matvec", group(&["q4_matvec"])),
        ("moe", group(&["moe_"])),
        ("attention", group(&["attention"])),
        ("rmsnorm", group(&["rmsnorm"])),
        ("router", group(&["router"])),
    ] {
        println!("  {:<12} {:>8.3}      {:>5.1}% / {:>5.1}%",
                 label, ns as f64 / 1e6 / tokens,
                 ns as f64 / union_ns as f64 * 100.0,
                 ns as f64 / span_ns as f64 * 100.0);
    }
}
