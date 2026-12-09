//! `zeruc` -- compile a checkpoint into a .zeru artifact.
//!
//! Two ways to name the output:
//!
//!   zeruc <model-dir> <out.zeru>   explicit path, writes exactly there
//!   zeruc <model-dir>              the store decides, and reuses a hit
//!
//! The second form is the one a benchmark or a server should use: the
//! artifact is keyed by its inputs and lives outside the checkout, so a
//! rebuild or a `cargo clean` does not cost 105 seconds and 17 GB.

use zeru_compile::store::{self, Key, Lock, Resolved, Store};
use zeru_compile::{arch_name_from_config, quant_from_config};
use zeru_compile::{Arch, Compiler};
use zeru_format::safetensors::SafeTensors;

/// Exit after releasing `lock`.
///
/// `std::process::exit` does not run destructors, so a bare exit on an
/// error path leaves the lock file behind and the next compile waits 30
/// minutes for a process that is already gone. Every failure exit after
/// the lock is taken goes through here.
fn die(lock: Option<Lock>, msg: &str) -> ! {
    drop(lock);
    eprintln!("{msg}");
    std::process::exit(1)
}

fn usage() -> ! {
    eprintln!("usage:");
    eprintln!("  zeruc <model-dir> [out.zeru] [max_seq]  compile (store-managed if no path)");
    eprintln!("  zeruc --list                            artifacts in the store");
    eprintln!("  zeruc --prune [--yes] [--keep N] [--free GB]");
    eprintln!("                                          remove unpinned artifacts");
    eprintln!("  zeruc --pin <file> | --unpin <file>     protect from prune");
    eprintln!();
    eprintln!("  --force   recompile even on a store hit");
    eprintln!("  ZERU_MODEL_DIR   where artifacts live");
    std::process::exit(2)
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| argv.iter().any(|a| a == f);

    if argv.is_empty() || has("-h") || has("--help") {
        usage()
    }

    match argv[0].as_str() {
        "--list" => return cmd_list(),
        "--prune" => return cmd_prune(&argv),
        "--pin" | "--unpin" => return cmd_pin(&argv),
        _ => {}
    }

    let force = has("--force");
    let pos: Vec<&String> = argv.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.is_empty() {
        usage()
    }

    let dir = pos[0].clone();
    let explicit_out = pos.get(1).map(|s| s.to_string());
    let max_seq: u32 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(8192);

    let cfg = std::fs::read_to_string(format!("{dir}/config.json")).unwrap_or_else(|e| {
        eprintln!("config.json: {e}");
        std::process::exit(1)
    });

    // Answer a store hit before touching the checkpoint. Opening it maps
    // every shard -- 13.6 s of kernel time for Qwen3 -- and a hit needs
    // none of it. The digest reads directory metadata only, so the key is
    // available without the mapping.
    //
    // The quantization half of the key comes from config.json rather than
    // from `Arch`, because deriving `Arch` is what requires the mapping.
    // If the two ever disagree the key is wrong, so they are asserted
    // against each other below, on the miss path where `Arch` exists.
    if explicit_out.is_none() && !force {
        if let Ok(store_dir) = Store::open() {
            if let Ok(src) = store::digest_dir(std::path::Path::new(&dir)) {
                let (bits, group_size) = quant_from_config(&cfg);
                let probe = Key {
                    source: src,
                    arch: arch_name_from_config(&cfg),
                    bits,
                    group_size,
                    max_seq,
                    format_version: zeru_format::header::FORMAT_VERSION,
                };
                if let Ok(Resolved::Hit(p)) = store_dir.resolve(&probe, false) {
                    let sz = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    println!("store: {}", store_dir.root().display());
                    println!("reusing {} ({:.2} GB)", p.display(), sz as f64 / 1e9);
                    println!("{}", p.display());
                    return;
                }
            }
        }
    }

    let st = SafeTensors::open_dir(&dir).unwrap_or_else(|e| {
        eprintln!("checkpoint: {e}");
        std::process::exit(1)
    });

    let arch = Arch::from_config(&cfg, &|name| st.info(name).is_some()).unwrap_or_else(|e| {
        eprintln!("architecture: {e}");
        std::process::exit(1)
    });

    println!(
        "model: {} ({} layers, d_model {}, {}/{} experts, vocab {})",
        arch.name, arch.n_layers, arch.d_model, arch.n_active, arch.n_experts, arch.vocab_size
    );
    println!(
        "  attention: {} heads / {} kv, head_dim {}{}",
        arch.n_heads,
        arch.n_kv_heads,
        arch.head_dim,
        if arch.behaviour.qk_norm {
            ", q/k norm"
        } else {
            ""
        }
    );
    println!("  quant: {}-bit, group {}", arch.bits, arch.group_size);
    println!("  norm_topk_prob: {}", arch.behaviour.norm_topk_prob);

    // Decide the destination before doing any work, so a store hit costs
    // nothing and a space failure happens before 105 seconds are spent.
    let (out, publish_from, _lock) = match &explicit_out {
        Some(p) => (p.clone(), None, None),
        None => {
            let st_dir = Store::open().unwrap_or_else(|e| {
                eprintln!("model dir: {e}");
                std::process::exit(1)
            });
            // The fast-path key above must name the same artifact this one
            // does, or a hit could serve the wrong file. Arch is
            // authoritative; if the config-derived guess differs, the
            // fast path is unsafe and must be corrected, not tolerated.
            let (cb, cg) = quant_from_config(&cfg);
            debug_assert_eq!(
                (cb, cg, arch_name_from_config(&cfg).as_str()),
                (arch.bits, arch.group_size, arch.name.as_str()),
                "store fast-path key disagrees with Arch"
            );
            let key = Key {
                source: store::digest_dir(std::path::Path::new(&dir)).unwrap_or_else(|e| {
                    eprintln!("digest {dir}: {e}");
                    std::process::exit(1)
                }),
                arch: arch.name.clone(),
                bits: arch.bits,
                group_size: arch.group_size,
                max_seq,
                format_version: zeru_format::header::FORMAT_VERSION,
            };
            println!("\nstore: {}", st_dir.root().display());

            match st_dir.resolve(&key, force).unwrap() {
                Resolved::Hit(p) => {
                    let sz = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    println!("reusing {} ({:.2} GB)", p.display(), sz as f64 / 1e9);
                    // The path on stdout is the contract: a caller does
                    // `ARTIFACT=$(zeruc model-dir | tail -1)`.
                    println!("{}", p.display());
                    return;
                }
                Resolved::Miss { temp, final_path } => {
                    // Take the lock, then look again: another process may
                    // have finished the same artifact while we waited.
                    let lk = Lock::acquire(&final_path, std::time::Duration::from_secs(1800))
                        .unwrap_or_else(|e| {
                            eprintln!("lock: {e}");
                            std::process::exit(1)
                        });
                    if !force {
                        if let Ok(Resolved::Hit(p)) = st_dir.resolve(&key, false) {
                            let sz = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                            println!(
                                "reusing {} ({:.2} GB, built by another process)",
                                p.display(),
                                sz as f64 / 1e9
                            );
                            println!("{}", p.display());
                            return;
                        }
                    }
                    (
                        temp.to_string_lossy().into_owned(),
                        Some((temp, final_path, st_dir)),
                        Some(lk),
                    )
                }
            }
        }
    };

    let mut lock = _lock;
    let t0 = std::time::Instant::now();
    let mut c = Compiler::new(&arch, &st);
    // The tokenizer goes in the artifact, so a server needs no Python
    // and no checkpoint directory beside it. A checkpoint without one,
    // or with a scheme we refuse, still compiles -- the artifact is
    // then usable with raw token ids, which is what every test did
    // before this existed.
    match zeru_compile::tokenizer::build(&dir) {
        Ok(t) => {
            println!("  tokenizer: {:.2} MB", t.len() as f64 / 1e6);
            c.set_tokenizer(t);
        }
        Err(e) => println!("  tokenizer: none ({e})"),
    }
    let ops = match c.build() {
        Ok(o) => o,
        Err(e) => die(lock.take(), &format!("build failed: {e}")),
    };

    println!(
        "\ntape: {} ops, tensor table: {} entries",
        ops.len(),
        c.tensors().len()
    );
    println!("weights: {:.2} GB", c.weights_len() as f64 / 1e9);

    // Preflight. The compile is about to write `weights_len` bytes; refuse
    // if that would fill the disk rather than discovering it at 95%.
    let target_dir = std::path::Path::new(&out)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."))
        .to_path_buf();
    match store::check_space(&target_dir, c.weights_len() as u64) {
        Ok(free) => println!("  disk: {:.1} GB free", free as f64 / 1e9),
        Err(e) => {
            let reclaimable = Store::open()
                .ok()
                .and_then(|st| {
                    let pins = st.pins();
                    st.list().ok().map(|items| {
                        items
                            .iter()
                            .filter(|(p, _, _)| {
                                !pins.contains(
                                    &p.file_name().unwrap().to_string_lossy().into_owned(),
                                )
                            })
                            .map(|(_, sz, _)| *sz)
                            .sum::<u64>()
                    })
                })
                .unwrap_or(0);
            let hint = if reclaimable > 0 {
                format!(
                    "\n  `zeruc --prune --free {:.1}` would reclaim {:.1} GB \
of unpinned artifacts",
                    reclaimable as f64 / 1e9,
                    reclaimable as f64 / 1e9
                )
            } else {
                "\n  nothing unpinned to prune; free space or set \
ZERU_MODEL_DIR to a larger volume"
                    .into()
            };
            die(lock.take(), &format!("\nrefusing to compile: {e}{hint}"))
        }
    }

    let h = match c.write(&out, &ops, max_seq) {
        Ok(h) => h,
        Err(e) => {
            // Remove the partial write before releasing the lock, so the
            // next holder never sees a half-written file.
            let _ = std::fs::remove_file(&out);
            die(lock.take(), &format!("write failed: {e}"))
        }
    };

    let sz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    println!(
        "\nwrote {:.2} GB in {:.1}s",
        sz as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  sections: plan@{} tape@{} table@{} weights@{}",
        h.memory_plan.offset, h.tape.offset, h.tensor_table.offset, h.weights.offset
    );

    // Validate and rename. Until this succeeds the artifact has a name no
    // reader looks for, so a crash above can never be mistaken for a hit.
    let final_name = match publish_from {
        Some((temp, final_path, store)) => {
            if let Err(e) = store.publish(&temp, &final_path) {
                let _ = std::fs::remove_file(&temp);
                die(lock.take(), &format!("publish failed: {e}"));
            }
            final_path.to_string_lossy().into_owned()
        }
        None => out.clone(),
    };
    println!("{final_name}");
}

fn cmd_list() {
    let s = Store::open().expect("model dir");
    let pins = s.pins();
    let items = s.list().expect("list");
    println!("{}", s.root().display());
    if items.is_empty() {
        println!("  (empty)");
        return;
    }
    let mut total = 0u64;
    for (p, sz, _) in &items {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let pinned = if pins.contains(&name) {
            " [pinned]"
        } else {
            ""
        };
        println!("  {:>8.2} GB  {name}{pinned}", *sz as f64 / 1e9);
        total += sz;
    }
    println!(
        "  {:>8.2} GB  total, {} artifacts",
        total as f64 / 1e9,
        items.len()
    );
}

fn cmd_prune(argv: &[String]) {
    let s = Store::open().expect("model dir");
    let yes = argv.iter().any(|a| a == "--yes");
    let keep: usize = argv
        .iter()
        .position(|a| a == "--keep")
        .and_then(|i| argv.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    // `--free N` is the question actually being asked: a compile needs
    // room and the store is holding artifacts it may no longer need.
    // Answering it as "which oldest unpinned artifacts free N GB" beats
    // making the user convert gigabytes into a count by hand.
    let free_gb: Option<f64> = argv
        .iter()
        .position(|a| a == "--free")
        .and_then(|i| argv.get(i + 1))
        .and_then(|v| v.parse().ok());

    let pins = s.pins();
    let items = s.list().expect("list");
    // Newest first, so `--keep N` keeps the N most recent.
    let doomed: Vec<_> = items
        .iter()
        .enumerate()
        .filter(|(i, (p, _, _))| {
            let n = p.file_name().unwrap().to_string_lossy().into_owned();
            *i >= keep && !pins.contains(&n)
        })
        .collect();

    if doomed.is_empty() {
        println!("nothing to prune ({} kept, {} pinned)", keep, pins.len());
        return;
    }
    // With `--free`, stop as soon as enough has been reclaimed: removing
    // more than asked is a surprise, and these cost minutes to rebuild.
    let doomed: Vec<_> = match free_gb {
        None => doomed,
        Some(gb) => {
            let want = (gb * 1e9) as u64;
            let mut acc = 0u64;
            let mut out = Vec::new();
            // Oldest first: the least recently used artifact is the one
            // least likely to be wanted again.
            for item in doomed.into_iter().rev() {
                if acc >= want {
                    break;
                }
                acc += item.1 .1;
                out.push(item);
            }
            out
        }
    };
    if doomed.is_empty() {
        println!("nothing to prune ({keep} kept, {} pinned)", pins.len());
        return;
    }

    let total: u64 = doomed.iter().map(|(_, (_, sz, _))| sz).sum();
    if let Some(gb) = free_gb {
        let got = total as f64 / 1e9;
        if got < gb {
            println!(
                "  only {got:.2} GB can be freed; {gb:.2} GB was asked for \
(the rest is pinned or inside --keep)"
            );
        }
    }
    for (_, (p, sz, _)) in &doomed {
        println!(
            "  {} {:>8.2} GB  {}",
            if yes { "removing" } else { "would remove" },
            *sz as f64 / 1e9,
            p.file_name().unwrap().to_string_lossy()
        );
    }
    println!("  {:.2} GB total", total as f64 / 1e9);
    if !yes {
        // Dry run is the default: this deletes things that cost minutes
        // to rebuild, so it should never happen as a surprise.
        println!("\ndry run. re-run with --yes to delete.");
        return;
    }
    for (_, (p, _, _)) in &doomed {
        std::fs::remove_file(p).unwrap_or_else(|e| eprintln!("  {}: {e}", p.display()));
    }
    println!("freed {:.2} GB", total as f64 / 1e9);
}

fn cmd_pin(argv: &[String]) {
    let s = Store::open().expect("model dir");
    let Some(name) = argv.get(1) else { usage() };
    // Accept a full path for convenience; the pin list holds bare names.
    let name = std::path::Path::new(name)
        .file_name()
        .unwrap_or(name.as_ref())
        .to_string_lossy()
        .into_owned();
    if argv[0] == "--pin" {
        s.pin(&name).expect("pin");
        println!("pinned {name}");
    } else {
        s.unpin(&name).expect("unpin");
        println!("unpinned {name}");
    }
}
