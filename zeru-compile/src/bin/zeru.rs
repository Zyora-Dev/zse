//! One command in front of the engine.
//!
//! The pieces already existed -- `zeruc` compiles, `serve` serves,
//! `run` generates, `inspect` validates, `plan` decides -- but a user
//! had to know which of twenty binaries to invoke and paste a full
//! artifact path at each one. This resolves a short name against the
//! store and dispatches:
//!
//! ```text
//!   zeru                      what is here, and what it can do
//!   zeru ls                   artifacts, with size and architecture
//!   zeru get <repo>           fetch a checkpoint from HuggingFace
//!   zeru build <dir>          compile a checkpoint into an artifact
//!   zeru serve <name>         serve it over HTTP
//!   zeru chat <name>          one prompt, one answer
//!   zeru show <name>          what is inside the artifact
//!   zeru rm <name>            delete an artifact
//! ```
//!
//! A name is any unambiguous prefix: `zeru serve mistral` finds
//! `mistral-4b-g64-s8192-v3-0f64...zeru`. Ambiguity is reported with
//! the candidates rather than resolved by guessing, because serving
//! the wrong model is a quiet failure.

use std::path::{Path, PathBuf};
use std::process::Command;
use zeru_compile::store::Store;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if argv.is_empty() { &[][..] } else { &argv[1..] };

    match cmd {
        "" | "-h" | "--help" | "help" => overview(),
        "ls" | "list" => cmd_ls(),
        "get" | "pull" => cmd_get(rest),
        "build" | "compile" => cmd_build(rest),
        "serve" => cmd_serve(rest),
        "chat" | "run" => cmd_chat(rest),
        "show" | "inspect" => cmd_show(rest),
        "rm" | "delete" => cmd_rm(rest),
        other => {
            eprintln!("zeru: no command '{other}'");
            eprintln!("try `zeru` for what is available");
            std::process::exit(2);
        }
    }
}

// --- the opening screen ------------------------------------------------

fn overview() {
    let bar = "─".repeat(62);
    println!("\x1b[1mzeru\x1b[0m — an inference engine with no dependencies");
    println!("{bar}");

    match Store::open() {
        Ok(s) => {
            let items = s.list().unwrap_or_default();
            if items.is_empty() {
                println!("  no models yet");
                println!();
                println!("  start with:  \x1b[1mzeru get Qwen/Qwen2.5-0.5B-Instruct\x1b[0m");
            } else {
                let total: u64 = items.iter().map(|(_, sz, _)| sz).sum();
                println!(
                    "  \x1b[1m{}\x1b[0m model{} ready, {:.2} GB",
                    items.len(),
                    if items.len() == 1 { "" } else { "s" },
                    total as f64 / 1e9
                );
                for (p, sz, _) in items.iter().take(4) {
                    let m = Model::of(p, *sz);
                    println!("    {:<20} {:>9}  {}", m.short, m.size(), m.tag);
                }
                if items.len() > 4 {
                    println!("    … {} more, see `zeru ls`", items.len() - 4);
                }
            }
        }
        Err(e) => println!("  store unavailable: {e}"),
    }

    println!("{bar}");
    for (c, what) in [
        ("ls", "what is on this machine"),
        ("get <repo>", "fetch a checkpoint from HuggingFace"),
        ("build <dir>", "compile a checkpoint into an artifact"),
        ("serve <name>", "serve it on :8080, OpenAI-compatible"),
        ("chat <name>", "one prompt, one answer"),
        ("show <name>", "what is inside an artifact"),
        ("rm <name>", "delete an artifact"),
    ] {
        println!("  \x1b[1m{c:<14}\x1b[0m {what}");
    }
    println!();
    println!("  a <name> is any unambiguous prefix: `zeru serve mistral`");
}

// --- a model in the store ----------------------------------------------

struct Model {
    path: PathBuf,
    /// The file as it sits in the store.
    file: String,
    /// What a person reads: architecture and quantisation.
    short: String,
    /// Six characters of hash, for when two builds are otherwise alike.
    tag: String,
    arch: String,
    quant: String,
    bytes: u64,
}

impl Model {
    fn of(p: &Path, bytes: u64) -> Model {
        let file = p.file_name().unwrap().to_string_lossy().into_owned();
        // `<arch>-<bits>b-g<group>-s<seq>-v<ver>-<hash>.zeru`. The hash
        // exists so two builds of the same model cannot collide; it is
        // not what a person recognises, so it is dropped from display
        // and the architecture plus quantisation is shown instead.
        let parts: Vec<&str> = file.trim_end_matches(".zeru").split('-').collect();
        let arch = parts.first().copied().unwrap_or("?").to_string();
        let quant = parts
            .iter()
            .skip(1)
            .take(2)
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        // Enough hash to disambiguate when two builds share everything
        // else -- six characters, the length git uses for the same job.
        let tag = parts.last().copied().unwrap_or("");
        let short = format!("{arch} {quant}");
        Model {
            path: p.to_path_buf(),
            file: file.clone(),
            short,
            tag: tag.chars().take(6).collect(),
            arch,
            quant,
            bytes,
        }
    }

    fn size(&self) -> String {
        format!("{:.2} GB", self.bytes as f64 / 1e9)
    }
}

/// Every artifact in the store.
fn models() -> Vec<Model> {
    let Ok(s) = Store::open() else {
        return Vec::new();
    };
    s.list()
        .unwrap_or_default()
        .iter()
        .map(|(p, sz, _)| Model::of(p, *sz))
        .collect()
}

/// Resolve a user's name to exactly one artifact.
///
/// A prefix of the file name, or of the architecture, is enough. Two
/// matches is an error rather than a choice: serving the wrong model
/// produces fluent output and no complaint, so the cost of guessing is
/// much higher than the cost of asking again.
fn resolve(name: &str) -> PathBuf {
    // An explicit path wins, so scripts keep working.
    let direct = Path::new(name);
    if direct.exists() {
        return direct.to_path_buf();
    }

    let all = models();
    let hits: Vec<&Model> = all
        .iter()
        .filter(|m| m.arch.starts_with(name) || m.file.starts_with(name) || m.tag.starts_with(name))
        .collect();

    match hits.len() {
        1 => hits[0].path.clone(),
        0 => {
            eprintln!("zeru: no model matching '{name}'");
            if all.is_empty() {
                eprintln!("  nothing in the store; try `zeru get <repo>`");
            } else {
                eprintln!("  have: {}", names(&all));
            }
            std::process::exit(1);
        }
        _ => {
            eprintln!("zeru: '{name}' matches {} models:", hits.len());
            for m in &hits {
                eprintln!("  {:<12} {:<8} {}", m.arch, m.quant, m.tag);
            }
            eprintln!("  name one by its id, e.g. `zeru serve {}`", hits[0].tag);
            std::process::exit(1);
        }
    }
}

fn names(all: &[Model]) -> String {
    let mut v: Vec<&str> = all.iter().map(|m| m.arch.as_str()).collect();
    v.sort_unstable();
    v.dedup();
    v.join(", ")
}

// --- commands ----------------------------------------------------------

fn cmd_ls() {
    let all = models();
    if all.is_empty() {
        println!("no models. `zeru get <repo>` to fetch one.");
        return;
    }
    println!("  {:<12} {:<8} {:>9}  {}", "MODEL", "QUANT", "SIZE", "ID");
    let mut total = 0u64;
    for m in &all {
        println!("  {:<12} {:<8} {:>9}  {}", m.arch, m.quant, m.size(), m.tag);
        total += m.bytes;
    }
    println!("  {:-<64}", "");
    println!(
        "  {} model{}, {:.2} GB",
        all.len(),
        if all.len() == 1 { "" } else { "s" },
        total as f64 / 1e9
    );
}

fn cmd_get(args: &[String]) {
    let Some(repo) = args.first() else {
        eprintln!("usage: zeru get <org/model>");
        eprintln!("  e.g. zeru get Qwen/Qwen2.5-0.5B-Instruct");
        std::process::exit(2);
    };
    let dir = format!(
        "model-{}",
        repo.rsplit('/').next().unwrap_or(repo).to_lowercase()
    );
    println!("fetching {repo} into {dir}/");

    // curl rather than a hand-rolled client: HuggingFace redirects to a
    // CDN, and getting redirects, resume and retry wrong leaves a
    // truncated shard that compiles into a corrupt artifact. The
    // zero-dependency rule is about the engine, not about reimplementing
    // a download tool that every machine already has.
    std::fs::create_dir_all(&dir).ok();
    let base = format!("https://huggingface.co/{repo}/resolve/main");

    for f in ["config.json", "tokenizer.json"] {
        if !fetch(&base, &dir, f) {
            eprintln!("  {f}: not found (gated repo, or wrong name?)");
            std::process::exit(1);
        }
    }

    // One file, or an index naming the shards.
    if !fetch(&base, &dir, "model.safetensors") {
        if !fetch(&base, &dir, "model.safetensors.index.json") {
            eprintln!("  no model.safetensors and no shard index");
            std::process::exit(1);
        }
        let idx = std::fs::read_to_string(format!("{dir}/model.safetensors.index.json"))
            .unwrap_or_default();
        let mut shards: Vec<String> = idx
            .split('"')
            .filter(|s| s.ends_with(".safetensors"))
            .map(|s| s.to_string())
            .collect();
        shards.sort();
        shards.dedup();
        println!("  {} shards", shards.len());
        for s in &shards {
            if !fetch(&base, &dir, s) {
                eprintln!("  {s}: failed");
                std::process::exit(1);
            }
        }
    }

    println!();
    println!("  next: \x1b[1mzeru build {dir}\x1b[0m");
}

/// One file, skipped when already complete. Returns false on 404.
fn fetch(base: &str, dir: &str, file: &str) -> bool {
    let out = format!("{dir}/{file}");
    let url = format!("{base}/{file}");
    let have = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);

    // What the server says the file is. A non-zero local file is not
    // the same as a complete one: an interrupted download leaves a
    // valid prefix, and "have it" on a 104 MB piece of a 950 MB
    // checkpoint sent a truncated model to the compiler, which caught
    // it only because a tensor ran past the end of the data.
    let want = Command::new("curl")
        .args(["-sIL", &url])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                .next_back()
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .unwrap_or(0);

    if have > 0 && want > 0 && have == want {
        println!("  {file:<42} have it");
        return true;
    }
    if have > 0 && want > 0 {
        println!(
            "  {file:<42} resuming at {:.0}%",
            100.0 * have as f64 / want as f64
        );
    } else {
        print!("  {file:<42} ");
    }
    use std::io::Write;
    std::io::stdout().flush().ok();

    // -C - resumes a partial file rather than starting over.
    let ok = Command::new("curl")
        .args(["-sfL", "--retry", "3", "-C", "-", "-o", &out, &url])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    // A successful curl that produced the wrong number of bytes is
    // still a failure, and saying so here is far cheaper than a
    // confusing error out of the compiler later.
    let got = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    if ok && want > 0 && got != want {
        println!("short: {got} of {want} bytes");
        return false;
    }

    if ok {
        let sz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        println!("{:.1} MB", sz as f64 / 1e6);
    } else {
        std::fs::remove_file(&out).ok();
        println!("—");
    }
    ok
}

fn cmd_build(args: &[String]) {
    let Some(dir) = args.first() else {
        eprintln!("usage: zeru build <model-dir> [--group N]");
        std::process::exit(2);
    };
    let mut c = Command::new(sibling("zeruc"));
    c.arg(dir);
    // --group selects the quantisation group: smaller is more accurate
    // and slightly larger. Measured at 8.07% relative error for 32
    // against 9.38% for 64 on Qwen2.5.
    if let Some(i) = args.iter().position(|a| a == "--group") {
        if let Some(g) = args.get(i + 1) {
            c.env("ZERU_GROUP", g);
        }
    }
    exec(c);
}

fn cmd_serve(args: &[String]) {
    let Some(name) = args.first() else {
        eprintln!("usage: zeru serve <name> [--port N] [--batch N]");
        std::process::exit(2);
    };
    let art = resolve(name);
    let port = flag(args, "--port").unwrap_or_else(|| "8080".into());
    let batch = flag(args, "--batch").unwrap_or_else(|| "8".into());

    println!("serving {}", art.file_name().unwrap().to_string_lossy());
    println!("  http://127.0.0.1:{port}/v1/chat/completions");
    println!("  http://127.0.0.1:{port}/v1/completions");
    println!();

    let mut c = Command::new(sibling("serve"));
    c.arg(&art).args(["--port", &port, "--batch", &batch]);
    exec(c);
}

fn cmd_chat(args: &[String]) {
    let Some(name) = args.first() else {
        eprintln!("usage: zeru chat <name> [prompt...]");
        std::process::exit(2);
    };
    let art = resolve(name);
    // Drop each flag AND the value that follows it. Filtering only on
    // the leading `--` left the value behind, so `--tokens 12` put a
    // bare "12" into the prompt: the model then answered a question
    // nobody asked, fluently, which is the hardest kind of wrong to
    // notice.
    let mut words: Vec<String> = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        if a.starts_with("--") {
            it.next();
        } else {
            words.push(a.clone());
        }
    }
    let prompt = words.join(" ");
    if prompt.is_empty() {
        eprintln!("usage: zeru chat <name> <prompt>");
        std::process::exit(2);
    }
    let n = flag(args, "--tokens").unwrap_or_else(|| "64".into());

    // Through the HTTP surface rather than the benchmark path: the
    // benchmark prints token ids, which is the right output for
    // checking that two engines agree and the wrong output for a
    // person. The server decodes.
    let port = "8731";
    let mut child = match Command::new(sibling("serve"))
        .arg(&art)
        .args(["--port", port, "--batch", "1"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            no_engine(e);
        }
    };

    // Loading takes as long as the artifact is large -- 17 GB is
    // minutes, not seconds -- so wait on the port rather than on a
    // fixed number of attempts, and say what is happening. A silent
    // five-minute pause is indistinguishable from a hang.
    // /v1/chat/completions, not /v1/completions: the chat endpoint
    // wraps the prompt in the model's own template, which is what makes
    // an instruction-tuned model ANSWER rather than continue the text.
    // Asking Gemma "Name one colour." through the raw completion
    // endpoint returned "What is the name of the largest country in the
    // world" -- a plausible next sentence, and not a reply.
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = format!(
        "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"max_tokens\":{n}}}",
        json_string(&prompt)
    );
    let sz = std::fs::metadata(&art).map(|m| m.len()).unwrap_or(0);
    eprint!("loading {:.1} GB ", sz as f64 / 1e9);
    use std::io::Write;
    std::io::stderr().flush().ok();

    let mut out = String::new();
    let start = std::time::Instant::now();
    // Ten minutes: a 17 GB MoE artifact is the worst case here.
    while start.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if start.elapsed().as_millis() % 4000 < 600 {
            eprint!(".");
            std::io::stderr().flush().ok();
        }
        let r = Command::new("curl")
            .args([
                "-s",
                "-m",
                "600",
                &url,
                "-H",
                "Content-Type: application/json",
                "-d",
                &body,
            ])
            .output();
        if let Ok(o) = r {
            let s = String::from_utf8_lossy(&o.stdout);
            // The chat endpoint returns the reply under
            // message.content, where the completion endpoint used
            // "text". A reply may legitimately be empty, so break on
            // the FIELD being present, not on it being non-empty.
            if let Some(t) = field(&s, "\"content\":") {
                out = t;
                break;
            }
        }
    }
    eprintln!();
    child.kill().ok();
    child.wait().ok();

    if out.is_empty() {
        eprintln!("zeru: no reply from the engine");
        std::process::exit(1);
    }
    // A chat reply stands on its own; echoing the prompt back in front
    // of it was right for raw completion, where the model continues the
    // text, and reads as the model repeating the question here.
    //
    // Stop sequences are tokens, so a template's end-of-turn marker can
    // arrive as trailing text rather than as a stop id. Trim the ones
    // our templates emit so the terminal shows the answer alone.
    let mut reply = out.trim().to_string();
    for marker in ["<end_of_turn>", "<|im_end|>", "</s>", "<|endoftext|>", "<eos>"] {
        if let Some(i) = reply.find(marker) {
            reply.truncate(i);
        }
    }
    println!("\x1b[1m{}\x1b[0m", reply.trim_end());
}

/// A JSON string literal, with the escapes a prompt can contain.
fn json_string(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The string value following `key` in a JSON reply.
fn field(body: &str, key: &str) -> Option<String> {
    let i = body.find(key)? + key.len();
    let rest = body[i..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut it = rest.chars();
    while let Some(c) = it.next() {
        match c {
            '"' => return Some(out),
            '\\' => match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('u') => {
                    let h: String = it.by_ref().take(4).collect();
                    if let Ok(v) = u32::from_str_radix(&h, 16) {
                        if let Some(c) = char::from_u32(v) {
                            out.push(c);
                        }
                    }
                }
                Some(c) => out.push(c),
                None => break,
            },
            c => out.push(c),
        }
    }
    None
}

fn cmd_show(args: &[String]) {
    let Some(name) = args.first() else {
        eprintln!("usage: zeru show <name>");
        std::process::exit(2);
    };
    let mut c = Command::new(sibling("inspect"));
    c.arg(resolve(name));
    exec(c);
}

fn cmd_rm(args: &[String]) {
    let Some(name) = args.first() else {
        eprintln!("usage: zeru rm <name> [--yes]");
        std::process::exit(2);
    };
    let art = resolve(name);
    let sz = std::fs::metadata(&art).map(|m| m.len()).unwrap_or(0);
    let file = art.file_name().unwrap().to_string_lossy().into_owned();

    // Deleting an artifact costs a recompile, which for a 30B model is
    // minutes. Ask unless told not to.
    if !args.iter().any(|a| a == "--yes" || a == "-y") {
        println!("delete {file} ({:.2} GB)?", sz as f64 / 1e9);
        println!("  the checkpoint stays; this is the compiled artifact");
        print!("  type yes to confirm: ");
        use std::io::Write;
        std::io::stdout().flush().ok();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).ok();
        if line.trim() != "yes" {
            println!("  left alone");
            return;
        }
    }
    match std::fs::remove_file(&art) {
        Ok(()) => println!("removed {file}"),
        Err(e) => {
            eprintln!("zeru: {e}");
            std::process::exit(1);
        }
    }
}

// --- helpers -----------------------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// Why there is no `serve` beside us, and what to do about it.
///
/// `zeru`, `zeruc` and the quantiser are plain Rust and build
/// anywhere. The engine is not: `serve` lives in `zeru-cuda` and
/// needs the CUDA driver, so on a machine without one the compile and
/// store half of this CLI works and inference does not. Saying "No
/// such file or directory" leaves a user to guess which file.
fn no_engine(e: std::io::Error) -> ! {
    eprintln!("zeru: the inference engine is not built here ({e})");
    eprintln!();
    eprintln!("  `get`, `build`, `ls` and `show` need no GPU and work.");
    eprintln!("  `chat` and `serve` need `serve`, which is in zeru-cuda");
    eprintln!("  and needs an NVIDIA GPU with the CUDA driver.");
    eprintln!();
    eprintln!("  on a CUDA host:");
    eprintln!("    cp Cargo-linux.toml Cargo.toml && cargo build --release");
    eprintln!();
    eprintln!("  the artifact you built here is portable -- copy it to a");
    eprintln!("  CUDA host's store and serve it there.");
    std::process::exit(1)
}

/// A sibling binary, so `zeru` works from a target directory without
/// anything being on PATH.
fn sibling(name: &str) -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(name)))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(name))
}

/// Replace this process with the engine, so signals and streaming
/// output behave as if it had been invoked directly.
fn exec(mut c: Command) {
    match c.status() {
        Ok(s) => std::process::exit(s.code().unwrap_or(0)),
        Err(e) => {
            let prog = c.get_program().to_string_lossy().into_owned();
            if prog.ends_with("serve") || prog.ends_with("run") {
                no_engine(e);
            }
            eprintln!("zeru: cannot run {prog}: {e}");
            eprintln!("  build the workspace first: cargo build --release");
            std::process::exit(1);
        }
    }
}
