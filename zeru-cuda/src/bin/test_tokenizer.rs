//! Does the artifact's tokenizer round-trip text?
//!
//! Encode then decode must return the input. That is the check that
//! matters: a tokenizer that drops or reorders bytes produces a prompt
//! the model never saw, and the output looks like a model bug.

use zeru_cuda::Artifact;
use zeru_format::tokenizer::Tokenizer;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(path) = a.get(1) else {
        eprintln!("usage: test_tokenizer <artifact.zeru> [text]");
        std::process::exit(2);
    };

    let d = zeru_cuda::Device::new(0).expect("device");
    let art = Artifact::open(path, &d).expect("open");
    let sec = art.header().tokenizer;
    if sec.len == 0 {
        eprintln!("this artifact has no tokenizer section");
        std::process::exit(1);
    }
    let tok = Tokenizer::from_bytes(art.section(sec)).expect("parse tokenizer");
    println!("  vocab {} tokens", tok.vocab_size());

    let cases: Vec<String> = match a.get(2) {
        Some(t) => vec![t.clone()],
        None => [
            "Hello, how are you",
            "The quick brown fox jumps over the lazy dog.",
            "def main():\n    print(42)\n",
            "  leading and  double  spaces ",
            "unicode: café, naïve, 日本語",
            "numbers 1234567890 and punctuation!?;:",
            "",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
    };

    let mut failures = 0;
    for text in &cases {
        let ids = tok.encode(text);
        let back = tok.decode(&ids);
        let ok = back == *text;
        if !ok {
            failures += 1;
        }
        println!(
            "  {} {:>3} tokens  {:?}",
            if ok { "ok  " } else { "FAIL" },
            ids.len(),
            if text.len() > 42 { &text[..42] } else { text }
        );
        if a.get(2).is_some() {
            println!("       ids {ids:?}");
        }
        if !ok {
            println!("       got {back:?}");
        }
    }

    println!();
    if failures == 0 {
        println!("  all {} round-trip exactly", cases.len());
    } else {
        println!("  {failures} of {} failed", cases.len());
        std::process::exit(1);
    }
}
