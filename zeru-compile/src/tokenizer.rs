//! Read a HuggingFace `tokenizer.json` into the artifact's own format.
//!
//! Two BPE families are accepted. Both merge identically; they differ
//! only in how a token's bytes become text, so the family is read from
//! the declared decoder and recorded in the artifact:
//!
//!   - ByteLevel -- Qwen2, Qwen3, OLMoE, Gemma. Every byte has a
//!     printable character.
//!   - SentencePiece -- Llama, TinyLlama, Mistral. U+2581 stands for a
//!     space and `<0xNN>` for a byte with no token of its own.
//!
//! Anything else is refused rather than approximated: a tokenizer that
//! is subtly wrong produces fluent nonsense exactly like a wrong
//! kernel, and it would be blamed on the model.

use std::collections::HashMap;
use zeru_format::tokenizer::{TOK_MAGIC, TOK_VERSION};

/// Parse `tokenizer.json` and emit a `ZTOK` section.
pub fn build(dir: &str) -> Result<Vec<u8>, String> {
    let path = format!("{dir}/tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;

    let model = obj(&text, "\"model\"").ok_or("tokenizer.json has no \"model\"")?;
    let ty = string_field(model, "type").unwrap_or_default();
    if ty != "BPE" {
        return Err(format!(
            "tokenizer model is {ty:?}; only ByteLevel BPE is supported"
        ));
    }

    // vocab: {"token": id}. Ids are dense from 0, so the table is
    // built by position.
    // The decoder says which family this is. A ByteLevel decoder maps
    // every byte to a printable character; a Sequence decoder is the
    // SentencePiece chain (Replace U+2581, ByteFallback, Fuse, Strip).
    let dec = obj(&text, "\"decoder\"").unwrap_or("");
    let dty = string_field(dec, "type").unwrap_or_default();
    let family: u32 = match dty.as_str() {
        "ByteLevel" => 0,
        "Sequence" | "Metaspace" => 1,
        other => {
            return Err(format!(
                "tokenizer decoder is {other:?}; this build reads \
                 ByteLevel and SentencePiece"
            ))
        }
    };

    let vmap = obj(model, "\"vocab\"").ok_or("model has no vocab")?;
    let mut pairs: Vec<(String, u32)> = Vec::new();
    let mut max_id = 0u32;
    for (k, v) in string_u32_pairs(vmap) {
        max_id = max_id.max(v);
        pairs.push((k, v));
    }
    if pairs.is_empty() {
        return Err("vocab is empty".into());
    }
    let mut vocab: Vec<String> = vec![String::new(); max_id as usize + 1];
    let mut ids: HashMap<String, u32> = HashMap::with_capacity(pairs.len());
    for (k, v) in pairs {
        ids.insert(k.clone(), v);
        vocab[v as usize] = k;
    }

    // The post-processor's leading special tokens: Gemma and Llama
    // prepend a BOS to every sequence, Qwen prepends nothing. Reading
    // this matters -- Gemma without its BOS produces fluent-looking
    // degenerate text, which reads as a broken model.
    let mut prefix: Vec<u32> = Vec::new();
    if let Some(pp) = slice_between(&text, "\"post_processor\"", '{', '}') {
        if let Some(single) = slice_between(pp, "\"single\"", '[', ']') {
            // Take SpecialToken entries until the first Sequence: those
            // come before the text, anything after it does not.
            for item in split_objects(single) {
                if item.contains("\"Sequence\"") {
                    break;
                }
                if let Some(st) = slice_between(item, "\"SpecialToken\"", '{', '}') {
                    if let Some(id) = string_field(st, "id") {
                        if let Some(&tid) = ids.get(&id) {
                            prefix.push(tid);
                        }
                    }
                }
            }
        }
    }

    // merges: ["a b", ...] in rank order, or [["a","b"], ...].
    let merges = array_of_merges(model);
    let mut merge_ids: Vec<(u32, u32)> = Vec::with_capacity(merges.len());
    for (l, r) in merges {
        match (ids.get(&l), ids.get(&r)) {
            (Some(&a), Some(&b)) => merge_ids.push((a, b)),
            // A merge naming a token the vocab does not have cannot
            // fire; dropping it changes nothing and keeps the table
            // dense.
            _ => continue,
        }
    }

    // added_tokens: matched literally before any splitting.
    let mut special: Vec<(u32, String)> = Vec::new();
    if let Some(arr) = slice_between(&text, "\"added_tokens\"", '[', ']') {
        for item in split_objects(arr) {
            if let (Some(id), Some(c)) = (u32_field(item, "id"), string_field(item, "content")) {
                // `"special": false` marks an added token that is
                // ordinary text. Gemma spells one "</s>" at id 213,
                // and treating it as a control token makes it a stop
                // token -- every reply then comes back empty.
                if item.contains("\"special\": false") || item.contains("\"special\":false") {
                    continue;
                }
                special.push((id, c));
            }
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(TOK_MAGIC);
    out.extend_from_slice(&TOK_VERSION.to_le_bytes());
    out.extend_from_slice(&family.to_le_bytes());
    out.extend_from_slice(&(prefix.len() as u32).to_le_bytes());
    for id in &prefix {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
    out.extend_from_slice(&(merge_ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&(special.len() as u32).to_le_bytes());
    for t in &vocab {
        out.extend_from_slice(&(t.len() as u32).to_le_bytes());
        out.extend_from_slice(t.as_bytes());
    }
    for (a, b) in &merge_ids {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }
    for (id, c) in &special {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(c.as_bytes());
    }
    Ok(out)
}

// --- a small JSON reader -------------------------------------------
//
// tokenizer.json is large (Gemma's is 580k merges) but structurally
// simple, and pulling in a JSON crate would break the project's one
// standing rule. These helpers read exactly the shapes this file uses.

/// The object following `key`, as a slice including its braces.
fn obj<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    slice_between(s, key, '{', '}')
}

/// Slice from the first `open` after `key` to its matching `close`.
fn slice_between<'a>(s: &'a str, key: &str, open: char, close: char) -> Option<&'a str> {
    let k = s.find(key)?;
    let start = s[k..].find(open)? + k;
    let b = s.as_bytes();
    let (mut depth, mut i, mut in_str, mut esc) = (0i32, start, false, false);
    while i < b.len() {
        let c = b[i] as char;
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(&s[start..=i]);
            }
        }
        i += 1;
    }
    None
}

fn string_field(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let k = s.find(&pat)?;
    let rest = &s[k + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    if !tail.starts_with('"') {
        return None;
    }
    Some(unescape(&tail[1..])?.0)
}

fn u32_field(s: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\"");
    let k = s.find(&pat)?;
    let rest = &s[k + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    let end = tail.find(|ch: char| !ch.is_ascii_digit())?;
    tail[..end].parse().ok()
}

/// Read a JSON string body starting after its opening quote, returning
/// the unescaped value and how many bytes it consumed.
fn unescape(s: &str) -> Option<(String, usize)> {
    let b = s.as_bytes();
    let mut out = String::new();
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => return Some((out, i + 1)),
            b'\\' => {
                i += 1;
                match *b.get(i)? {
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    b'u' => {
                        let hex = s.get(i + 1..i + 5)?;
                        let cp = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(cp)?);
                        i += 4;
                    }
                    c => out.push(c as char),
                }
                i += 1;
            }
            _ => {
                // Copy one whole UTF-8 sequence.
                let len = utf8_len(b[i]);
                out.push_str(s.get(i..i + len)?);
                i += len;
            }
        }
    }
    None
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

/// All `"key": number` pairs in an object.
fn string_u32_pairs(s: &str) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        let Some((k, used)) = unescape(&s[i + 1..]) else {
            break;
        };
        i += 1 + used;
        let rest = &s[i..];
        let Some(c) = rest.find(':') else { break };
        let tail = rest[c + 1..].trim_start();
        let end = tail
            .find(|ch: char| !ch.is_ascii_digit())
            .unwrap_or(tail.len());
        if let Ok(v) = tail[..end].parse::<u32>() {
            out.push((k, v));
        }
        i += c + 1 + (rest[c + 1..].len() - tail.len()) + end;
    }
    out
}

/// The merges array, as (left, right) pairs.
fn array_of_merges(model: &str) -> Vec<(String, String)> {
    let Some(arr) = slice_between(model, "\"merges\"", '[', ']') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let b = arr.as_bytes();
    let mut i = 1usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                // "a b"
                let Some((s, used)) = unescape(&arr[i + 1..]) else {
                    break;
                };
                i += 1 + used;
                if let Some(sp) = s.find(' ') {
                    out.push((s[..sp].to_string(), s[sp + 1..].to_string()));
                }
            }
            b'[' => {
                // ["a", "b"]
                let Some(inner) = slice_between(&arr[i..], "[", '[', ']') else {
                    break;
                };
                let mut parts = Vec::new();
                let ib = inner.as_bytes();
                let mut j = 1usize;
                while j < ib.len() && parts.len() < 2 {
                    if ib[j] == b'"' {
                        let Some((s, used)) = unescape(&inner[j + 1..]) else {
                            break;
                        };
                        parts.push(s);
                        j += 1 + used;
                    } else {
                        j += 1;
                    }
                }
                if parts.len() == 2 {
                    out.push((parts[0].clone(), parts[1].clone()));
                }
                i += inner.len();
            }
            _ => i += 1,
        }
    }
    out
}

/// Split a JSON array of objects into its elements.
fn split_objects(arr: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(k) = arr[i..].find('{') {
        let start = i + k;
        let Some(o) = slice_between(&arr[start..], "{", '{', '}') else {
            break;
        };
        out.push(o);
        i = start + o.len();
    }
    out
}
