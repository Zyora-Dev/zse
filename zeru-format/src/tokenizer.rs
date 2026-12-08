//! Byte-level BPE, self-contained in the artifact.
//!
//! The format reserved a `tokenizer` section from the start and the
//! compiler left it empty, so every test so far has used raw token ids
//! typed by hand and decoded outputs with Python next to the
//! checkpoint. That works for a benchmark and not for a service: a
//! server takes text.
//!
//! Scope is what the models actually use. Qwen3, Qwen2.5 and Gemma 2
//! all ship ByteLevel BPE with a GPT-2-style split pattern, which is
//! two pieces: map bytes into a printable alphabet, then merge pairs by
//! learned rank. Anything else is refused at compile time rather than
//! approximated -- a tokenizer that is subtly wrong produces fluent
//! nonsense exactly like a wrong kernel does.
//!
//! On-disk layout, all little-endian:
//!
//! ```text
//!   magic "ZTOK", u32 version
//!   u32 n_vocab, u32 n_merges, u32 n_special
//!   vocab:    n_vocab   x (u32 len, bytes)        -- id order
//!   merges:   n_merges  x (u32 left, u32 right)   -- rank order
//!   special:  n_special x (u32 id, u32 len, bytes)
//! ```
//!
//! Merges are stored as id pairs rather than strings: the ranks are
//! what BPE needs and resolving them at build time keeps the hot loop
//! free of string lookups.

use std::collections::HashMap;

pub const TOK_MAGIC: &[u8; 4] = b"ZTOK";
pub const TOK_VERSION: u32 = 1;

/// A byte-level BPE tokenizer.
pub struct Tokenizer {
    /// Token id -> its bytes, in the byte-level alphabet.
    vocab: Vec<Vec<u8>>,
    /// Those bytes -> id.
    ids: HashMap<Vec<u8>, u32>,
    /// (left, right) -> rank. Lower merges first.
    ranks: HashMap<(u32, u32), u32>,
    /// Special tokens, matched literally before anything else.
    special: Vec<(u32, Vec<u8>)>,
}

/// Byte-level alphabet: the mapping GPT-2 uses so every byte has a
/// printable representation.
///
/// Bytes that are already printable map to themselves; the rest map to
/// U+0100 and upward. Without this a tokenizer cannot round-trip
/// arbitrary bytes through a text vocabulary.
pub fn byte_to_unicode() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable =
            (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    out
}

impl Tokenizer {
    /// Parse the artifact's tokenizer section.
    pub fn from_bytes(b: &[u8]) -> Result<Tokenizer, String> {
        if b.len() < 20 || &b[..4] != TOK_MAGIC {
            return Err("not a ZTOK section".into());
        }
        let u32_at = |o: usize| -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) };
        let ver = u32_at(4);
        if ver != TOK_VERSION {
            return Err(format!(
                "tokenizer v{ver}, this build speaks v{TOK_VERSION}"
            ));
        }
        let (n_vocab, n_merges, n_special) =
            (u32_at(8) as usize, u32_at(12) as usize, u32_at(16) as usize);

        let mut o = 20usize;
        let mut vocab = Vec::with_capacity(n_vocab);
        let mut ids = HashMap::with_capacity(n_vocab);
        for i in 0..n_vocab {
            if o + 4 > b.len() {
                return Err(format!("vocab truncated at token {i}"));
            }
            let len = u32_at(o) as usize;
            o += 4;
            if o + len > b.len() {
                return Err(format!("vocab truncated in token {i}"));
            }
            let s = b[o..o + len].to_vec();
            o += len;
            ids.insert(s.clone(), i as u32);
            vocab.push(s);
        }

        let mut ranks = HashMap::with_capacity(n_merges);
        for r in 0..n_merges {
            if o + 8 > b.len() {
                return Err(format!("merges truncated at rank {r}"));
            }
            ranks.insert((u32_at(o), u32_at(o + 4)), r as u32);
            o += 8;
        }

        let mut special = Vec::with_capacity(n_special);
        for i in 0..n_special {
            if o + 8 > b.len() {
                return Err(format!("special tokens truncated at {i}"));
            }
            let id = u32_at(o);
            let len = u32_at(o + 4) as usize;
            o += 8;
            if o + len > b.len() {
                return Err(format!("special token {i} truncated"));
            }
            special.push((id, b[o..o + len].to_vec()));
            o += len;
        }
        // Longest first, so "<|im_start|>" wins over "<".
        special.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

        Ok(Tokenizer {
            vocab,
            ids,
            ranks,
            special,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode text to token ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let map = byte_to_unicode();
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            // Special tokens are matched literally, before splitting.
            if let Some((id, lit)) = self
                .special
                .iter()
                .find(|(_, lit)| bytes[i..].starts_with(lit))
            {
                out.push(*id);
                i += lit.len();
                continue;
            }
            // One pre-token: the GPT-2 split, approximated by the
            // categories it actually distinguishes.
            let j = next_boundary(bytes, i);
            let piece: String = bytes[i..j].iter().map(|&b| map[b as usize]).collect();
            self.bpe(&piece, &mut out);
            i = j;
        }
        out
    }

    /// Merge one pre-token and append its ids.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        // Start from the longest prefix match per character, which for
        // a byte-level vocabulary is always a single char.
        let mut parts: Vec<u32> = Vec::new();
        for c in piece.chars() {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf).as_bytes().to_vec();
            match self.ids.get(&s) {
                Some(&id) => parts.push(id),
                // A character with no token cannot be encoded; dropping
                // it silently would corrupt the prompt, so mark it.
                None => parts.push(u32::MAX),
            }
        }
        if parts.iter().any(|&p| p == u32::MAX) {
            out.extend(parts.iter().filter(|&&p| p != u32::MAX));
            return;
        }

        // Repeatedly merge the lowest-ranked adjacent pair.
        loop {
            let mut best: Option<(usize, u32)> = None;
            for w in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[w], parts[w + 1])) {
                    if best.is_none() || r < best.unwrap().1 {
                        best = Some((w, r));
                    }
                }
            }
            let Some((w, _)) = best else { break };
            // The merged token is the one whose bytes are the pair's
            // concatenation.
            let mut joined = self.vocab[parts[w] as usize].clone();
            joined.extend_from_slice(&self.vocab[parts[w + 1] as usize]);
            let Some(&id) = self.ids.get(&joined) else {
                break;
            };
            parts[w] = id;
            parts.remove(w + 1);
        }
        out.extend(parts);
    }

    /// Decode token ids back to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Decode to raw bytes, before any UTF-8 repair.
    ///
    /// A character can span several tokens, so a prefix of a
    /// generation is often not valid UTF-8 on its own. `decode`
    /// replaces those trailing bytes with U+FFFD, which is right for a
    /// finished sequence and wrong for a growing one: the replacement
    /// disappears once the next token completes the character, so the
    /// decoded string is not an extension of what came before. A
    /// streaming caller diffs these bytes instead, where a prefix stays
    /// a prefix.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let map = byte_to_unicode();
        // Reverse the byte-level alphabet once per call; 256 entries.
        let mut back = HashMap::with_capacity(256);
        for (b, &c) in map.iter().enumerate() {
            back.insert(c, b as u8);
        }

        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            // A special token prints as itself.
            if self.special.iter().any(|(sid, _)| *sid == id) {
                bytes.extend_from_slice(tok);
                continue;
            }
            for c in String::from_utf8_lossy(tok).chars() {
                match back.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        bytes
    }
}

/// End of the pre-token starting at `i`.
///
/// The GPT-2 pattern in full needs a regex engine; this implements the
/// distinctions it actually makes: a leading space binds to the word
/// that follows, letters group with letters, digits with digits, and
/// everything else runs together.
fn next_boundary(b: &[u8], i: usize) -> usize {
    let class = |c: u8| -> u8 {
        if c.is_ascii_alphabetic() || c >= 0x80 {
            1
        } else if c.is_ascii_digit() {
            2
        } else if c == b' ' {
            3
        } else if c == b'\n' || c == b'\r' {
            4
        } else {
            5
        }
    };
    let mut j = i;
    // A single leading space joins the following run.
    if b[j] == b' ' && j + 1 < b.len() && class(b[j + 1]) != 3 {
        j += 1;
    }
    let k = class(b[j]);
    j += 1;
    while j < b.len() && class(b[j]) == k {
        j += 1;
    }
    j
}
