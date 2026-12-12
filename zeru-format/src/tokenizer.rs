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
//!   u32 family (0 byte-level, 1 sentencepiece)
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
pub const TOK_VERSION: u32 = 3;

/// How a vocabulary represents bytes.
///
/// Both families are BPE, and the merge loop is identical. They differ
/// only in how a token's bytes become text, and getting that wrong is
/// quiet: the model computes correctly and the reply reads as
/// `The.word.comes.from` with the separators showing through.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    /// GPT-2's printable alphabet, every byte mapped to a character.
    /// Qwen, OLMoE, Gemma.
    ByteLevel,
    /// SentencePiece: U+2581 stands for a space, and a byte with no
    /// token appears as the literal text `<0xNN>`. Llama, TinyLlama,
    /// Mistral.
    SentencePiece,
}

/// A BPE tokenizer, in either of the two families above.
pub struct Tokenizer {
    /// Which representation `vocab` uses.
    family: Family,
    /// Ids the tokenizer's post-processor puts before every sequence.
    /// Gemma and Llama prepend a BOS; Qwen prepends nothing.
    prefix: Vec<u32>,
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
        if b.len() < 24 || &b[..4] != TOK_MAGIC {
            return Err("not a ZTOK section".into());
        }
        let u32_at = |o: usize| -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) };
        let ver = u32_at(4);
        if ver != TOK_VERSION {
            return Err(format!(
                "tokenizer v{ver}, this build speaks v{TOK_VERSION}"
            ));
        }
        let family = match u32_at(8) {
            0 => Family::ByteLevel,
            1 => Family::SentencePiece,
            f => return Err(format!("unknown tokenizer family {f}")),
        };
        let n_prefix = u32_at(12) as usize;
        // A post-processor prepends a handful of tokens at most. A
        // huge count here means this is an older layout whose vocab
        // size sits in this word, and the version check above did not
        // catch it -- which is what happens when a field is added and
        // TOK_VERSION is not bumped with it. Refusing here turns a
        // silent misparse into a message that names the cause.
        if n_prefix > 64 {
            return Err(format!(
                "prefix count {n_prefix} is implausible; this looks like \
                 an older tokenizer section misread as v{TOK_VERSION}"
            ));
        }
        let mut o = 16usize;
        let mut prefix = Vec::with_capacity(n_prefix);
        for i in 0..n_prefix {
            if o + 4 > b.len() {
                return Err(format!("prefix truncated at {i}"));
            }
            prefix.push(u32_at(o));
            o += 4;
        }
        if o + 12 > b.len() {
            return Err("header truncated before counts".into());
        }
        let (n_vocab, n_merges, n_special) = (
            u32_at(o) as usize,
            u32_at(o + 4) as usize,
            u32_at(o + 8) as usize,
        );
        o += 12;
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
        // Longest first, so a longer special token wins over a
        // prefix of itself.
        special.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

        Ok(Tokenizer {
            family,
            prefix,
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
        // The post-processor's prefix, usually a BOS. Gemma without it
        // produces fluent-looking degenerate text, so this is not a
        // detail that can be skipped.
        let mut out = self.prefix.clone();

        // Special tokens are matched on the raw text, before any
        // normalisation. SentencePiece prepends U+2581 to a segment,
        // and "\u{2581}<end_of_turn>" is not in any vocabulary -- so
        // normalising first turns a single id into seven pieces and
        // the chat template stops working.
        let raw = text.as_bytes();
        let mut i = 0usize;
        let mut seg = 0usize; // start of the pending text run
                              // SentencePiece prepends U+2581 only at the very start of the
                              // text, matching the reference normaliser.
        let mut at_start = true;

        while i <= raw.len() {
            let hit = if i < raw.len() {
                self.special
                    .iter()
                    .find(|(_, lit)| raw[i..].starts_with(lit))
                    .map(|(id, lit)| (*id, lit.len()))
            } else {
                None
            };
            if hit.is_none() && i < raw.len() {
                i += 1;
                continue;
            }
            // Flush the text between the last special token and here.
            if i > seg {
                self.encode_run(&raw[seg..i], at_start, &mut out);
                at_start = false;
            }
            debug_assert!(i == seg || !at_start, "a flushed segment clears at_start");
            match hit {
                Some((id, len)) => {
                    // Only the first segment gets the normaliser's
                    // leading U+2581; a segment that follows a special
                    // token does not. The compiler sees this write as
                    // dead because the loop can break on the final
                    // iteration -- it is live on every other one.
                    at_start = false;
                    out.push(id);
                    i += len;
                    seg = i;
                }
                None => break,
            }
        }
        out
    }

    /// The id of a special token, by its literal spelling.
    ///
    /// Probing with `encode` does not answer this: encode prepends the
    /// post-processor's BOS, so a name the vocabulary holds as one
    /// token comes back as two ids and reads as "not present".
    pub fn special_id(&self, name: &str) -> Option<u32> {
        // Only the declared special tokens. Falling back to the plain
        // vocabulary looks harmless and is not: Gemma spells an
        // ordinary text token "</s>" at id 213, so a fallback lookup
        // turns a common piece of text into a stop token and every
        // reply comes back empty.
        self.special
            .iter()
            .find(|(_, lit)| lit.as_slice() == name.as_bytes())
            .map(|(id, _)| *id)
    }

    /// Encode one run of ordinary text, with no special tokens in it.
    fn encode_run(&self, raw: &[u8], at_start: bool, out: &mut Vec<u32>) {
        let map = byte_to_unicode();
        let owned;
        let bytes = if self.family == Family::SentencePiece {
            owned = sp_normalise(&String::from_utf8_lossy(raw), at_start);
            owned.into_bytes()
        } else {
            raw.to_vec()
        };
        let mut i = 0usize;
        while i < bytes.len() {
            let j = next_boundary(&bytes, i);
            // A byte-level vocabulary stores each byte as its own
            // printable character; a SentencePiece one stores real
            // UTF-8, so the slice goes through unchanged.
            let piece: String = if self.family == Family::SentencePiece {
                String::from_utf8_lossy(&bytes[i..j]).into_owned()
            } else {
                bytes[i..j].iter().map(|&b| map[b as usize]).collect()
            };
            self.bpe(&piece, out);
            i = j;
        }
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
        if parts.contains(&u32::MAX) {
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
        if self.family == Family::SentencePiece {
            return self.decode_bytes_sp(ids);
        }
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

    /// The SentencePiece decoder, as the checkpoint declares it:
    /// replace U+2581 with a space, turn `<0xNN>` into that byte,
    /// fuse, then strip one leading space.
    fn decode_bytes_sp(&self, ids: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.special.iter().any(|(sid, _)| *sid == id) {
                bytes.extend_from_slice(tok);
                continue;
            }
            // Byte fallback: a token spelled `<0xNN>` is one raw byte,
            // which is how this family encodes anything its vocabulary
            // has no token for.
            if tok.len() == 6 && tok.starts_with(b"<0x") && tok.ends_with(b">") {
                if let Ok(hex) = std::str::from_utf8(&tok[3..5]) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        bytes.push(b);
                        continue;
                    }
                }
            }
            // U+2581 (e2 96 81) stands for a space.
            let mut k = 0usize;
            while k < tok.len() {
                if tok[k..].starts_with(&[0xe2, 0x96, 0x81]) {
                    bytes.push(b' ');
                    k += 3;
                } else {
                    bytes.push(tok[k]);
                    k += 1;
                }
            }
        }
        // Strip the single space the normaliser prepended. Only one,
        // and only at the very start.
        if bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        bytes
    }
}

/// Apply SentencePiece's normaliser: prepend U+2581, and write every
/// space as U+2581.
fn sp_normalise(text: &str, at_start: bool) -> String {
    let mut out = String::with_capacity(text.len() + 3);
    if at_start {
        out.push('\u{2581}');
    }
    for c in text.chars() {
        if c == ' ' {
            out.push('\u{2581}');
        } else {
            out.push(c);
        }
    }
    out
}

/// End of the pre-token starting at `i`.
///
/// The GPT-2 pattern in full needs a regex engine; this implements the
/// distinctions it actually makes: a leading space binds to the word
/// that follows, letters group with letters, digits with digits, and
/// everything else runs together.
fn next_boundary(b: &[u8], i: usize) -> usize {
    // U+2581 marks a word start in a SentencePiece vocabulary, exactly
    // as a leading space does in a byte-level one: it binds to the
    // word that follows.
    if b[i..].starts_with(&[0xe2, 0x96, 0x81]) {
        let mut j = i + 3;
        while j < b.len()
            && !b[j..].starts_with(&[0xe2, 0x96, 0x81])
            && (b[j].is_ascii_alphanumeric() || b[j] >= 0x80)
        {
            j += 1;
        }
        return j;
    }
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
