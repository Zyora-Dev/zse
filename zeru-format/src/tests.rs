//! Layout and validation tests. These guard the two properties that would
//! be expensive to discover later: the header must be byte-stable, and
//! validation must reject bad input without panicking.

use crate::header::*;
use crate::plan::*;
use crate::tape::*;
use core::mem::{align_of, size_of};

fn shape() -> ModelShape {
    ModelShape {
        n_layers: 48,
        d_model: 4096,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        ffn_dim: 14336,
        vocab_size: 128256,
        max_seq_len: 8192,
        window: 0,
        sliding_period: 0,
        attn_scalar: 128.0,
        attn_softcap: 0.0,
        final_softcap: 0.0,
        quant_group: 128,
        n_experts: 128,
        n_experts_active: 8,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
    }
}

fn header(file_len: u64) -> Header {
    let mut h = Header {
        magic: MAGIC,
        format_version: FORMAT_VERSION,
        attn: AttnKind::Gqa,
        quant: QuantScheme::Q4,
        shape: shape(),
        memory_plan: SectionRef {
            offset: SECTION_ALIGN,
            len: 1024,
        },
        tape: SectionRef {
            offset: SECTION_ALIGN * 2,
            len: 4096,
        },
        tensor_table: SectionRef {
            offset: SECTION_ALIGN * 3,
            len: 4096,
        },
        weights: SectionRef {
            offset: SECTION_ALIGN * 4,
            len: SECTION_ALIGN * 8,
        },
        expert_index: SectionRef {
            offset: SECTION_ALIGN * 12,
            len: 2048,
        },
        tokenizer: SectionRef {
            offset: SECTION_ALIGN * 13,
            len: 2048,
        },
        metadata: SectionRef {
            offset: SECTION_ALIGN * 14,
            len: 512,
        },
        content_digest: [0u8; 32],
        flags: 0,
        _reserved: [0u8; 12],
    };
    let _ = file_len;
    h.magic = MAGIC;
    h
}

const FILE_LEN: u64 = SECTION_ALIGN * 16;

#[test]
fn header_fits_reserved_block() {
    assert!(
        size_of::<Header>() <= HEADER_SIZE,
        "Header is {} bytes, must fit in {}",
        size_of::<Header>(),
        HEADER_SIZE
    );
}

#[test]
fn tensor_desc_layout_is_stable() {
    // Bumping FORMAT_VERSION is required if this changes.
    assert_eq!(size_of::<TensorDesc>(), 64);
    assert_eq!(align_of::<TensorDesc>(), 8);
}

#[test]
fn tensor_desc_end_covers_every_part() {
    // A quantised matrix stores weights, scales and biases at independent
    // offsets; `end` must cover whichever lies last so bounds checks work.
    let t = TensorDesc {
        data_offset: 0,
        data_len: 1000,
        scales_offset: 2000,
        scales_len: 100,
        biases_offset: 1200,
        biases_len: 100,
        rows: 10,
        cols: 10,
        role: TensorRole::QuantMatrix,
        _pad: [0; 3],
    };
    assert_eq!(t.end(), 2100, "end must be max over all three ranges");
    assert!(t.is_asymmetric());

    let sym = TensorDesc { biases_len: 0, ..t };
    assert!(
        !sym.is_asymmetric(),
        "no biases means symmetric quantisation"
    );
}

#[test]
fn layouts_are_stable() {
    // If any of these change, FORMAT_VERSION must be bumped.
    assert_eq!(size_of::<SectionRef>(), 16);
    assert_eq!(size_of::<BufferDesc>(), 32);
    // 60 bytes since v2 added the 12-byte `tensors` array.
    assert_eq!(size_of::<Op>(), 60);
    assert_eq!(align_of::<Op>(), 4);
}

#[test]
fn valid_header_passes() {
    assert_eq!(header(FILE_LEN).validate(FILE_LEN), Ok(()));
}

#[test]
fn rejects_bad_magic() {
    let mut h = header(FILE_LEN);
    h.magic = 0xDEADBEEF;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::BadMagic { .. })
    ));
}

#[test]
fn rejects_future_version() {
    let mut h = header(FILE_LEN);
    h.format_version = 99;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::UnsupportedVersion { .. })
    ));
}

#[test]
fn rejects_section_past_eof() {
    let mut h = header(FILE_LEN);
    h.weights.len = FILE_LEN * 2;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::SectionOutOfBounds { .. })
    ));
}

#[test]
fn rejects_offset_overflow_without_panicking() {
    // Hostile input: offset + len wraps u64. Must not panic in release OR debug.
    let mut h = header(FILE_LEN);
    h.weights.offset = u64::MAX - SECTION_ALIGN + 1;
    h.weights.offset -= h.weights.offset % SECTION_ALIGN; // keep it aligned
    h.weights.len = u64::MAX;
    assert!(h.validate(FILE_LEN).is_err());
}

#[test]
fn rejects_misaligned_section() {
    let mut h = header(FILE_LEN);
    h.tape.offset = 3;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::SectionMisaligned { .. })
    ));
}

#[test]
fn rejects_overlapping_sections() {
    let mut h = header(FILE_LEN);
    h.tape = SectionRef {
        offset: SECTION_ALIGN,
        len: SECTION_ALIGN * 2,
    };
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::SectionOverlap { .. })
    ));
}

#[test]
fn rejects_zero_and_absurd_shape() {
    let mut h = header(FILE_LEN);
    h.shape.n_layers = 0;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::ImplausibleShape { .. })
    ));
    let mut h = header(FILE_LEN);
    h.shape.d_model = 1 << 25;
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::ImplausibleShape { .. })
    ));
}

#[test]
fn rejects_kv_heads_exceeding_heads() {
    let mut h = header(FILE_LEN);
    h.shape.n_kv_heads = 64; // > n_heads = 32
    assert!(matches!(
        h.validate(FILE_LEN),
        Err(HeaderError::ImplausibleShape { .. })
    ));
}

#[test]
fn rejects_dirty_reserved() {
    let mut h = header(FILE_LEN);
    h._reserved[0] = 1;
    assert_eq!(h.validate(FILE_LEN), Err(HeaderError::ReservedNotZero));
}

#[test]
fn empty_sections_are_allowed() {
    // Dense models have no expert_index.
    let mut h = header(FILE_LEN);
    h.expert_index = SectionRef { offset: 0, len: 0 };
    assert_eq!(h.validate(FILE_LEN), Ok(()));
}

#[test]
fn kv_cache_math_matches_known_model() {
    // Llama-3-70B-ish at fp16: ~0.33 MB/token is the published figure.
    let s = ModelShape {
        n_layers: 80,
        n_kv_heads: 8,
        head_dim: 128,
        ..shape()
    };
    let per_tok = s.kv_bytes_per_token(2);
    assert_eq!(per_tok, 2 * 80 * 8 * 128 * 2); // 327,680 bytes
    let mb = per_tok as f64 / (1024.0 * 1024.0);
    assert!((mb - 0.3125).abs() < 0.01, "got {mb} MB/token");

    // At 128K context that is ~40 GB -- larger than most GPUs.
    let at_128k = per_tok * 131_072;
    // Exactly 40 GiB by the raw formula; published ~42 GB figures add overhead.
    assert_eq!(at_128k, 40 * 1024 * 1024 * 1024);
}

#[test]
fn buffer_cap_forces_multiple_arenas() {
    // M5 reports a 9.53 GB max buffer on a 16 GB machine, so a 12 GB model
    // cannot live in one allocation. The plan must split it.
    let m5_cap = 9_530_000_000u64;
    let model = 12_000_000_000u64;
    assert!(model > m5_cap, "premise: model exceeds one buffer");
    assert_eq!(MemoryPlan::arenas_needed(model, m5_cap), 2);
    assert_eq!(MemoryPlan::arenas_needed(5_000_000_000, m5_cap), 1);
    assert_eq!(MemoryPlan::arenas_needed(0, m5_cap), 0);
}

#[test]
fn plan_rejects_device_with_smaller_buffer_cap() {
    let plan = MemoryPlan {
        arena_bytes: 1 << 30,
        kv_bytes: 1 << 28,
        mapped_weight_bytes: 4u64 << 30,
        peak_resident_bytes: 5u64 << 30,
        n_buffers: 8,
        n_arenas: 1,
        max_buffer_bytes: 9_000_000_000,
    };
    assert!(plan.device_supports(9_530_000_000)); // M5
    assert!(!plan.device_supports(4_000_000_000)); // smaller device
}

#[test]
fn moe_peak_resident_is_what_gates_fitting() {
    // A 30B MoE: large on disk, small when only active experts are resident.
    let plan = MemoryPlan {
        arena_bytes: 2 * 1024 * 1024 * 1024,
        kv_bytes: 512 * 1024 * 1024,
        mapped_weight_bytes: 30 * 1024 * 1024 * 1024,
        peak_resident_bytes: 6 * 1024 * 1024 * 1024,
        n_buffers: 512,
        n_arenas: 2,
        max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
    };
    let m16 = 16u64 * 1024 * 1024 * 1024;
    // Does not fit by total size, does fit by peak resident. The whole point.
    assert!(plan.mapped_weight_bytes > m16);
    assert!(plan.fits_in(m16));
    // And it will stream, so tok/s is disk-bound, not compute-bound.
    assert!(plan.streaming_bytes_per_token(m16) > 0);
}

#[test]
fn fully_resident_model_does_not_stream() {
    let plan = MemoryPlan {
        arena_bytes: 1 << 30,
        kv_bytes: 1 << 28,
        mapped_weight_bytes: 4u64 << 30,
        peak_resident_bytes: 5u64 << 30,
        n_buffers: 128,
        n_arenas: 1,
        max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
    };
    assert_eq!(plan.streaming_bytes_per_token(16u64 << 30), 0);
}

#[test]
fn tape_op_slots_filter_correctly() {
    let op = Op {
        kind: OpKind::AttnCore,
        layer: 3,
        kernel: 7,
        inputs: [1, 2, INVALID_BUFFER, INVALID_BUFFER],
        outputs: [9, INVALID_BUFFER],
        imm: 0,
        tensors: [7, INVALID_TENSOR, INVALID_TENSOR],
        grid: [64, 1, 1],
    };
    assert_eq!(op.input_ids().collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(op.output_ids().collect::<Vec<_>>(), vec![9]);
    assert!(!op.is_shape_dynamic());

    let dyn_op = Op {
        grid: [0, 1, 1],
        ..op
    };
    assert!(dyn_op.is_shape_dynamic());
}

/// A character that spans two tokens must stream correctly.
///
/// This is the bug that byte-level decoding exists to prevent. The
/// four bytes of an emoji arrive as two tokens. Decoding each prefix
/// to a *String* and diffing fails: the first prefix repairs to
/// U+FFFD, and once the second token completes the character that
/// replacement is gone, so the new text is not an extension of the
/// old. The incremental stream then stalls and emits a replacement
/// character into otherwise valid output.
#[test]
fn streaming_a_split_character() {
    use crate::tokenizer::{byte_to_unicode, Tokenizer, TOK_MAGIC, TOK_VERSION};

    // Build a ZTOK section whose vocabulary holds the two halves of a
    // four-byte emoji, written in the byte-level alphabet the decoder
    // reverses.
    let map = byte_to_unicode();
    let enc = |bytes: &[u8]| -> Vec<u8> {
        let mut s = String::new();
        for &b in bytes {
            s.push(map[b as usize]);
        }
        s.into_bytes()
    };
    let star = "🌟".as_bytes(); // f0 9f 8c 9f
    let vocab: Vec<Vec<u8>> = vec![enc(&star[..2]), enc(&star[2..]), enc(b"ok")];

    let mut b = Vec::new();
    b.extend_from_slice(TOK_MAGIC);
    b.extend_from_slice(&TOK_VERSION.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // ByteLevel
    b.extend_from_slice(&0u32.to_le_bytes()); // no prefix
    b.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // merges
    b.extend_from_slice(&0u32.to_le_bytes()); // specials
    for v in &vocab {
        b.extend_from_slice(&(v.len() as u32).to_le_bytes());
        b.extend_from_slice(v);
    }
    let t = Tokenizer::from_bytes(&b).expect("toy tokenizer");

    let ids = [0u32, 1, 2];
    assert_eq!(t.decode(&ids), "🌟ok", "the whole sequence decodes");

    // Decoding the first token alone cannot produce the character.
    assert_eq!(t.decode_bytes(&ids[..1]), star[..2].to_vec());

    // Stream it the way the HTTP layer does: diff bytes, emit only
    // whole characters, hold the rest.
    let (mut sent, mut held, mut out) = (0usize, Vec::<u8>::new(), String::new());
    for i in 1..=ids.len() {
        let whole = t.decode_bytes(&ids[..i]);
        held.extend_from_slice(&whole[sent..]);
        sent = whole.len();
        let good = match std::str::from_utf8(&held) {
            Ok(_) => held.len(),
            Err(e) => e.valid_up_to(),
        };
        out.push_str(&String::from_utf8_lossy(&held[..good]));
        held.drain(..good);
    }
    assert!(held.is_empty(), "nothing left half-decoded");
    assert_eq!(out, "🌟ok", "streamed text equals decoded text");
    assert!(!out.contains('\u{fffd}'), "no replacement character");

    // The string-diff approach this replaced: it loses the emoji.
    let naive: String = {
        let (mut sent, mut out) = (String::new(), String::new());
        for i in 1..=ids.len() {
            let whole = t.decode(&ids[..i]);
            if let Some(p) = whole.strip_prefix(sent.as_str()) {
                out.push_str(p);
                sent = whole;
            }
        }
        out
    };
    assert_ne!(naive, "🌟ok", "string diffing is what broke");
}

/// A SentencePiece vocabulary decodes by different rules.
///
/// U+2581 stands for a space and `<0xNN>` for a byte the vocabulary
/// has no token for. Decoding such a checkpoint with the byte-level
/// rules does not fail -- it returns text with the separators showing
/// through, which reads as a bad model rather than a bad tokenizer.
#[test]
fn sentencepiece_decodes_by_its_own_rules() {
    use crate::tokenizer::{Tokenizer, TOK_MAGIC, TOK_VERSION};

    // "▁The" "▁word" "s" then a newline through byte fallback.
    let vocab: Vec<Vec<u8>> = vec![
        "\u{2581}The".as_bytes().to_vec(),
        "\u{2581}word".as_bytes().to_vec(),
        b"s".to_vec(),
        b"<0x0A>".to_vec(),
    ];
    let mut b = Vec::new();
    b.extend_from_slice(TOK_MAGIC);
    b.extend_from_slice(&TOK_VERSION.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes()); // SentencePiece
    b.extend_from_slice(&0u32.to_le_bytes()); // no prefix
    b.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    for v in &vocab {
        b.extend_from_slice(&(v.len() as u32).to_le_bytes());
        b.extend_from_slice(v);
    }
    let t = Tokenizer::from_bytes(&b).expect("sp tokenizer");

    // U+2581 becomes a space, the leading one is stripped, and the
    // byte-fallback token becomes a real newline.
    assert_eq!(t.decode(&[0, 1, 2, 3]), "The words\n");

    // The same ids under byte-level rules leak the separators -- the
    // symptom this distinction exists to prevent.
    let mut bl = b.clone();
    bl[8..12].copy_from_slice(&0u32.to_le_bytes()); // claim ByteLevel
    let wrong = Tokenizer::from_bytes(&bl).expect("byte-level view");
    assert!(
        wrong.decode(&[0, 1, 2, 3]).contains('\u{2581}'),
        "byte-level rules leave U+2581 in the text"
    );
}

/// The post-processor's prefix must reach every encode.
///
/// Gemma and Llama prepend a BOS to every sequence. Dropping it does
/// not produce an obvious failure: the ids are all valid and decode
/// cleanly, and the model runs at full speed. It simply generates
/// degenerate text, which reads as a broken model or a broken
/// quantiser rather than a missing token.
#[test]
fn encode_carries_the_post_processor_prefix() {
    use crate::tokenizer::{Tokenizer, TOK_MAGIC, TOK_VERSION};

    // bpe always starts from single characters and merges upward, so
    // the toy carries the characters and the merges that build the
    // word, exactly as a real vocabulary does.
    let vocab: Vec<Vec<u8>> = vec![
        b"<bos>".to_vec(),                // 0
        "\u{2581}".as_bytes().to_vec(),   // 1
        b"h".to_vec(),                    // 2
        b"i".to_vec(),                    // 3
        "\u{2581}h".as_bytes().to_vec(),  // 4 = 1 + 2
        "\u{2581}hi".as_bytes().to_vec(), // 5 = 4 + 3
    ];
    let merges: [(u32, u32); 2] = [(1, 2), (4, 3)];
    let build = |prefix: &[u32]| {
        let mut b = Vec::new();
        b.extend_from_slice(TOK_MAGIC);
        b.extend_from_slice(&TOK_VERSION.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes()); // SentencePiece
        b.extend_from_slice(&(prefix.len() as u32).to_le_bytes());
        for id in prefix {
            b.extend_from_slice(&id.to_le_bytes());
        }
        b.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
        b.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for v in &vocab {
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            b.extend_from_slice(v);
        }
        for (l, r) in &merges {
            b.extend_from_slice(&l.to_le_bytes());
            b.extend_from_slice(&r.to_le_bytes());
        }
        Tokenizer::from_bytes(&b).expect("tokenizer")
    };

    let with = build(&[0]);
    let without = build(&[]);
    assert_eq!(with.encode("hi"), vec![0, 5], "BOS leads the sequence");
    assert_eq!(without.encode("hi"), vec![5], "no prefix, no BOS");
    assert_eq!(
        with.encode("hi").len(),
        without.encode("hi").len() + 1,
        "the prefix is the only difference"
    );
}

/// An older tokenizer section must be refused, not misread.
///
/// ZTOK v3 added a prefix count where v2 had the vocabulary count.
/// The version word is what separates them -- and when a field is
/// added without bumping TOK_VERSION, an old section passes the check
/// and is parsed with the new layout: 151643 is read as a prefix
/// length and the parse walks off the end. That happened, and the
/// failure read "vocab truncated in token 0", which names neither the
/// version nor the cause.
#[test]
fn an_older_section_is_refused_by_version_then_by_shape() {
    use crate::tokenizer::{Tokenizer, TOK_MAGIC, TOK_VERSION};

    // A v2 section: family, then vocab/merges/special counts, with no
    // prefix word between them.
    let mut v2 = Vec::new();
    v2.extend_from_slice(TOK_MAGIC);
    v2.extend_from_slice(&2u32.to_le_bytes());
    v2.extend_from_slice(&0u32.to_le_bytes()); // ByteLevel
    v2.extend_from_slice(&1u32.to_le_bytes()); // n_vocab
    v2.extend_from_slice(&0u32.to_le_bytes());
    v2.extend_from_slice(&0u32.to_le_bytes());
    v2.extend_from_slice(&1u32.to_le_bytes());
    v2.push(b'a');

    let err = match Tokenizer::from_bytes(&v2) {
        Err(e) => e,
        Ok(_) => panic!("a v2 section must be refused"),
    };
    assert!(
        err.contains("v2") && err.contains(&format!("v{TOK_VERSION}")),
        "the error names both versions, got: {err}"
    );

    // And if a future field is ever added without bumping the version,
    // the shape check catches it: a vocab count in the prefix slot is
    // far beyond any real post-processor.
    let mut forged = v2.clone();
    forged[4..8].copy_from_slice(&TOK_VERSION.to_le_bytes()); // claim current
    forged[12..16].copy_from_slice(&151_643u32.to_le_bytes()); // a vocab size
    let err = match Tokenizer::from_bytes(&forged) {
        Err(e) => e,
        Ok(_) => panic!("a vocab-sized prefix count must be refused"),
    };
    assert!(
        err.contains("implausible"),
        "a vocab-sized prefix count is rejected, got: {err}"
    );
}
