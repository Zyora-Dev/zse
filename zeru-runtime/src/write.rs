//! Artifact writer.
//!
//! Stands in for the compiler's final emit stage. Given sections, it lays
//! them out at SECTION_ALIGN boundaries and writes the header. Real models
//! will come from the compiler; this exists so the runtime has something
//! true to open before the compiler exists.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use zeru_format::header::*;

pub struct Builder {
    sections: Vec<(&'static str, Vec<u8>)>,
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            sections: Vec::new(),
        }
    }

    pub fn section(mut self, name: &'static str, data: Vec<u8>) -> Self {
        self.sections.push((name, data));
        self
    }

    /// Lay out and write. Returns the header as written.
    pub fn write(
        self,
        path: &str,
        shape: ModelShape,
        attn: AttnKind,
        quant: QuantScheme,
    ) -> std::io::Result<Header> {
        let mut h = Header {
            magic: MAGIC,
            format_version: FORMAT_VERSION,
            attn,
            quant,
            shape,
            memory_plan: SectionRef::default(),
            tape: SectionRef::default(),
            tensor_table: SectionRef::default(),
            weights: SectionRef::default(),
            expert_index: SectionRef::default(),
            tokenizer: SectionRef::default(),
            metadata: SectionRef::default(),
            content_digest: [0u8; 32],
            _reserved: [0u8; 24],
        };

        let mut f = File::create(path)?;
        // First section starts at the first aligned offset past the header.
        let mut cursor = SECTION_ALIGN;

        for (name, data) in &self.sections {
            let r = SectionRef {
                offset: cursor,
                len: data.len() as u64,
            };
            match *name {
                "memory_plan" => h.memory_plan = r,
                "tape" => h.tape = r,
                "tensor_table" => h.tensor_table = r,
                "weights" => h.weights = r,
                "expert_index" => h.expert_index = r,
                "tokenizer" => h.tokenizer = r,
                "metadata" => h.metadata = r,
                other => panic!("unknown section {other}"),
            }
            f.seek(SeekFrom::Start(cursor))?;
            f.write_all(data)?;
            // Advance to the next aligned boundary.
            let used = data.len() as u64;
            cursor += used.div_ceil(SECTION_ALIGN) * SECTION_ALIGN;
            if used == 0 {
                cursor += SECTION_ALIGN;
            }
        }

        // Pad the file so the last section is fully backed.
        f.seek(SeekFrom::Start(cursor.saturating_sub(1)))?;
        f.write_all(&[0u8])?;

        // Header last: a torn write leaves a file with a bad magic rather
        // than a valid header pointing at absent data.
        f.seek(SeekFrom::Start(0))?;
        let bytes: [u8; core::mem::size_of::<Header>()] =
            // SAFETY: Header is repr(C) and entirely POD, so its bytes are
            // a valid representation with no padding holes read as uninit.
            unsafe { core::mem::transmute_copy(&h) };
        f.write_all(&bytes)?;
        // Zero-fill the rest of the reserved header block.
        f.write_all(&vec![0u8; HEADER_SIZE - bytes.len()])?;
        f.sync_all()?;
        Ok(h)
    }
}
