//! Minimal safetensors reader.
//!
//! Format: 8-byte little-endian header length, then that many bytes of JSON
//! describing each tensor, then the raw tensor data. Offsets in the JSON are
//! relative to the end of the header.
//!
//! The JSON parser here handles exactly the subset safetensors emits --
//! flat objects, string keys, string/number/array values. Writing it is
//! about 120 lines; pulling in serde_json would be the first dependency in
//! a project whose premise is having none.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F16,
    BF16,
    F32,
    U32,
    I32,
    U8,
}

impl Dtype {
    fn parse(s: &str) -> Option<Dtype> {
        Some(match s {
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            "U32" => Dtype::U32,
            "I32" => Dtype::I32,
            "U8" => Dtype::U8,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::F32 | Dtype::U32 | Dtype::I32 => 4,
            Dtype::U8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte range within the data section.
    pub start: usize,
    pub end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    data: Vec<u8>,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
    /// For sharded checkpoints: the other shards, loaded lazily.
    ///
    /// Large models ship split across several files with an index naming
    /// which tensor lives where. Qwen3-30B is four shards totalling 17 GB.
    shards: Vec<SafeTensors>,
    /// Tensor name -> index into `shards`. Empty for single-file models.
    shard_of: HashMap<String, usize>,
}

impl SafeTensors {
    pub fn open(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if data.len() < 8 {
            return Err("file too short".into());
        }
        let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        if data_start > data.len() {
            return Err(format!(
                "header length {hdr_len} exceeds file size {}",
                data.len()
            ));
        }
        let json = std::str::from_utf8(&data[8..data_start])
            .map_err(|e| format!("header is not UTF-8: {e}"))?;
        let tensors = parse_header(json)?;

        // Validate every offset before anything trusts them.
        let data_len = data.len() - data_start;
        for (name, t) in &tensors {
            if t.end > data_len || t.start > t.end {
                return Err(format!(
                    "tensor '{name}' range {}..{} outside data of {data_len} bytes",
                    t.start, t.end
                ));
            }
            let expect = t.numel() * t.dtype.size();
            if t.end - t.start != expect {
                return Err(format!(
                    "tensor '{name}': {} bytes but shape {:?} x {:?} needs {expect}",
                    t.end - t.start,
                    t.shape,
                    t.dtype
                ));
            }
        }

        Ok(SafeTensors {
            data,
            data_start,
            tensors,
            shards: Vec::new(),
            shard_of: HashMap::new(),
        })
    }

    /// Open a checkpoint that may be sharded across several files.
    ///
    /// Uses `dir/model.safetensors` when present. Otherwise reads
    /// `model.safetensors.index.json`, which names which shard holds each
    /// tensor, and opens them all. Qwen3-30B is four shards totalling
    /// 17 GB; a single-file reader cannot load it at all.
    pub fn open_dir(dir: &str) -> Result<Self, String> {
        let single = format!("{dir}/model.safetensors");
        if std::path::Path::new(&single).exists() {
            return Self::open(&single);
        }

        let index_path = format!("{dir}/model.safetensors.index.json");
        let index = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("no model.safetensors and no index: {e}"))?;

        let map_start = index
            .find("\"weight_map\"")
            .ok_or("index.json has no weight_map")?;
        let body = &index[map_start..];

        let mut files: Vec<String> = Vec::new();
        let mut shard_of: HashMap<String, usize> = HashMap::new();
        let mut i = body.find('{').ok_or("malformed weight_map")? + 1;
        loop {
            let Some(k0) = body[i..].find('"') else { break };
            let ks = i + k0 + 1;
            let Some(k1) = body[ks..].find('"') else {
                break;
            };
            let key = &body[ks..ks + k1];
            let after = ks + k1 + 1;
            let Some(c) = body[after..].find(':') else {
                break;
            };
            let vs0 = after + c + 1;
            let Some(v0) = body[vs0..].find('"') else {
                break;
            };
            let vs = vs0 + v0 + 1;
            let Some(v1) = body[vs..].find('"') else {
                break;
            };
            let val = &body[vs..vs + v1];
            i = vs + v1 + 1;

            let idx = match files.iter().position(|f| f == val) {
                Some(n) => n,
                None => {
                    files.push(val.to_string());
                    files.len() - 1
                }
            };
            shard_of.insert(key.to_string(), idx);

            if body[i..].trim_start().starts_with('}') {
                break;
            }
            if i >= body.len() {
                break;
            }
        }

        if files.is_empty() {
            return Err("weight_map named no shards".into());
        }

        let mut shards = Vec::with_capacity(files.len());
        for f in &files {
            shards.push(Self::open(&format!("{dir}/{f}"))?);
        }

        // Shard 0 becomes this struct; the rest hang off it, and lookups
        // consult `shard_of` to find the owner.
        let mut head = shards.remove(0);
        head.shards = shards;
        head.shard_of = shard_of;
        Ok(head)
    }

    /// Which SafeTensors actually holds a given tensor.
    fn owner(&self, name: &str) -> &SafeTensors {
        match self.shard_of.get(name) {
            Some(&0) | None => self,
            Some(&n) => &self.shards[n - 1],
        }
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors
            .keys()
            .chain(self.shards.iter().flat_map(|s| s.tensors.keys()))
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.owner(name).tensors.get(name)
    }

    pub fn len(&self) -> usize {
        self.tensors.len() + self.shards.iter().map(|s| s.tensors.len()).sum::<usize>()
    }
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Raw bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8], String> {
        let o = self.owner(name);
        let t = o
            .tensors
            .get(name)
            .ok_or_else(|| format!("no tensor named '{name}'"))?;
        Ok(&o.data[o.data_start + t.start..o.data_start + t.end])
    }

    /// Reinterpret a tensor as a slice of T. Checks the dtype matches.
    pub fn typed<T: Copy>(&self, name: &str, want: Dtype) -> Result<Vec<T>, String> {
        let t = self
            .owner(name)
            .tensors
            .get(name)
            .ok_or_else(|| format!("no tensor named '{name}'"))?;
        if t.dtype != want {
            return Err(format!(
                "tensor '{name}' is {:?}, expected {want:?}",
                t.dtype
            ));
        }
        if core::mem::size_of::<T>() != want.size() {
            return Err(format!(
                "size_of::<T>() = {} but {want:?} is {} bytes",
                core::mem::size_of::<T>(),
                want.size()
            ));
        }
        let b = self.bytes(name)?;
        let esize = core::mem::size_of::<T>();
        let n = b.len() / esize;

        // Write the bytes BEFORE declaring the length.
        //
        // The previous version called `set_len(n)` first, which is
        // undefined behaviour: for the window before the copy the Vec
        // claims to hold n initialised T. Clippy's `uninit_vec` catches
        // exactly this. Copying first and setting the length last means no
        // uninitialised T is ever observable.
        //
        // Reinterpreting the bytes as T is sound because every dtype we
        // accept (F16/BF16/F32/U32/I32/U8) is a plain integer or float for
        // which all bit patterns are valid.
        let mut out: Vec<T> = Vec::with_capacity(n);
        // SAFETY: `out` has capacity for n elements, so its allocation is
        // n * esize bytes and correctly aligned for T. We fill exactly that
        // many bytes from a validated source range, then declare the length.
        unsafe {
            core::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, n * esize);
            out.set_len(n);
        }
        Ok(out)
    }
}

/// Parse the safetensors header. Handles the exact subset the format emits.
fn parse_header(json: &str) -> Result<HashMap<String, TensorInfo>, String> {
    let b = json.as_bytes();
    let mut i = 0usize;
    let mut out = HashMap::new();

    skip_ws(b, &mut i);
    if b.get(i) != Some(&b'{') {
        return Err("header does not start with '{'".into());
    }
    i += 1;

    loop {
        skip_ws(b, &mut i);
        if b.get(i) == Some(&b'}') {
            break;
        }
        if b.get(i) == Some(&b',') {
            i += 1;
            continue;
        }

        let key = parse_string(b, &mut i)?;
        skip_ws(b, &mut i);
        if b.get(i) != Some(&b':') {
            return Err(format!("expected ':' after key '{key}'"));
        }
        i += 1;
        skip_ws(b, &mut i);

        if key == "__metadata__" {
            skip_value(b, &mut i)?;
            continue;
        }

        // Tensor object: {"dtype": "...", "shape": [...], "data_offsets": [a, b]}
        if b.get(i) != Some(&b'{') {
            return Err(format!("tensor '{key}' is not an object"));
        }
        i += 1;

        let mut dtype = None;
        let mut shape = Vec::new();
        let mut offsets = Vec::new();

        loop {
            skip_ws(b, &mut i);
            if b.get(i) == Some(&b'}') {
                i += 1;
                break;
            }
            if b.get(i) == Some(&b',') {
                i += 1;
                continue;
            }

            let field = parse_string(b, &mut i)?;
            skip_ws(b, &mut i);
            if b.get(i) != Some(&b':') {
                return Err(format!("expected ':' after field '{field}'"));
            }
            i += 1;
            skip_ws(b, &mut i);

            match field.as_str() {
                "dtype" => {
                    let s = parse_string(b, &mut i)?;
                    dtype =
                        Some(Dtype::parse(&s).ok_or_else(|| format!("unsupported dtype '{s}'"))?);
                }
                "shape" => shape = parse_num_array(b, &mut i)?,
                "data_offsets" => offsets = parse_num_array(b, &mut i)?,
                _ => skip_value(b, &mut i)?,
            }
        }

        let dtype = dtype.ok_or_else(|| format!("tensor '{key}' has no dtype"))?;
        if offsets.len() != 2 {
            return Err(format!(
                "tensor '{key}' has {} offsets, expected 2",
                offsets.len()
            ));
        }
        out.insert(
            key,
            TensorInfo {
                dtype,
                shape,
                start: offsets[0],
                end: offsets[1],
            },
        );
    }

    Ok(out)
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && (b[*i] as char).is_ascii_whitespace() {
        *i += 1;
    }
}

fn parse_string(b: &[u8], i: &mut usize) -> Result<String, String> {
    skip_ws(b, i);
    if b.get(*i) != Some(&b'"') {
        return Err(format!("expected '\"' at byte {i}"));
    }
    *i += 1;
    let start = *i;
    let mut s = String::new();
    while *i < b.len() {
        match b[*i] {
            b'"' => {
                if s.is_empty() {
                    s = String::from_utf8_lossy(&b[start..*i]).into_owned();
                }
                *i += 1;
                return Ok(s);
            }
            b'\\' => {
                // Escapes are rare in safetensors keys but legal.
                if s.is_empty() {
                    s = String::from_utf8_lossy(&b[start..*i]).into_owned();
                }
                *i += 1;
                match b.get(*i) {
                    Some(b'n') => s.push('\n'),
                    Some(b't') => s.push('\t'),
                    Some(b'r') => s.push('\r'),
                    Some(&c) => s.push(c as char),
                    None => return Err("unterminated escape".into()),
                }
                *i += 1;
            }
            c => {
                if !s.is_empty() {
                    s.push(c as char);
                }
                *i += 1;
            }
        }
    }
    Err("unterminated string".into())
}

fn parse_num_array(b: &[u8], i: &mut usize) -> Result<Vec<usize>, String> {
    skip_ws(b, i);
    if b.get(*i) != Some(&b'[') {
        return Err("expected '['".into());
    }
    *i += 1;
    let mut out = Vec::new();
    loop {
        skip_ws(b, i);
        match b.get(*i) {
            Some(b']') => {
                *i += 1;
                return Ok(out);
            }
            Some(b',') => {
                *i += 1;
            }
            Some(c) if c.is_ascii_digit() => {
                let start = *i;
                while *i < b.len() && b[*i].is_ascii_digit() {
                    *i += 1;
                }
                let s = std::str::from_utf8(&b[start..*i]).unwrap();
                out.push(s.parse::<usize>().map_err(|e| e.to_string())?);
            }
            Some(c) => return Err(format!("unexpected byte '{}' in array", *c as char)),
            None => return Err("unterminated array".into()),
        }
    }
}

fn skip_value(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    match b.get(*i) {
        Some(b'"') => {
            parse_string(b, i)?;
            Ok(())
        }
        Some(b'{') | Some(b'[') => {
            let (open, close) = if b[*i] == b'{' {
                (b'{', b'}')
            } else {
                (b'[', b']')
            };
            let mut depth = 0;
            while *i < b.len() {
                match b[*i] {
                    c if c == open => depth += 1,
                    c if c == close => {
                        depth -= 1;
                        if depth == 0 {
                            *i += 1;
                            return Ok(());
                        }
                    }
                    b'"' => {
                        parse_string(b, i)?;
                        continue;
                    }
                    _ => {}
                }
                *i += 1;
            }
            Err("unterminated container".into())
        }
        Some(_) => {
            while *i < b.len() && b[*i] != b',' && b[*i] != b'}' && b[*i] != b']' {
                *i += 1;
            }
            Ok(())
        }
        None => Err("unexpected end of header".into()),
    }
}
