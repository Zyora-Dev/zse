//! Encode a string with an artifact's own tokenizer and print the ids.
//!
//! Comparing against the reference tokenizer is the only way to tell a
//! model that generates badly from a prompt that was encoded wrongly;
//! both look the same from the outside.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    let text = &a[2];
    let raw = std::fs::read(path).expect("read");
    let h: zeru_format::header::Header =
        unsafe { core::ptr::read_unaligned(raw.as_ptr() as *const _) };
    let s = h.tokenizer;
    let sec = &raw[s.offset as usize..][..s.len as usize];
    let t = zeru_format::tokenizer::Tokenizer::from_bytes(sec).expect("tok");
    let ids = t.encode(text);
    println!("{:?}", ids);
    println!("round trip: {:?}", t.decode(&ids));
    let stops: Vec<(String, Option<u32>)> = [
        "<|im_end|>",
        "<|endoftext|>",
        "<end_of_turn>",
        "</s>",
        "<eos>",
    ]
    .iter()
    .map(|n| (n.to_string(), t.special_id(n)))
    .collect();
    println!("stops: {stops:?}");
}
