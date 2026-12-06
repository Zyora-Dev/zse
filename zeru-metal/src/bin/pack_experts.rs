//! Repack a checkpoint's experts into one file of fixed-size blocks.
//!
//! The cache reads expert e of layer l as a single contiguous span. In the
//! safetensors file those nine tensors are scattered, so this pass gathers
//! them once, ahead of time -- exactly the job the Zeru compiler will do.

use std::io::Write;
use zeru_metal::safetensors::{Dtype, SafeTensors};
use zeru_metal::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/Users/a/Projects/aries/trace-capture/model-olmoe");
    let out = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("/tmp/olmoe-experts.bin");

    let cfg =
        ModelConfig::from_json(&std::fs::read_to_string(format!("{dir}/config.json")).unwrap())
            .unwrap();
    let st = SafeTensors::open(&format!("{dir}/model.safetensors")).unwrap();

    let p0 = "model.layers.0.mlp.experts.0";
    let gw = st.info(&format!("{p0}.gate_proj.weight")).unwrap();
    let gs = st.info(&format!("{p0}.gate_proj.scales")).unwrap();
    let dw = st.info(&format!("{p0}.down_proj.weight")).unwrap();
    let ds = st.info(&format!("{p0}.down_proj.scales")).unwrap();

    let sz = ExpertSizes {
        gate_w: gw.numel() * 4,
        gate_sb: gs.numel(),
        up_w: gw.numel() * 4,
        up_sb: gs.numel(),
        down_w: dw.numel() * 4,
        down_sb: ds.numel(),
    };
    let block = sz.packed_bytes();
    // Page-align each block so a slot can be read with one aligned pread.
    let stride = (block + 16383) & !16383;

    println!(
        "expert block {:.2} MB, padded to {:.2} MB",
        block as f64 / 1e6,
        stride as f64 / 1e6
    );
    println!(
        "{} layers x {} experts = {:.2} GB",
        cfg.n_layers,
        cfg.n_experts,
        (stride * cfg.n_layers * cfg.n_experts) as f64 / 1e9
    );

    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    let pad = vec![0u8; stride - block];

    for l in 0..cfg.n_layers {
        for e in 0..cfg.n_experts {
            let p = format!("model.layers.{l}.mlp.experts.{e}");
            for (t, _) in [("gate_proj", 0), ("up_proj", 1), ("down_proj", 2)] {
                f.write_all(st.bytes(&format!("{p}.{t}.weight")).unwrap())
                    .unwrap();
                f.write_all(st.bytes(&format!("{p}.{t}.scales")).unwrap())
                    .unwrap();
                f.write_all(st.bytes(&format!("{p}.{t}.biases")).unwrap())
                    .unwrap();
            }
            f.write_all(&pad).unwrap();
        }
        if l % 4 == 0 {
            println!("  layer {l}/{}", cfg.n_layers);
        }
    }
    f.flush().unwrap();
    drop(f);

    let n = std::fs::metadata(out).unwrap().len();
    println!("wrote {out}: {:.2} GB", n as f64 / 1e9);
    println!(
        "stride {stride} bytes; expert (l,e) at offset (l*{} + e)*{stride}",
        cfg.n_experts
    );
}
