# Zeru

An inference engine for language models. Own compiler, own quantiser, own
kernels, own runtime, own tokeniser. No third-party dependencies -- the
vendor GPU API is bound by hand.

Three goals: **fast cold start**, **running models larger than memory**, and
**throughput**.

## Status

Seven architectures, dense and MoE, compiled from raw HuggingFace
checkpoints and served over an OpenAI-compatible API.

| | |
|---|---|
| Throughput | 1740 tok/s at batch 8, 3476 at batch 32 (A100, Qwen2.5-0.5B) |
| Both GPUs | 2510 tok/s aggregate, 99.4% scaling |
| Time to first token | 1.7 s for a 2500-token prompt |
| Larger than memory | Qwen3-30B on 1.02 GB of 17.17 GB, identical output |
| Cold start | 174 ms with the weight holder |
| Dependencies | none |

Measured on an A100 80GB. `BENCH.md` has the method, every number, and the
mistakes made getting them.

| Architecture | Example |
|---|---|
| llama | TinyLlama-1.1B |
| mistral | Mistral-7B-v0.1 |
| phi3 | Phi-3-mini-4k (fused projections) |
| gemma2 | gemma-2-2b (sandwich norms, head_dim 256) |
| qwen2 | Qwen2.5-0.5B |
| qwen3_moe | Qwen3-30B-A3B |
| olmoe | OLMoE-1B-7B |

## Install

Rust, and the CUDA driver -- the driver API, not the toolkit runtime. On a
Linux/CUDA host the workspace manifest differs, because `zeru-metal` does
not build off macOS:

```
git clone <repo> && cd zeru
cp Cargo-linux.toml Cargo.toml        # Linux/CUDA hosts only
cargo build --release
```

Recompiling kernels needs `nvcc`; the checked-in PTX is enough to run:

```
cd zeru-cuda/kernels && nvcc -ptx -arch=sm_80 -O3 offset.cu -o offset.ptx
```

`-arch` must match the card: `sm_80` for A100, `sm_89` for L40S, `sm_90`
for H100.

## Use

One command fronts everything:

```
$ zeru
zeru — an inference engine with no dependencies
  3 models ready, 6.83 GB
    phi3 4b g64            2.29 GB  1407af
    mistral 4b g64         4.26 GB  0f6469
    qwen2 4b g64           0.28 GB  e43cf7

$ zeru get Qwen/Qwen2.5-0.5B-Instruct   # fetch a checkpoint
$ zeru build model-qwen2.5-0.5b-instruct
  0.95 GB -> 0.48 GB in 6.7 s

$ zeru chat qwen2 "Water boils at"
Water boils at 100 degrees Celsius.

$ zeru serve qwen2 --port 8080
  http://127.0.0.1:8080/v1/chat/completions
```

The server speaks `/v1/chat/completions` and `/v1/completions`, with SSE
streaming, `temperature`, `top_k`, `top_p` and `seed`. Any OpenAI client
works against it.

A model name is the architecture, a file prefix, or six characters of the
id. Ambiguity is an error rather than a guess: serving the wrong model
produces fluent output and no complaint.

### Quantisation

Zeru quantises its own weights -- 4-bit affine, group 64 by default -- so a
raw BF16 checkpoint compiles directly with no MLX in the pipeline. Measured
against the raw weights, ours is slightly tighter than MLX's on every
tensor (9.38% relative RMS against 9.53%), and ~9% is the 4-bit floor
rather than a defect.

`--group` trades size for accuracy:

```
  group 32    8.07% error   0.625 bytes/weight
  group 64    9.38%         0.562
  group 128  10.69%         0.531
```

### Larger than memory

An MoE model can stream its experts from disk, holding a bounded working
set. Qwen3-30B runs on 1.02 GB of its 17.17 GB with byte-identical output.
The cost is real -- a host read is 26.71 GB/s against VRAM's 675.63 -- and
`BENCH.md` records where it goes.

## Crates

| Crate | Purpose | GPU needed |
|---|---|---|
| `zeru-format` | Artifact format: the compiler/runtime contract | no |
| `zeru-compile` | `zeruc`, the quantiser, the tokeniser, the `zeru` CLI | no |
| `zeru-runtime` | mmap loader, raw syscalls | no |
| `zeru-cache` | Expert cache: LFU over threaded `pread` | no |
| `zeru-cachesim` | Cache policy simulator | no |
| `zeru-cuda` | CUDA backend: kernels, batching, HTTP server | **yes** |
| `zeru-metal` | Metal backend -- predates the current format | **yes** |

`zeru-metal` has not been run since the CUDA work began and is behind the
artifact format. It compiles; it is not current.

## Design decisions

See `DECISIONS.md`. The short version: Rust for compiler and runtime so they
share one definition of the artifact format; Metal first because that was the
development machine; CUDA second because that is where deployment happens;
no PyTorch, ggml or ONNX because an engine that pulls 734 packages is not a
stack you own.

## Testing

```
cargo test --release
```

79 tests. The 36 in `zeru-metal` need a real GPU and will not run in CI --
GitHub's macOS runners have no Metal access. CI builds everything and runs
the 43 portable tests; the GPU tests are run locally.
