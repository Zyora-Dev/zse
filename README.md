# Zeru

An inference engine for MoE language models. Own compiler, own kernels, own
runtime, no third-party dependencies.

Two goals: **fast cold start** and **running models larger than memory**.

## Status

Runs OLMoE-1B-7B-4bit on Apple Silicon, producing output byte-identical to
MLX. Experts stream from disk, so only a bounded working set is resident.

| | |
|---|---|
| Throughput | ~89 tok/s (MLX: ~155 on the same machine) |
| Artifact open | 8 us for a 12.89 GB file |
| Expert cache | 0.91 GB resident of 3.62 GB of weights |
| Dependencies | none |

Measurements are on an M5 with 16 GB unified memory. See `BENCH.md` for
method, numbers, and the mistakes made getting them.

## Crates

| Crate | Purpose | GPU needed |
|---|---|---|
| `zeru-format` | Artifact format: the compiler/runtime contract | no |
| `zeru-runtime` | mmap loader, raw syscalls | no |
| `zeru-cache` | Expert cache: LRU over threaded `pread` | no |
| `zeru-cachesim` | Cache policy simulator | no |
| `zeru-metal` | Metal backend, kernels, model | **yes** |

## Running it

Needs a model checkpoint in MLX 4-bit format:

```
cargo build --release

# Generate (token ids in, token ids out)
./target/release/generate <model-dir> "510,5347,273,6181,310" 20

# Stream experts from disk instead of uploading all of them
./target/release/pack_experts <model-dir> /tmp/experts.bin
./target/release/generate_streaming <model-dir> /tmp/experts.bin \
    "510,5347,273,6181,310" 20 16
```

Tokenisation is not implemented; the IDs above come from the model's own
tokeniser.

## Design decisions

See `DECISIONS.md`. The short version: Rust for compiler and runtime so they
share one definition of the artifact format; Metal first because that is the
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
