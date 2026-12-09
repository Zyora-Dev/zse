<div align="center">

# ZSE — Zyora Server Engine

**An LLM inference engine with no third-party dependencies.**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange)](https://www.rust-lang.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-success)](#no-dependencies-means-no-dependencies)
[![Backends](https://img.shields.io/badge/backends-CUDA%20%7C%20Metal-informational)](#backends)

[Website](https://zyoralabs.com) · [Sponsor](https://github.com/sponsors/Zyora-Dev)

</div>

---

ZSE compiles a HuggingFace checkpoint into a single mapped artifact and
executes it. No PyTorch, no ggml, no ONNX, no candle. The GPU APIs are
hand-bound: the CUDA driver API through its C ABI, Metal through
`objc_msgSend`. The quantiser, the tokenizer, the kernels, the scheduler
and the HTTP server are all in this repository.

Three things it is built for: **fast cold start**, **running models
larger than memory**, and **throughput**.

## Quick start

```bash
cargo build --release

./target/release/zeru get Qwen/Qwen2.5-0.5B-Instruct   # fetch a checkpoint
./target/release/zeru build model-qwen2.5-0.5b-instruct # compile it
./target/release/zeru chat qwen2 "What is the capital of France?"
```

```
The capital of France is Paris.
```

Serving speaks the OpenAI API, so existing clients work unchanged:

```bash
./target/release/zeru serve qwen2 --port 8080
```

```bash
curl localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"Name one colour."}]}'
```

## Commands

| | |
|---|---|
| `zeru ls` | what is on this machine |
| `zeru get <org/model>` | fetch a checkpoint from HuggingFace |
| `zeru build <dir>` | compile a checkpoint into an artifact |
| `zeru serve <name>` | serve it, OpenAI-compatible |
| `zeru chat <name>` | one prompt, one answer |
| `zeru show <name>` | what is inside an artifact |
| `zeru rm <name>` | delete an artifact |

A `<name>` is any unambiguous prefix: `zeru serve qwen` is enough.

## Backends

| | CUDA | Metal |
|---|---|---|
| single-sequence decode | ✅ | ✅ |
| batched serving | ✅ | ✅ |
| continuous batching | ✅ | ✅ |
| OpenAI HTTP API | ✅ | ✅ |
| sampling (temperature / top-k / top-p / seed) | ✅ | ✅ |
| paged attention | ✅ | ✅ |
| chunked prefill | ✅ | — |
| multi-GPU | ✅ | — |
| CUDA graphs | ✅ | n/a |

ROCm is not supported.

## Verified

Every architecture below is checked by comparing `serve` against `run`
on the same artifact, at batch widths 1, 4 and 8, asserting on the token
ids rather than on whether a reply arrived.

**CUDA** (A100, 11 artifacts): llama, mistral, phi3, gemma2, qwen2,
qwen3_moe, olmoe.

**Metal** (Apple Silicon, 4 artifacts): llama, gemma2, qwen2, olmoe —
each producing token-for-token identical output to the CUDA runtime on
the same bytes.

```
./scripts/check.sh

  harness     6 passed     the test harness can detect its own failures
  unit      169 passed
  parity     11 passed     serve == run, every artifact, every width
  sampling    7 passed     seeds reproduce, top-k/top-p actually cut
  hostile     7 passed     malformed JSON, oversized bodies, 20 concurrent
  all stages passed
```

## How it works

A checkpoint is compiled once, ahead of time, into a `.zeru` artifact: a
header, a flat op tape, a tensor table and the quantised weights. At run
time the engine opens the file, validates the header, maps it, and
executes the tape. There is no graph construction, no module tree and no
Python at startup — the work a conventional engine does on every launch
has already happened.

**Quantisation** is 4-bit MLX-style affine: `value = nibble * scale +
bias`, eight nibbles to a `u32`, group size 64 by default. `qcompare`
measures our error against MLX's on the same weights, dequantising both
against the original BF16 rather than judging by sample completions:

```bash
cargo run --release --bin qcompare -- <raw-checkpoint> <mlx-checkpoint>
```

**Behaviour travels in the artifact, not in the code.** Whether a model
uses GeLU or SiLU, offset-one norm weights, sandwich norms, sliding
windows, logit softcapping or additive attention biases is read from the
checkpoint by the compiler and recorded as flags. The runtime never asks
what family a model belongs to, so a new model is a compiler change
rather than a runtime one.

**The KV cache is paged** — fixed-size blocks plus a per-sequence block
table — which is what lets many sequences share one pool without each
reserving its worst case. Sequences are admitted and retired every step,
so a finished request frees its slot immediately rather than the whole
batch waiting for its slowest member.

## No dependencies means no dependencies

```toml
[dependencies]
```

That is the whole dependency section of every crate in this workspace.
The CUDA driver API is bound through its C ABI and the PTX is compiled
by `nvcc` at build time; Metal is bound through `objc_msgSend` with the
shaders inline as MSL source. Safetensors parsing, BPE and SentencePiece
tokenisation, the quantiser and the HTTP server are all implemented
here.

## Layout

| | |
|---|---|
| `zeru-format/` | the artifact format: header, tape, tensor table, tokenizer |
| `zeru-compile/` | checkpoint → artifact, the quantiser, and the `zeru` CLI |
| `zeru-runtime/` | mapping, the continuous-batching scheduler, the HTTP layer |
| `zeru-cuda/` | the CUDA backend and its kernels |
| `zeru-metal/` | the Metal backend and its shaders |
| `zeru-cache/` | the expert cache, for models larger than memory |
| `zeru-cachesim/` | replaying traces against cache policies, offline |
| `scripts/` | the test suite — `./scripts/check.sh` runs all of it |

`zeru-runtime` holds what both backends share. The scheduler and the
HTTP layer live there rather than in a backend, so a fix to continuous
batching lands on CUDA and Metal at once.

## Requirements

- Rust (stable)
- For CUDA: an NVIDIA driver and the CUDA toolkit for `nvcc`. The PTX is
  built for `sm_80` by default; set `ZERU_CUDA_ARCH` for another target.
- For Metal: Apple Silicon

## License

Apache-2.0.
