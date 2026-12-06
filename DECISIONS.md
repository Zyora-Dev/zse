# Zeru — decisions

## Fixed

| Decision | Choice | Why |
|---|---|---|
| Name | **Zeru** | Invented, ownable; reads as "zero deps / zero cold start" |
| Compiler language | **Rust** | Shares the artifact format with the runtime; one source of truth |
| Runtime language | **Rust** | Same |
| Python's role | API + ingestion only, never in the core | `import torch` costs seconds; cold start is the headline claim |
| Third-party deps | **None.** No PyTorch, ggml, ONNX, candle | vLLM pulls 734 packages. Vendor GPU APIs are not deps. |
| First GPU backend | **Metal** | Dev machine is an M5; seconds per iteration; unified memory keeps v1 simple |
| Second GPU backend | **CUDA** | Where deployment lives. NVIDIA hardware available for validation. |
| Third | ROCm | After CUDA is real |
| First kernel | **Paged attention** | Exercises the memory plan's KV layout directly |
| Target | Local **and** cloud | Gap nobody owns: vLLM can't run on a laptop, llama.cpp can't serve a cluster |
| Headline metric | **Cold start** (process start -> first token) | Nearly unclaimed; everyone else benchmarks steady-state throughput |
| Second goal | Run models larger than memory | Crowded (llama.cpp is good) but essential for the local half |

## Open, in order

1. **Real routing trace** — in progress (OLMoE downloading). Decides whether the
   ~25 tok/s estimate is real. Blocks everything that depends on cache design.
2. **Expert cache** in Rust: pinned+LRU over threaded pread. The actual moat.
3. **Metal paged attention.**
4. **The compiler** — build after a hand-written artifact proves the format.
5. **CUDA port** — only once Metal is genuinely fast.

## Corrections made along the way

- **Unsloth is not a competitor.** It is a fine-tuning accelerator, CUDA-only,
  and does not run on Apple Silicon. The inference axis is vLLM/SGLang (cloud)
  vs llama.cpp/MLX (local).
- **vLLM and SGLang are PyTorch applications.** Confirmed from their own
  requirements files (`torch==2.14.0` / `torch==2.14.1`). They optimize
  scheduling on a framework they do not control. That is the seam Zeru attacks.
- **No Indian inference engine exists.** India has models (Sarvam, BharatGen)
  and clouds (Krutrim, Neysa) but every one sits on foreign engines. Sarvam
  benchmarks against vLLM and beats it on TTFT, which proves demand — they
  patched around the ceiling rather than replacing it.
- **mmap page faults are NOT the right streaming path.** Measured: threaded
  `pread` 7.63 GB/s vs page faults 1.80 GB/s. Expert streaming must use
  explicit threaded reads. `Residency::Mapped` stays correct for dense weights.

## Non-negotiable sequencing

Do not write kernels for a second vendor until the first is fast. Three GPU
backends early is how projects like this die.

## Toolchain findings (M5, Command Line Tools only, no Xcode)

- `xcrun metal` is **absent** — AOT shader compilation needs full Xcode (~10 GB).
- Runtime MSL compilation via `newLibraryWithSource:` **works** with the
  framework alone. Development unblocked today.
- Production cold start still wants precompiled `.metallib` in the artifact's
  kernel section, so full Xcode becomes necessary before shipping. Until then:
  runtime compile + on-disk cache.

### Device facts that constrain the design

| Property | Value | Consequence |
|---|---|---|
| SIMD width | **32** | Same as an NVIDIA warp; tiling logic should port to CUDA |
| Max buffer length | **9.53 GB** | Under the 16 GB of RAM. Weights MUST span multiple buffers — the memory planner cannot assume one arena. |
| Unified memory | yes | No host/device copies |
| Max threads/threadgroup | 1024 | |
