# Aries — Competitive Landscape (Dec 2026)

Goal: run bigger models with less memory, locally and in cloud.

## The incumbents

| Project | What it actually is | Memory trick | Where it wins | Where it breaks |
|---|---|---|---|---|
| **vLLM** | Production server, GPU-only | PagedAttention (KV as OS-style pages) | High concurrency, datacenter | **No CPU offload** — model must fit in VRAM. Irrelevant for 16GB consumer. |
| **SGLang** | Production server | RadixAttention (prefix-tree KV reuse) + PagedAttn | RAG/agentic with shared prefixes; ~29% over vLLM on H100 | Same: GPU-resident, datacenter-shaped |
| **llama.cpp** | C++ engine, runs anywhere | GGUF quant + per-layer CPU/GPU offload + mmap | Best raw memory footprint; the only real low-RAM story | Weak concurrency (fixed slots), poor GPU util, config hell |
| **Ollama** | llama.cpp/MLX wrapper | inherits theirs | UX, one-command | Thin layer; defaults to MLX only >32GB RAM, llama.cpp Metal below |
| **MLX** | Apple's array framework | Unified memory, no copies | Fastest on Apple Silicon; Neural Accel prefill 3.6-4x M4 | **All-or-nothing model loading** — no layer offload. Dead on 16GB for big models. |
| **Unsloth** | *Training*, not serving | Hand-written Triton kernels, LoRA/QLoRA | 2-5x faster FT, 70% less VRAM | **CUDA-only.** Not a competitor to inference. Not available on your M5. |
| **KTransformers** | CPU/GPU hybrid MoE | Expert Deferral, AMX kernels | 1.66-2.56x over llama.cpp on MoE | **DRAM-resident** — assumes 200GB+ system RAM |

**Key correction:** Unsloth is a fine-tuning accelerator, not an inference engine. It's not in the same category as vLLM. The real inference axis is vLLM/SGLang (cloud, GPU-rich) vs llama.cpp/MLX (local, memory-poor).

## The actual frontier: MoE expert streaming

This is where the live research is, and it's the most promising lever.

The insight: a MoE router picks ~8 of 128 experts per token, **and the router finishes before expert compute starts** — a natural prefetch window.

- **llama.cpp #27149** — expert-aware NVMe streaming. Qwen3-30B-A3B: per-layer I/O 263MB -> 31MB (11.4x). Prototype "TinyGiant" 4.7 tok/s on ~2GB RAM.
- **llama.cpp #23324** (Apple Silicon!) — Metal slot pool, experts paged from GGUF via pread. Qwen3-30B-A3B-Q6_K at **13 tok/s on an M1 Pro 16GB**. Profiling 10 tokens + pinning top-N experts -> 42% hit rate; +LRU -> 56%.
- **SSD-LLaMA** (arXiv 2609.18110) — trillion-param MoE at 1+ tok/s on consumer PC. Caveat: only ~5% of SSD->VRAM latency hideable; 1 tok/s is feasibility, not usability.
- **HF Transformers** — 180B MoE in 32GB RAM via SSD expert streaming. LRU hard to beat; speculative expert prefetch during idle SSD time helps.

Warning from the literature: SSD offload can cost up to **~12x per-token energy** vs HBM.

## Where KV cache sits

KV cache now often exceeds weight memory at long context. Llama 3.1 70B: ~0.33 MB/token -> 42GB at 128K.

Mitigation order by impact:
1. Reduce context
2. Quantize KV to Q8/Q4 (FP8 halves, NVFP4 quarters)
3. Prefer GQA/MLA over MHA (MLA: 2.7-4.7x reduction)
4. Offload KV to CPU — last resort

SOTA: HIGGS (VQ + Hadamard), KVQuant (FP16 attention sink + aggressive rest), TailorKV (per-layer quant-friendly vs sparsity-friendly split), ShadowKV (low-rank pre-RoPE keys on GPU, values on CPU).

## The non-technical gap (possibly the bigger opportunity)

Developer complaints, ranked:
1. **Setup friction** — hours of research on quant formats, context lengths, backends before running anything. Downloading models that don't fit.
2. **Fragmentation** — llama.cpp/Ollama/LM Studio/MLX/vLLM, each with different tradeoffs and formats.
3. **Silent divergence** — swapping attention backend causes top-1 token flips. A nightly vLLM container = 734 packages.
4. **Quantization silently degrades tool calling and code** — exactly where it matters most.
5. **No capacity planning** — nothing tells you "this model at this context will fit at N tok/s on your machine."

## Candidate wedges for Aries

**A. Apple-Silicon-first MoE expert streaming engine.**
MLX is all-or-nothing; llama.cpp's Metal expert paging is a PoC in a discussion thread. 13 tok/s for a 30B on 16GB is already proven possible. Nobody has productized this.

**B. The capacity planner / "will it fit" layer.**
Solve pain #1 and #5 before the model downloads. Predictive, hardware-aware. Low technical risk, high adoption value, good wedge into a bigger stack.

**C. Unified local<->cloud runtime with one memory model.**
Same API, same quant format, runs on 16GB Mac or an H100 cluster, spills across the boundary. Nobody owns this seam.

**D. Quantization that protects tool-calling/code paths.**
Mixed-precision guided by what actually breaks. Research-heavy, high risk, high differentiation.

My read: **A + B** is the strongest opening. A is a real technical moat with proven feasibility on exactly your hardware; B is the adoption on-ramp.
