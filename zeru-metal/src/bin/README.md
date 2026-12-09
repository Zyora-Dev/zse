# Benchmarks

**Every benchmark here must use real checkpoint weights or data with
realistic entropy.**

Buffers filled with a single repeated value (`vec![0x5A5A5A5A; n]`) are
cached by the GPU and report bandwidth the real model never sees. That
mistake produced a recorded 114 GB/s for the MoE kernels where the true
figure on real weights was 35.5 GB/s -- a 3x overstatement that stood in
BENCH.md until a control measurement caught it.

If a benchmark reports a figure above the measured roofline (130 GB/s on
M5, 1607 GB/s on A100), it is measuring cache, not memory.

| Binary | Data source | Notes |
|---|---|---|
| `stages` | real checkpoint | per-kernel cost of a decode step |
| `bench_attn2` | pseudo-random KV | distinct values, not a constant |
| `bench_roofline` | n/a | establishes the ceiling |
| `bench_sync` | n/a | command buffer overhead |
| `verify_mlx` | real checkpoint | correctness against MLX output |
| `generate` | real checkpoint | end-to-end |
| `generate_streaming` | real checkpoint | end-to-end with the expert cache |

`bench_moe` and `bench_q4` were removed: both filled buffers with a
repeated constant and reported inflated numbers.
