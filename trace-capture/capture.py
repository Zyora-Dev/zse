"""Capture real MoE routing from Qwen3-30B-A3B.

Wraps each Qwen3MoeSparseMoeBlock and records the expert indices it actually
selects, using the identical computation from mlx_lm/models/qwen3_moe.py:

    gates = softmax(self.gate(x))
    inds  = argpartition(gates, kth=-k)[..., -k:]

We call the real gate and reproduce that selection, so the trace is the
model's true routing, not an approximation of it.
"""
import json, struct, sys, time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, generate

MODEL_DIR = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "model-olmoe"
TRACE_MAGIC = b"ZTRC"


class Tap:
    __slots__ = ("rows", "k")
    def __init__(self, k):
        self.rows = []   # each entry: list of expert ids for one position
        self.k = k


def install(model, style):
    """Record routing by wrapping each MoE block's `gate` module.

    NOTE: assigning to `instance.__call__` does NOT work in Python -- special
    methods are resolved on the class, so `mlp(x)` bypasses an instance
    attribute entirely. We therefore wrap `mlp.gate`, which is called as a
    normal attribute (`self.gate(x)`) and so does respect the override.

    The wrapper sees the gate's logits and reproduces the model's own top-k
    selection exactly, matching the source in mlx_lm/models/.
    """
    layers = getattr(model, "layers", None) or model.model.layers
    taps = []
    for blk in layers:
        mlp = getattr(blk, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate") or not hasattr(mlp, "switch_mlp"):
            continue  # dense layer
        tap = Tap(mlp.top_k)
        taps.append(tap)

        gate = mlp.gate
        k = mlp.top_k

        class GateTap:
            """Callable stand-in for the gate Linear layer."""
            def __init__(self, inner, tap, k, style):
                self._inner, self._tap, self._k, self._style = inner, tap, k, style
            def __call__(self, x):
                logits = self._inner(x)
                k = self._k
                if self._style == "olmoe":
                    # olmoe.py: softmax(axis=1); argpartition(-w, kth=k-1)[..., :k]
                    w = mx.softmax(logits, axis=1, precise=True)
                    inds = mx.argpartition(-w, kth=k - 1, axis=-1)[..., :k]
                else:
                    # qwen3_moe.py: softmax(axis=-1); argpartition(g, kth=-k)[..., -k:]
                    g = mx.softmax(logits, axis=-1, precise=True)
                    inds = mx.argpartition(g, kth=-k, axis=-1)[..., -k:]
                mx.eval(inds)
                flat = inds.reshape(-1, k).tolist()
                self._tap.rows.extend([int(e) for e in row] for row in flat)
                return logits
            def __getattr__(self, name):
                return getattr(self._inner, name)

        mlp.gate = GateTap(gate, tap, k, style)
    return taps


def write_trace(path, taps, n_experts, skip_prefill_per_prompt):
    n_layers = len(taps)
    k = taps[0].k
    lens = [len(t.rows) for t in taps]
    if len(set(lens)) != 1:
        print(f"  WARNING: layers recorded different counts: {set(lens)}")
    n = min(lens)

    # Drop prefill positions: they are batched and not representative of
    # the decode-time access pattern the cache must serve.
    start = skip_prefill_per_prompt
    usable = n - start
    if usable <= 0:
        raise SystemExit(f"no decode positions recorded (n={n}, skip={start})")

    with open(path, "wb") as f:
        f.write(TRACE_MAGIC)
        f.write(struct.pack("<IIII", n_layers, n_experts, k, usable))
        for t in range(start, n):
            for l in range(n_layers):
                row = taps[l].rows[t]
                f.write(struct.pack(f"<{k}H", *row[:k]))
    return usable, n_layers, k


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "trace.bin"
    per_prompt = int(sys.argv[2]) if len(sys.argv) > 2 else 60

    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    n_experts = cfg.get("num_experts") or cfg["num_local_experts"]
    ffn = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    print(f"config: {cfg['num_hidden_layers']} layers, {n_experts} experts, "
          f"{cfg['num_experts_per_tok']} active, ffn {ffn}, "
          f"hidden {cfg['hidden_size']}", flush=True)

    print("loading model ...", flush=True)
    t0 = time.time()
    model, tokenizer = load(str(MODEL_DIR))
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    style = "olmoe" if "olmoe" in cfg.get("model_type", "").lower() else "qwen3"
    print(f"  routing style: {style}", flush=True)
    taps = install(model, style)
    print(f"  tapped {len(taps)} MoE layers", flush=True)

    # Diverse prompts. Routing is content-dependent, so a single topic
    # would overstate locality and make the cache look better than it is.
    prompts = [
        "Explain how a B-tree index speeds up database lookups.",
        "Write a Python function that merges two sorted lists.",
        "What were the main causes of the fall of the Western Roman Empire?",
        "Derive the quadratic formula by completing the square.",
        "Describe the difference between TCP and UDP for a beginner.",
        "Translate to French: The weather tomorrow will be cold and rainy.",
        "Summarize the plot of Pride and Prejudice in three sentences.",
        "How does a lithium-ion battery store and release energy?",
    ]

    first_prefill = None
    for i, p in enumerate(prompts):
        before = len(taps[0].rows)
        msgs = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        t1 = time.time()
        generate(model, tokenizer, prompt=text, max_tokens=per_prompt, verbose=False)
        added = len(taps[0].rows) - before
        if first_prefill is None:
            # prefill positions = added - generated tokens
            first_prefill = max(0, added - per_prompt)
        print(f"  prompt {i+1}/{len(prompts)}: +{added} positions "
              f"({time.time()-t1:.1f}s)", flush=True)

    n, nl, k = write_trace(out, taps, n_experts, first_prefill or 0)
    print(f"\nwrote {out}: {n} positions x {nl} layers x {k} experts")
    print(f"  {Path(out).stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
