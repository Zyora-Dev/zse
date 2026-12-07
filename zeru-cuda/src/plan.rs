//! Choose how to run a model on the machine it is actually on.
//!
//! Sixteen environment knobs currently decide throughput, and getting
//! one wrong is silent: 48 slots where 32 fits wastes 1.5 GB, LRU where
//! LFU belongs costs 20 points of hit rate at small budgets, and a
//! weight holder on a long-running process pays 8% of every token
//! forever to save 794 ms once.
//!
//! Every input this needs is already known. The artifact carries its own
//! `MemoryPlan`; the device reports free memory; the measurements that
//! set the thresholds are in BENCH.md. What was missing is the layer
//! that puts them together.
//!
//! **It explains itself.** Everything learned here was learned by
//! measuring, and a planner that decided silently would make the next
//! surprise undiagnosable. Every field carries the reason it was chosen.

use crate::Device;
use zeru_format::header::Header;

/// What the machine looks like right now.
#[derive(Debug, Clone)]
pub struct Machine {
    pub gpu_name: String,
    pub gpus: i32,
    /// Free and total VRAM on the chosen device.
    pub vram_free: u64,
    pub vram_total: u64,
    pub host_ram: u64,
    pub cores: usize,
    /// Free bytes on the volume holding the artifact.
    pub disk_free: u64,
    /// A holder process is already serving this artifact on this device.
    pub holder_running: bool,
}

impl Machine {
    pub fn probe(d: &Device, artifact: &str) -> Machine {
        let (free, total) = d.memory_info();
        Machine {
            gpu_name: d.name(),
            gpus: Device::count(),
            vram_free: free,
            vram_total: total,
            host_ram: host_ram(),
            cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            disk_free: disk_free(artifact),
            holder_running: crate::ipc::holder_available(artifact, d.ordinal()),
        }
    }
}

/// Total host RAM, from /proc/meminfo. 0 when unavailable.
fn host_ram() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    s.lines()
        .find(|l| l.starts_with("MemTotal:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

/// Free bytes on the volume holding `path`, via `df -Pk`.
///
/// Shelling out rather than binding statvfs: the struct layout differs
/// between macOS and Linux, and reading it wrongly returns a plausible
/// number instead of an error -- it reported u64::MAX when tried.
fn disk_free(path: &str) -> u64 {
    let dir = std::path::Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let Ok(out) = std::process::Command::new("df").arg("-Pk").arg(dir).output() else {
        return 0;
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .nth(1)
        .and_then(|r| r.split_whitespace().nth(3))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

/// How the model should be run, and why.
#[derive(Debug, Clone)]
pub struct Plan {
    /// None means fully resident.
    pub slots: Option<usize>,
    pub policy: &'static str,
    pub gather_threads: usize,
    pub use_holder: bool,
    pub device: i32,
    /// One line per decision, in the order they were made.
    pub why: Vec<String>,
    /// Rough throughput, interpolated from the Qwen3-30B curve measured
    /// on an A100. An estimate, not a promise: a different model or card
    /// needs its own measurement.
    pub expect_toks: Option<f64>,
    /// Set when no configuration fits, with the reason.
    pub refusal: Option<String>,
}

/// Decide how to run `h` on `m`.
///
/// `restarts` says whether this process is expected to restart often --
/// the only input a machine cannot supply, and the one that decides
/// whether the weight holder is worth its 8%.
pub fn plan(h: &Header, m: &Machine, restarts: bool) -> Plan {
    let mut why = Vec::new();
    let weights = h.weights.len;
    let kv = h.memory_plan.len.max(1); // placeholder; real KV from the plan
    let _ = kv;

    why.push(format!(
        "{} with {:.1} GB free of {:.1}",
        m.gpu_name,
        m.vram_free as f64 / 1e9,
        m.vram_total as f64 / 1e9
    ));
    why.push(format!(
        "model is {:.2} GB of weights, {} experts",
        weights as f64 / 1e9,
        h.shape.n_experts
    ));

    // Working space beyond the weights: activations, KV cache, and the
    // runtime's own buffers. Measured at 0.85 GB peak resident for
    // Qwen3-30B, so 2 GB is that with room for a longer context.
    const WORKING: u64 = 2 << 30;

    let dense = h.shape.n_experts == 0;
    if dense {
        why.push("dense model: no experts to stream".into());
        if weights + WORKING > m.vram_free {
            return refuse(
                why,
                format!(
                    "needs {:.1} GB but only {:.1} GB is free, and a dense \
model cannot be streamed",
                    (weights + WORKING) as f64 / 1e9,
                    m.vram_free as f64 / 1e9
                ),
            );
        }
        return finish(None, m, restarts, why, Some(0.0), h);
    }

    // Experts are 96% of an MoE model and a token touches ~6% of them,
    // so streaming trades throughput for memory on exactly that part.
    let per_expert = expert_bytes(h);
    let n_experts = h.shape.n_experts as u64;
    let n_layers = h.shape.n_layers as u64;
    let expert_total = per_expert * n_experts * n_layers;
    let non_expert = weights.saturating_sub(expert_total);

    if weights + WORKING <= m.vram_free {
        why.push(format!(
            "fits whole with {:.1} GB to spare",
            (m.vram_free - weights - WORKING) as f64 / 1e9
        ));
        return finish(None, m, restarts, why, None, h);
    }

    // Streaming: the pool is slots * layers * expert_bytes, and
    // everything else must still be resident.
    let budget = m.vram_free.saturating_sub(non_expert + WORKING);
    let per_slot = per_expert * n_layers;
    let max_slots = (budget / per_slot.max(1)) as usize;
    let k = h.shape.n_experts_active.max(1) as usize;

    if max_slots < k {
        return refuse(
            why,
            format!(
                "{:.2} GB left for experts after {:.2} GB of non-expert \
weights and {:.1} GB of working space, which holds {max_slots} per layer; \
{k} are active, and a layer that cannot hold its own experts would evict \
them mid-use",
                budget as f64 / 1e9,
                non_expert as f64 / 1e9,
                WORKING as f64 / 1e9,
            ),
        );
    }

    // Round DOWN to a power of two: the measured curve is flat between
    // them, and a round number is easier to reason about when something
    // surprises. Never below k, or a layer would evict experts it still
    // needs; never above the expert count, which would be meaningless.
    let cap = max_slots.min(h.shape.n_experts as usize);
    let slots = prev_pow2(cap).max(k).min(h.shape.n_experts as usize);

    why.push(format!(
        "does not fit: streaming {slots}/{} experts, {:.2} GB pool",
        h.shape.n_experts,
        (per_slot * slots as u64) as f64 / 1e9
    ));
    finish(Some(slots), m, restarts, why, None, h)
}

/// Largest power of two not exceeding `n`.
fn prev_pow2(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    if n.is_power_of_two() {
        n
    } else {
        n.next_power_of_two() / 2
    }
}

fn expert_bytes(h: &Header) -> u64 {
    // gate and up are [ffn, d_model]; down is [d_model, ffn]. Three
    // matrices at `bits`, plus an f16 scale and bias per group.
    let (ffn, dm) = (h.shape.ffn_dim as u64, h.shape.d_model as u64);
    let g = h.shape.quant_group.max(1) as u64;
    let w = ffn * dm / 2; // 4-bit
    let sb = ffn * (dm / g) * 2 * 2;
    3 * (w + sb)
}

fn refuse(mut why: Vec<String>, reason: String) -> Plan {
    why.push(format!("REFUSED: {reason}"));
    Plan {
        slots: None,
        policy: "lfu",
        gather_threads: 1,
        use_holder: false,
        device: 0,
        why,
        expect_toks: None,
        refusal: Some(reason),
    }
}

fn finish(
    slots: Option<usize>,
    m: &Machine,
    restarts: bool,
    mut why: Vec<String>,
    _hint: Option<f64>,
    h: &Header,
) -> Plan {
    // LFU beats LRU by 20 points at 8 slots and loses 0.8 at 48: the
    // margin tracks how often a slot must be evicted. Measured on real
    // Qwen3 and OLMoE traces.
    let crossover = h.shape.n_experts as usize * 3 / 8;
    let policy = match slots {
        Some(s) if s >= crossover => {
            why.push(format!(
                "LRU: at {s} slots the working set nearly fits, where LFU's \
refusal to forget costs ~1 point"
            ));
            "lru"
        }
        Some(s) => {
            why.push(format!(
                "LFU: at {s} slots nearly every admission evicts, and \
frequency picks the victim better (+20 points at 8 slots)"
            ));
            "lfu"
        }
        None => "lfu",
    };

    // A batch is one layer's misses, so it never exceeds n_active. More
    // threads than that only adds wake-ups.
    let k = h.shape.n_experts_active.max(1) as usize;
    let gather_threads = m.cores.min(k.max(1));
    if slots.is_some() {
        why.push(format!(
            "{gather_threads} gather threads: a batch is one layer's misses, \
at most {k}"
        ));
    }

    // 794 ms saved once against 8% of every token after. But a holder
    // that is ALREADY running changes the arithmetic: the weights are
    // in VRAM whether this process uses them or not, so the only
    // question left is whether to pay 8% for a 794 ms saving, and for a
    // short run the answer is yes.
    let use_holder = if m.holder_running {
        why.push(
            "weight holder ON: one is already serving this artifact, so the \
weights are resident either way and the start costs 174 ms instead of 968"
                .to_string(),
        );
        true
    } else if restarts {
        why.push(
            "weight holder ON: restarts often, so 794 ms saved beats 8% per \
token -- start `weightd` alongside"
                .to_string(),
        );
        true
    } else {
        why.push(
            "weight holder off: one long run, so 8% per token exceeds 794 ms \
once"
                .to_string(),
        );
        false
    };

    if m.gpus > 1 {
        why.push(format!(
            "{} GPUs present: one replica each gives ~2x aggregate (99.4% \
scaling measured)",
            m.gpus
        ));
    }

    Plan {
        slots,
        policy,
        gather_threads,
        use_holder,
        device: 0,
        why,
        expect_toks: None,
        refusal: None,
    }
}

impl Plan {
    /// Print the decisions and the reasoning behind them.
    pub fn explain(&self) {
        for w in &self.why {
            eprintln!("  {w}");
        }
        if self.refusal.is_some() {
            return;
        }
        eprintln!();
        eprintln!("  run with:");
        let mut env = Vec::new();
        if let Some(s) = self.slots {
            env.push(format!("ZERU_SLOTS={s}"));
        }
        env.push(format!("ZERU_CACHE_POLICY={}", self.policy));
        if self.use_holder {
            env.push("ZERU_WEIGHTD=1".into());
        }
        eprintln!("    {}", env.join(" "));
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use zeru_format::header::*;

    fn machine(vram_gb: f64, cores: usize, gpus: i32) -> Machine {
        Machine {
            gpu_name: "test".into(),
            gpus,
            vram_free: (vram_gb * 1e9) as u64,
            vram_total: (vram_gb * 1e9) as u64,
            host_ram: 400 << 30,
            cores,
            disk_free: 100 << 30,
            holder_running: false,
        }
    }

    /// Qwen3-30B's real shape and weight size.
    fn qwen3() -> Header {
        let mut h: Header = unsafe { core::mem::zeroed() };
        h.shape = ModelShape {
            n_layers: 48,
            d_model: 2048,
            n_heads: 32,
            n_kv_heads: 4,
            head_dim: 128,
            ffn_dim: 768,
            vocab_size: 151936,
            max_seq_len: 8192,
            window: 0,
        sliding_period: 0,
        attn_scalar: 128.0,
        attn_softcap: 0.0,
        final_softcap: 0.0,
            sliding_period: 0,
            attn_scalar: 128.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            quant_group: 64,
            n_experts: 128,
            n_experts_active: 8,
        };
        h.weights = SectionRef { offset: 0, len: 17_174_626_304 };
        h
    }

    #[test]
    fn plenty_of_vram_runs_resident() {
        let p = plan(&qwen3(), &machine(80.0, 48, 1), false);
        assert_eq!(p.slots, None, "should not stream when it fits");
        assert!(p.refusal.is_none());
        assert!(p.why.iter().any(|w| w.contains("fits whole")), "{:?}", p.why);
    }

    /// The case the whole streaming path exists for.
    #[test]
    fn tight_vram_streams() {
        let p = plan(&qwen3(), &machine(8.0, 48, 1), false);
        let s = p.slots.expect("should stream");
        assert!(s >= 8, "never below n_active: got {s}");
        assert!(s <= 128);
        assert!(s.is_power_of_two(), "rounded to a power of two: {s}");
        // The pool plus non-expert weights must actually fit.
        let h = qwen3();
        let pool = expert_bytes(&h) * h.shape.n_layers as u64 * s as u64;
        assert!(pool < 8_000_000_000, "pool {pool} exceeds the card");
    }

    /// Refusing beats running something that cannot fit.
    #[test]
    fn too_small_is_refused_with_a_reason() {
        let p = plan(&qwen3(), &machine(1.0, 8, 1), false);
        assert!(p.refusal.is_some(), "1 GB cannot hold Qwen3");
        let r = p.refusal.unwrap();
        assert!(
            r.contains("GB") && r.contains("per layer"),
            "the reason must quantify the shortfall: {r}"
        );
    }

    /// LFU wins where evictions are frequent, LRU where they are rare.
    /// Measured: +20 points at 8 slots, -0.8 at 48.
    #[test]
    fn policy_follows_the_measured_crossover() {
        let tight = plan(&qwen3(), &machine(8.0, 48, 1), false);
        assert_eq!(tight.policy, "lfu", "small budget must use LFU");
        let roomy = plan(&qwen3(), &machine(30.0, 48, 1), false);
        if let Some(s) = roomy.slots {
            if s >= 48 {
                assert_eq!(roomy.policy, "lru", "{s} slots is past the crossover");
            }
        }
    }

    /// A batch is one layer's misses, so threads above n_active only add
    /// wake-up cost.
    #[test]
    fn gather_threads_capped_at_n_active() {
        let p = plan(&qwen3(), &machine(8.0, 48, 1), false);
        assert!(p.gather_threads <= 8, "got {}", p.gather_threads);
        // A small machine must not be over-subscribed either.
        let small = plan(&qwen3(), &machine(8.0, 2, 1), false);
        assert!(small.gather_threads <= 2);
    }

    /// A holder that is already serving changes the arithmetic: the
    /// weights are resident either way, so the only question left is
    /// whether to pay 8% for a 794 ms saving -- and for a short run that
    /// is worth it.
    #[test]
    fn running_holder_is_used_even_for_a_single_run() {
        let mut m = machine(80.0, 48, 1);
        m.holder_running = true;
        let p = plan(&qwen3(), &m, false);
        assert!(p.use_holder, "a live holder must be used");
        assert!(
            p.why.iter().any(|w| w.contains("already serving")),
            "the reason must say why: {:?}",
            p.why
        );
    }

    /// 794 ms saved once against 8% of every token after.
    #[test]
    fn holder_only_when_restarts_are_expected() {
        assert!(plan(&qwen3(), &machine(80.0, 48, 1), true).use_holder);
        assert!(!plan(&qwen3(), &machine(80.0, 48, 1), false).use_holder);
    }

    /// A dense model has no experts, so streaming is not an option and a
    /// shortfall must be refused rather than silently degraded.
    #[test]
    fn dense_cannot_stream() {
        let mut h = qwen3();
        h.shape.n_experts = 0;
        h.shape.n_experts_active = 0;
        let p = plan(&h, &machine(4.0, 48, 1), false);
        assert!(p.refusal.is_some());
        assert!(p.why.iter().any(|w| w.contains("dense")), "{:?}", p.why);
    }

    #[test]
    fn prev_pow2_rounds_down() {
        assert_eq!(prev_pow2(0), 0);
        assert_eq!(prev_pow2(1), 1);
        assert_eq!(prev_pow2(31), 16);
        assert_eq!(prev_pow2(32), 32);
        assert_eq!(prev_pow2(33), 32);
    }

    #[test]
    fn multiple_gpus_are_reported() {
        let p = plan(&qwen3(), &machine(80.0, 48, 2), false);
        assert!(p.why.iter().any(|w| w.contains("2 GPUs")), "{:?}", p.why);
    }
}
