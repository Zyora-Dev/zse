import sys, time
from huggingface_hub import snapshot_download
for attempt in range(1, 9):
    try:
        p = snapshot_download(
            "mlx-community/Qwen3-30B-A3B-4bit",
            max_workers=1,              # sequential: avoids rate-limit stalls
            resume_download=True,
        )
        print("DONE", p, flush=True)
        break
    except Exception as e:
        print(f"attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(10)
