"""Pre-download a HuggingFace model with retries (for flaky connections).

    python scripts/fetch_model.py ProsusAI/finbert [--tries 50]
"""
import argparse
import time

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--tries", type=int, default=50)
args = ap.parse_args()
for attempt in range(1, args.tries + 1):
    try:
        path = snapshot_download(args.repo_id, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
        print(f"OK {args.repo_id} -> {path}")
        break
    except Exception as e:  # network errors: resume on the next attempt
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(10)
else:
    raise SystemExit(f"FAILED to download {args.repo_id}")
