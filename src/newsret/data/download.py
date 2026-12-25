"""Download FNSPID files from the HuggingFace Hub (dataset ``Zihan1004/FNSPID``).

Sizes (Oct 2026):
  Stock_news/All_external.csv           5.7 GB   (mostly Benzinga headlines)
  Stock_news/nasdaq_exteral_data.csv   23.2 GB   (nasdaq.com articles + summaries)
  Stock_price/full_history.zip          0.6 GB   (one CSV per ticker, daily OHLCV + adj close)
"""
from __future__ import annotations

from pathlib import Path

REPO_ID = "Zihan1004/FNSPID"


def download_files(filenames: list[str], raw_dir: str | Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in filenames:
        print(f"Downloading {REPO_ID}/{name} -> {raw_dir}")
        p = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=name, local_dir=raw_dir)
        paths.append(Path(p))
    return paths
