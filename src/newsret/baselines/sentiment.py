"""Sentiment-score baselines (paper Sec. 4): FinBERT and FinVADER.

Each news item gets a sentiment score; the instance score is the mean over its items.
Portfolios are then built exactly like the prediction-based ones, ranking by sentiment.

* FinBERT  (ProsusAI/finbert): P(positive) - P(negative)
* FinVADER (lexicon-based, SentiBigNomics + Henry lexicons): compound score
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from newsret.data.build_dataset import load_split


def _unique_items(df: pd.DataFrame) -> list[str]:
    return sorted({t for items in df["items"] for t in items})


def finvader_scores(texts: list[str]) -> dict[str, float]:
    from finvader import finvader

    out = {}
    for i, t in enumerate(texts):
        out[t] = float(finvader(t, use_sentibignomics=True, use_henry=True, indicator="compound"))
        if (i + 1) % 50000 == 0:
            print(f"  finvader: {i + 1:,}/{len(texts):,}", flush=True)
    return out


def finbert_scores(texts: list[str], batch_size: int = 128, model_name: str = "ProsusAI/finbert") -> dict[str, float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    pos, neg = labels["positive"], labels["negative"]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = {}
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            chunk = [texts[i] for i in order[start:start + batch_size]]
            enc = tok(chunk, truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                probs = model(**enc).logits.float().softmax(-1).cpu().numpy()
            for t, p in zip(chunk, probs):
                out[t] = float(p[pos] - p[neg])
            if (start // batch_size) % 200 == 0:
                print(f"  finbert: {start:,}/{len(texts):,}", flush=True)
    return out


def sentiment_predictions(processed_dir: str | Path, method: str, split: str = "test",
                          pred_dir: str | Path = "outputs/predictions") -> Path:
    df = load_split(processed_dir, split)
    texts = _unique_items(df)
    print(f"{method}: scoring {len(texts):,} unique news items for {len(df):,} instances")
    if method == "finvader":
        scores = finvader_scores(texts)
    elif method == "finbert":
        scores = finbert_scores(texts)
    else:
        raise ValueError(method)
    inst = df["items"].apply(lambda items: float(np.mean([scores[t] for t in items])))
    out = pd.DataFrame({"date": df["date"], "symbol": df["symbol"], "target": df["target"], "score": inst})
    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / f"sentiment_{method}_{split}.parquet"
    out.to_parquet(path, index=False)
    print(f"Wrote {path}")
    return path
