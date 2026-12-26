"""Return predictions for a split from a trained checkpoint.

Writes ``<pred_dir>/<run_name>_<split>.parquet`` with columns ``date, symbol, target, score``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from newsret.config import RunConfig
from newsret.data.build_dataset import load_split
from newsret.eval.backtest import rebalance_dates
from newsret.models.return_model import load_model
from newsret.models.tokenization import Collator, EncodedDataset, encode, encode_prompt, load_tokenizer
from newsret.train import autocast_ctx


@torch.no_grad()
def predict(cfg: RunConfig, ckpt_dir: str | Path, split: str = "test",
            pred_dir: str | Path | None = None, batch_size: int | None = None,
            rebalance_only: bool = False) -> Path:
    """``rebalance_only`` scores only the first weekly date of each month -- the only dates the
    monthly backtest uses -- which cuts GPU inference time ~4x (decile metrics then use them too)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, m_cfg = load_model(ckpt_dir, cfg.train.bf16)
    model.head.to(device) if m_cfg.load_in_4bit else model.to(device)
    model.eval()
    tok = load_tokenizer(m_cfg.name, m_cfg.arch, m_cfg.trust_remote_code)

    df = load_split(cfg.data.processed_dir, split)
    if rebalance_only:
        df = df[pd.to_datetime(df["date"]).isin(rebalance_dates(df["date"]))].reset_index(drop=True)
    if m_cfg.head_type == "prompt_logit":
        ids = [encode_prompt(tok, t, m_cfg.max_length) for t in df["text"].tolist()]
    else:
        ids = [encode(tok, t, m_cfg.arch, m_cfg.pooling, m_cfg.max_length) for t in df["text"].tolist()]
    order = np.argsort([len(x) for x in ids])
    loader = DataLoader(EncodedDataset([ids[i] for i in order]),
                        batch_size=batch_size or cfg.train.per_device_batch_size * 2,
                        collate_fn=Collator(tok.pad_token_id, m_cfg.arch, m_cfg.pooling, tok.mask_token_id))
    preds = []
    for k, batch in enumerate(loader):
        batch = {key: v.to(device) for key, v in batch.items()}
        with autocast_ctx(device, cfg.train.bf16):
            _, pred = model(**batch)
        preds.append(pred.float().cpu().numpy())
        if k % 200 == 0:
            print(f"  predict {split}: batch {k}/{len(loader)}", flush=True)
    scores = np.empty(len(df), dtype=np.float64)
    scores[order] = np.concatenate(preds) if preds else []

    out = pd.DataFrame({"date": df["date"], "symbol": df["symbol"], "target": df["target"], "score": scores})
    pred_dir = Path(pred_dir or Path(cfg.train.output_dir) / "predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / f"{cfg.train.run_name}_{split}.parquet"
    out.to_parquet(path, index=False)
    rmse = float(np.sqrt(np.mean((out["score"] - out["target"]) ** 2)))
    print(f"Wrote {path} ({len(out):,} rows, RMSE={rmse:.4f})")
    return path
