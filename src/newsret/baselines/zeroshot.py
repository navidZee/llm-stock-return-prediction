"""Zero-shot (no fine-tuning) causal-LM baseline (V0).

Prompts the untouched base model with the past week's headlines and scores each stock by
``logit(" Up") - logit(" Down")`` at the final token position.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from newsret.config import RunConfig
from newsret.data.build_dataset import load_split
from newsret.eval.backtest import rebalance_dates
from newsret.train import autocast_ctx

PROMPT_PREFIX = "Stock news headlines from the past week:\n"
PROMPT_SUFFIX = "\nNext month stock return direction (Up or Down):"


def _token_id(tok, candidates: list[str]) -> int:
    for c in candidates:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    return tok.encode(candidates[0], add_special_tokens=False)[-1]


def _encode_prompt(tok, text: str, max_length: int) -> list[int]:
    prefix_ids = tok.encode(PROMPT_PREFIX, add_special_tokens=True)
    suffix_ids = tok.encode(PROMPT_SUFFIX, add_special_tokens=False)
    budget = max(1, max_length - len(prefix_ids) - len(suffix_ids))
    body_ids = tok.encode(text, add_special_tokens=False)
    if len(body_ids) > budget:
        body_ids = body_ids[-budget:]  # keep newest headlines
    return prefix_ids + body_ids + suffix_ids


@torch.no_grad()
def zeroshot_predictions(cfg: RunConfig, split: str = "test", pred_dir: str | Path | None = None,
                         rebalance_only: bool = True, batch_size: int | None = None) -> Path:
    m_cfg = cfg.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg.train.bf16 and torch.cuda.is_available() else torch.float32

    tok = AutoTokenizer.from_pretrained(m_cfg.name, trust_remote_code=m_cfg.trust_remote_code)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    up_id = _token_id(tok, [" Up", "Up", " up", "up"])
    dn_id = _token_id(tok, [" Down", "Down", " down", "down"])
    print(f"V0 zero-shot {m_cfg.name}: up_id={up_id} ({tok.decode([up_id])!r}) "
          f"dn_id={dn_id} ({tok.decode([dn_id])!r})", flush=True)

    kwargs = {"dtype": dtype, "trust_remote_code": m_cfg.trust_remote_code}
    if m_cfg.load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(m_cfg.name, **kwargs)
    if not (m_cfg.load_in_4bit and torch.cuda.is_available()):
        model.to(device)
    model.eval()

    df = load_split(cfg.data.processed_dir, split)
    if rebalance_only:
        df = df[pd.to_datetime(df["date"]).isin(rebalance_dates(df["date"]))].reset_index(drop=True)
    ids = [_encode_prompt(tok, t, m_cfg.max_length) for t in df["text"].tolist()]
    order = np.argsort([len(x) for x in ids])
    bs = batch_size or cfg.train.per_device_batch_size
    scores = np.empty(len(df), dtype=np.float64)

    for start in range(0, len(order), bs):
        chunk_idx = order[start:start + bs]
        width = max(len(ids[i]) for i in chunk_idx)
        inp = torch.full((len(chunk_idx), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk_idx), width), dtype=torch.long)
        last_pos = torch.zeros(len(chunk_idx), dtype=torch.long)
        for row_i, orig_i in enumerate(chunk_idx):
            seq = ids[orig_i]
            n = len(seq)
            inp[row_i, :n] = torch.tensor(seq, dtype=torch.long)
            att[row_i, :n] = 1
            last_pos[row_i] = n - 1
        inp, att = inp.to(device), att.to(device)
        with autocast_ctx(device, cfg.train.bf16):
            logits = model(input_ids=inp, attention_mask=att).logits
        idx_r = torch.arange(len(chunk_idx), device=device)
        last_logits = logits[idx_r, last_pos.to(device)].float()
        diff = (last_logits[:, up_id] - last_logits[:, dn_id]).cpu().numpy()
        scores[chunk_idx] = diff
        if (start // bs) % 100 == 0:
            print(f"  zeroshot {split}: {start + len(chunk_idx):,}/{len(order):,}", flush=True)

    out = pd.DataFrame({"date": df["date"], "symbol": df["symbol"], "target": df["target"], "score": scores})
    pred_dir = Path(pred_dir or Path(cfg.train.output_dir) / "predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / f"{cfg.train.run_name}_{split}.parquet"
    out.to_parquet(path, index=False)
    print(f"Wrote {path} ({len(out):,} rows)", flush=True)
    return path
