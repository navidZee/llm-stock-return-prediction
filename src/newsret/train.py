"""Joint fine-tuning of the LLM (LoRA) and the dense forecasting head with MSE loss.

Paper App. A.1 setup: batch 32, lr 1e-5, 100 warm-up steps then linear decay, LoRA rank 4 on
all linear layers, mixed precision, gradient checkpointing. The best checkpoint on the
validation MSE is kept (``outputs/<run>/best``).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from newsret.config import RunConfig
from newsret.data.build_dataset import load_split
from newsret.models.return_model import build_model, save_model
from newsret.models.tokenization import (Collator, EncodedDataset, LengthGroupedSampler, encode,
                                         load_tokenizer)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_frame(df: pd.DataFrame, tok, cfg: RunConfig) -> tuple[list[list[int]], float]:
    m = cfg.model
    ids = [encode(tok, t, m.arch, m.pooling, m.max_length) for t in df["text"].tolist()]
    truncated = float(np.mean([len(x) >= m.max_length for x in ids])) if ids else 0.0
    return ids, truncated


def autocast_ctx(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


@torch.no_grad()
def evaluate_mse(model, loader, device, use_bf16) -> float:
    model.eval()
    se, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_ctx(device, use_bf16):
            _, pred = model(**batch)
        se += float(((pred.float() - batch["labels"]) ** 2).sum())
        n += len(pred)
    model.train()
    return se / max(n, 1)


def train(cfg: RunConfig) -> Path:
    t_cfg, m_cfg = cfg.train, cfg.model
    set_seed(t_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(t_cfg.output_dir) / t_cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(
        json.dumps({"data": cfg.data.__dict__, "model": m_cfg.__dict__, "train": t_cfg.__dict__},
                   indent=2), encoding="utf-8")

    train_df = load_split(cfg.data.processed_dir, "train")
    val_df = load_split(cfg.data.processed_dir, "val")
    if t_cfg.max_train_samples and len(train_df) > t_cfg.max_train_samples:
        train_df = train_df.sample(t_cfg.max_train_samples, random_state=t_cfg.seed)
    if t_cfg.max_eval_samples and len(val_df) > t_cfg.max_eval_samples:
        val_df = val_df.sample(t_cfg.max_eval_samples, random_state=t_cfg.seed)
    print(f"train={len(train_df):,}  val={len(val_df):,}  device={device}")

    tok = load_tokenizer(m_cfg.name, m_cfg.arch, m_cfg.trust_remote_code)
    tr_ids, tr_trunc = encode_frame(train_df, tok, cfg)
    va_ids, _ = encode_frame(val_df, tok, cfg)
    lengths = [len(x) for x in tr_ids]
    print(f"tokens/instance: mean={np.mean(lengths):.1f} max={max(lengths)}  truncated={tr_trunc:.2%}")

    collate = Collator(tok.pad_token_id, m_cfg.arch, m_cfg.pooling, tok.mask_token_id)
    bs = t_cfg.per_device_batch_size
    grad_accum = max(1, t_cfg.batch_size // bs)
    train_loader = DataLoader(EncodedDataset(tr_ids, train_df["target"].tolist()), batch_size=bs,
                              sampler=LengthGroupedSampler(lengths, bs, t_cfg.seed),
                              collate_fn=collate, num_workers=t_cfg.num_workers)
    val_order = np.argsort([len(x) for x in va_ids])
    val_loader = DataLoader(EncodedDataset([va_ids[i] for i in val_order],
                                           val_df["target"].to_numpy()[val_order].tolist()),
                            batch_size=bs * 2, collate_fn=collate, num_workers=t_cfg.num_workers)

    model = build_model(m_cfg, t_cfg.bf16)
    # 4-bit models are already placed on the GPU by device_map; only the head needs moving
    model.head.to(device) if m_cfg.load_in_4bit else model.to(device)
    with torch.no_grad():
        model.head.bias.fill_(float(train_df["target"].mean()))
    model.backbone.print_trainable_parameters()

    head_params = list(model.head.parameters())
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optim = torch.optim.AdamW([
        {"params": lora_params, "lr": t_cfg.lr},
        {"params": head_params, "lr": t_cfg.head_lr or t_cfg.lr},
    ], weight_decay=t_cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(1, int(steps_per_epoch * t_cfg.epochs))
    sched = get_linear_schedule_with_warmup(optim, t_cfg.warmup_steps, total_steps)
    print(f"optimizer steps: {total_steps:,} (grad_accum={grad_accum}, effective batch={bs * grad_accum})")

    best, bad_evals, step, history = float("inf"), 0, 0, []
    model.train()
    t0, running = time.time(), []
    done = False
    epoch = 0
    while not done:
        optim.zero_grad(set_to_none=True)  # drop a partial accumulation from the previous epoch
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast_ctx(device, t_cfg.bf16):
                loss, _ = model(**batch)
            (loss / grad_accum).backward()
            running.append(float(loss.detach()))
            if (i + 1) % grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % t_cfg.log_every_steps == 0:
                print(f"step {step}/{total_steps}  train_mse={np.mean(running):.3f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
                running = []
            if step % t_cfg.eval_every_steps == 0 or step == total_steps:
                val_mse = evaluate_mse(model, val_loader, device, t_cfg.bf16)
                history.append({"step": step, "epoch": epoch, "val_mse": val_mse,
                                "val_rmse": math.sqrt(val_mse), "elapsed_s": time.time() - t0})
                print(f"  eval step {step}: val_rmse={math.sqrt(val_mse):.4f}", flush=True)
                if val_mse < best:
                    best, bad_evals = val_mse, 0
                    save_model(model, m_cfg, run_dir / "best")
                else:
                    bad_evals += 1
                pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
                if bad_evals >= t_cfg.early_stopping_patience:
                    print("Early stopping.")
                    done = True
            if step >= total_steps or done:
                done = True
                break
        epoch += 1
    save_model(model, m_cfg, run_dir / "last")
    print(f"Best val RMSE {math.sqrt(best):.4f}; checkpoints in {run_dir}")
    return run_dir / "best"
