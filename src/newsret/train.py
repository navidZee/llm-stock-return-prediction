"""Joint fine-tuning of the LLM (LoRA/DoRA) and the dense forecasting head.

Supports both the V1 paper setup (raw returns, MSE, linear decay, val MSE selection) and
V2 improvements (cross-sectional excess/z-score targets, date-grouped batches, Pearson IC /
MSE+IC loss, two-stage head warmup, cosine LR, frozen-backbone probe, val Rank IC selection).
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from newsret.config import RunConfig
from newsret.data.build_dataset import load_split
from newsret.models.return_model import build_model, save_model
from newsret.models.tokenization import (Collator, DateGroupedSampler, EncodedDataset,
                                         LengthGroupedSampler, encode, encode_prompt, load_tokenizer)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_frame(df: pd.DataFrame, tok, cfg: RunConfig) -> tuple[list[list[int]], float]:
    m = cfg.model
    if m.head_type == "prompt_logit":
        ids = [encode_prompt(tok, t, m.max_length) for t in df["text"].tolist()]
    else:
        ids = [encode(tok, t, m.arch, m.pooling, m.max_length) for t in df["text"].tolist()]
    truncated = float(np.mean([len(x) >= m.max_length for x in ids])) if ids else 0.0
    return ids, truncated


def autocast_ctx(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def transform_targets(df: pd.DataFrame, mode: str = "raw") -> np.ndarray:
    y = df["target"].astype(float)
    if mode == "raw":
        return y.to_numpy(dtype=np.float32)
    dates = pd.to_datetime(df["date"])
    if mode == "excess":
        return (y - y.groupby(dates).transform("mean")).to_numpy(dtype=np.float32)
    if mode == "zscore":
        mean = y.groupby(dates).transform("mean")
        std = y.groupby(dates).transform("std").fillna(1.0).clip(lower=1e-6)
        return ((y - mean) / std).clip(-5.0, 5.0).to_numpy(dtype=np.float32)
    raise ValueError(f"Unknown target_mode: {mode}")


def compute_loss(pred: torch.Tensor, labels: torch.Tensor, loss_type: str = "mse") -> torch.Tensor:
    pred = pred.float()
    labels = labels.float()
    mse = F.mse_loss(pred, labels)
    if loss_type == "mse":
        return mse
    if len(pred) < 4 or pred.std() < 1e-6 or labels.std() < 1e-6:
        return mse
    pc = pred - pred.mean()
    lc = labels - labels.mean()
    corr = (pc * lc).sum() / (pc.norm() * lc.norm() + 1e-8)
    ic_loss = 1.0 - corr
    if loss_type == "ic":
        return ic_loss
    if loss_type == "mse_ic":
        return 0.5 * mse + 0.5 * ic_loss
    raise ValueError(f"Unknown loss_type: {loss_type}")


@torch.no_grad()
def evaluate_val(model, loader, val_dates, raw_targets: np.ndarray, device, use_bf16) -> tuple[float, float]:
    """Returns ``(val_mse_against_loader_labels, mean_per_date_spearman_ic_vs_raw_targets)``."""
    model.eval()
    se, n = 0.0, 0
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_ctx(device, use_bf16):
            _, pred = model(**batch)
        pf = pred.float()
        se += float(((pf - batch["labels"]) ** 2).sum())
        n += len(pf)
        preds.append(pf.cpu().numpy())
    model.train()
    val_mse = se / max(n, 1)
    if not preds:
        return val_mse, float("nan")
    scores = np.concatenate(preds)
    df = pd.DataFrame({"date": val_dates, "score": scores, "target": raw_targets})
    ic = df.groupby("date").apply(
        lambda x: x["score"].corr(x["target"], method="spearman") if len(x) >= 10 else np.nan,
        include_groups=False,
    ).dropna()
    return val_mse, float(ic.mean()) if len(ic) else float("nan")


def train(cfg: RunConfig) -> Path:
    t_cfg, m_cfg = cfg.train, cfg.model
    set_seed(t_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(t_cfg.output_dir) / t_cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(
        json.dumps({"data": cfg.data.__dict__, "model": m_cfg.__dict__, "train": t_cfg.__dict__},
                   indent=2), encoding="utf-8")

    train_df = load_split(cfg.data.processed_dir, "train").reset_index(drop=True)
    val_df = load_split(cfg.data.processed_dir, "val").reset_index(drop=True)
    if t_cfg.max_train_samples and len(train_df) > t_cfg.max_train_samples:
        train_df = train_df.sample(t_cfg.max_train_samples, random_state=t_cfg.seed).reset_index(drop=True)
    if t_cfg.max_eval_samples and len(val_df) > t_cfg.max_eval_samples:
        val_df = val_df.sample(t_cfg.max_eval_samples, random_state=t_cfg.seed).reset_index(drop=True)
    print(f"train={len(train_df):,}  val={len(val_df):,}  device={device}  "
          f"target={t_cfg.target_mode}  loss={t_cfg.loss_type}  select={t_cfg.select_metric}", flush=True)

    tr_targets = transform_targets(train_df, t_cfg.target_mode)
    va_targets = transform_targets(val_df, t_cfg.target_mode)
    va_raw = val_df["target"].to_numpy(dtype=np.float32)
    va_dates = val_df["date"].to_numpy()

    tok = load_tokenizer(m_cfg.name, m_cfg.arch, m_cfg.trust_remote_code)
    tr_ids, tr_trunc = encode_frame(train_df, tok, cfg)
    va_ids, _ = encode_frame(val_df, tok, cfg)
    lengths = [len(x) for x in tr_ids]
    print(f"tokens/instance: mean={np.mean(lengths):.1f} max={max(lengths)}  truncated={tr_trunc:.2%}", flush=True)

    collate = Collator(tok.pad_token_id, m_cfg.arch, m_cfg.pooling, tok.mask_token_id)
    bs = t_cfg.per_device_batch_size
    grad_accum = max(1, t_cfg.batch_size // bs)
    sampler = (DateGroupedSampler(train_df["date"].tolist(), bs, t_cfg.seed, lengths=lengths)
               if t_cfg.group_by_date else LengthGroupedSampler(lengths, bs, t_cfg.seed))
    train_loader = DataLoader(EncodedDataset(tr_ids, tr_targets.tolist()), batch_size=bs,
                              sampler=sampler, collate_fn=collate, num_workers=t_cfg.num_workers)
    val_order = np.argsort([len(x) for x in va_ids])
    val_loader = DataLoader(EncodedDataset([va_ids[i] for i in val_order],
                                           va_targets[val_order].tolist()),
                            batch_size=bs * 2, collate_fn=collate, num_workers=t_cfg.num_workers)

    model = build_model(m_cfg, t_cfg.bf16)
    # 4-bit models are already placed on the GPU by device_map; only the head needs moving
    model.head.to(device) if m_cfg.load_in_4bit else model.to(device)
    if m_cfg.head_type != "prompt_logit":
        with torch.no_grad():
            model.head.bias.fill_(float(tr_targets.mean()))
    if hasattr(model.backbone, "print_trainable_parameters"):
        model.backbone.print_trainable_parameters()
    else:
        n_head = sum(p.numel() for p in model.head.parameters())
        print(f"frozen backbone; trainable head params: {n_head:,}", flush=True)

    head_params = list(model.head.parameters())
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": t_cfg.head_lr or t_cfg.lr}]
    if lora_params:
        param_groups.insert(0, {"params": lora_params, "lr": t_cfg.lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=t_cfg.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(1, int(steps_per_epoch * t_cfg.epochs))
    sched_fn = get_cosine_schedule_with_warmup if t_cfg.lr_schedule == "cosine" else get_linear_schedule_with_warmup
    sched = sched_fn(optim, t_cfg.warmup_steps, total_steps)
    print(f"optimizer steps: {total_steps:,} (grad_accum={grad_accum}, effective batch={bs * grad_accum}, "
          f"sched={t_cfg.lr_schedule}, head_warmup={t_cfg.head_warmup_steps})", flush=True)

    use_ic = t_cfg.select_metric == "val_rank_ic"
    best = float("-inf") if use_ic else float("inf")
    bad_evals, step, history = 0, 0, []
    lora_frozen = False
    if lora_params and t_cfg.head_warmup_steps > 0:
        for p in lora_params:
            p.requires_grad = False
        lora_frozen = True
        print(f"Stage A: head warmup for {t_cfg.head_warmup_steps} steps (LoRA frozen)", flush=True)

    model.train()
    t0, running = time.time(), []
    if m_cfg.head_type == "prompt_logit":
        val_mse, val_ic = evaluate_val(model, val_loader, va_dates[val_order],
                                       va_raw[val_order], device, t_cfg.bf16)
        history.append({"step": 0, "epoch": 0, "val_mse": val_mse,
                        "val_rmse": math.sqrt(val_mse), "val_rank_ic": val_ic,
                        "elapsed_s": time.time() - t0})
        print(f"  eval step 0 (V0 baseline): val_rmse={math.sqrt(val_mse):.4f}  val_rank_ic={val_ic:.4f}",
              flush=True)
        metric = val_ic if use_ic else -val_mse
        if not math.isnan(metric):
            best = val_ic if use_ic else val_mse
            save_model(model, m_cfg, run_dir / "best")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    done = False
    epoch = 0
    while not done:
        optim.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast_ctx(device, t_cfg.bf16):
                _, pred = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                pool_index=batch["pool_index"])
                loss = compute_loss(pred, batch["labels"], t_cfg.loss_type)
            (loss / grad_accum).backward()
            running.append(float(loss.detach()))
            if (i + 1) % grad_accum:
                continue
            active_params = head_params if lora_frozen else (lora_params + head_params)
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if lora_frozen and step >= t_cfg.head_warmup_steps:
                for p in lora_params:
                    p.requires_grad = True
                lora_frozen = False
                print(f"Stage B: unfroze LoRA at step {step}", flush=True)
            if step % t_cfg.log_every_steps == 0:
                print(f"step {step}/{total_steps}  train_loss={np.mean(running):.4f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
                running = []
            if step % t_cfg.eval_every_steps == 0 or step == total_steps:
                val_mse, val_ic = evaluate_val(model, val_loader, va_dates[val_order],
                                               va_raw[val_order], device, t_cfg.bf16)
                history.append({"step": step, "epoch": epoch, "val_mse": val_mse,
                                "val_rmse": math.sqrt(val_mse), "val_rank_ic": val_ic,
                                "elapsed_s": time.time() - t0})
                print(f"  eval step {step}: val_rmse={math.sqrt(val_mse):.4f}  val_rank_ic={val_ic:.4f}",
                      flush=True)
                metric = val_ic if use_ic else -val_mse
                is_better = (not math.isnan(metric)) and ((use_ic and metric > best) or (not use_ic and val_mse < best))
                if is_better:
                    best = val_ic if use_ic else val_mse
                    bad_evals = 0
                    save_model(model, m_cfg, run_dir / "best")
                else:
                    bad_evals += 1
                pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
                if bad_evals >= t_cfg.early_stopping_patience:
                    print("Early stopping.", flush=True)
                    done = True
            if step >= total_steps or done:
                done = True
                break
        epoch += 1
    if not (run_dir / "best").exists():
        save_model(model, m_cfg, run_dir / "best")
    save_model(model, m_cfg, run_dir / "last")
    if use_ic:
        print(f"Best val Rank IC {best:.4f}; checkpoints in {run_dir}", flush=True)
    else:
        print(f"Best val RMSE {math.sqrt(best):.4f}; checkpoints in {run_dir}", flush=True)
    return run_dir / "best"
