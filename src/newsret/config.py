"""YAML configuration -> dataclasses.

A run config may contain the sections ``data``, ``model`` and ``train``. Any section can
instead point to another YAML file via ``data_config: path`` (resolved relative to the
config file), so all model configs share one ``configs/data.yaml``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    news_files: list[str] = field(default_factory=lambda: ["Stock_news/All_external.csv"])
    price_zip: str = "Stock_price/full_history.zip"

    # instance construction (paper: weekly dates, 1-week look-back, 1-month forward return)
    weekday: int = 3  # 0=Mon ... 3=Thu
    lookback_days: int = 7
    horizon_days: int = 21  # trading days ahead (~1 month)
    universe_size: int = 600  # top-N stocks by trailing dollar volume at each date
    liquidity_window: int = 63  # trading days for trailing average dollar volume
    min_price: float = 1.0
    max_abs_return: float = 300.0  # % ; drop obviously broken price data
    max_news_per_instance: int = 20  # keep the most recent items
    max_summary_chars: int = 400
    use_summary: bool = True

    start_date: str = "2010-01-01"
    train_end: str = "2015-12-31"
    val_start: str = "2016-01-01"
    val_end: str = "2016-12-31"
    test_start: str = "2017-01-01"
    end_date: str = "2020-06-30"


@dataclass
class ModelConfig:
    name: str = "microsoft/deberta-v3-large"
    arch: str = "encoder"  # "encoder" | "decoder"
    pooling: str = "aggregated"  # "bottleneck" | "aggregated"
    max_length: int = 512
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.0
    lora_target: str = "all-linear"
    gradient_checkpointing: bool = True
    load_in_4bit: bool = False  # QLoRA (needs CUDA + bitsandbytes); budget deviation from the paper
    trust_remote_code: bool = False
    freeze_backbone: bool = False
    use_dora: bool = False
    head_dropout: float = 0.0
    head_type: str = "linear"  # "linear" | "prompt_logit"


@dataclass
class TrainConfig:
    run_name: str = "run"
    output_dir: str = "outputs"
    batch_size: int = 32  # effective batch = per_device_batch_size * grad_accum
    per_device_batch_size: int = 8
    lr: float = 1e-5
    head_lr: float | None = None  # defaults to lr
    weight_decay: float = 0.0
    warmup_steps: int = 100
    epochs: float = 3.0
    eval_every_steps: int = 2000
    early_stopping_patience: int = 3  # evaluations without val improvement
    max_train_samples: int | None = None
    max_eval_samples: int | None = 20000
    seed: int = 42
    bf16: bool = True  # used only when CUDA is available
    num_workers: int = 2
    log_every_steps: int = 50
    target_mode: str = "raw"  # "raw" | "excess" | "zscore"
    loss_type: str = "mse"  # "mse" | "ic" | "mse_ic"
    group_by_date: bool = False
    lr_schedule: str = "linear"  # "linear" | "cosine"
    head_warmup_steps: int = 0
    select_metric: str = "val_mse"  # "val_mse" | "val_rank_ic"


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls, values: dict[str, Any] | None):
    values = values or {}
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sections = {}
    for name in ("data", "model", "train"):
        ref = raw.pop(f"{name}_config", None)
        values = {}
        if ref is not None:
            ref_raw = yaml.safe_load((path.parent / ref).read_text(encoding="utf-8")) or {}
            values.update(ref_raw.get(name, ref_raw))
        values.update(raw.pop(name, {}) or {})
        sections[name] = values
    if raw:
        raise ValueError(f"Unknown top-level config keys in {path}: {sorted(raw)}")
    return RunConfig(
        data=_build(DataConfig, sections["data"]),
        model=_build(ModelConfig, sections["model"]),
        train=_build(TrainConfig, sections["train"]),
    )
