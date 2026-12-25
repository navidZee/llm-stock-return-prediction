"""LLM-based return forecasting model: r_hat = f(g(X)) (paper Eq. 1).

``g`` is a pre-trained LLM fine-tuned with LoRA; ``f`` is a single dense layer.
Only LoRA adapters and the head are trained/saved.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

from newsret.config import ModelConfig
from newsret.models.pooling import pool

HEAD_FILE = "head.pt"
META_FILE = "model_config.json"


class NewsReturnModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, pooling: str):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask, pool_index, labels=None):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        rep = pool(hidden, attention_mask, pool_index, self.pooling).float()
        pred = self.head(rep).squeeze(-1)
        loss = nn.functional.mse_loss(pred, labels) if labels is not None else None
        return loss, pred


def _dtype(use_bf16: bool) -> torch.dtype:
    return torch.bfloat16 if use_bf16 and torch.cuda.is_available() else torch.float32


def _load_backbone(cfg: ModelConfig, use_bf16: bool):
    kwargs = {"dtype": _dtype(use_bf16), "trust_remote_code": cfg.trust_remote_code}
    if cfg.load_in_4bit:
        # QLoRA: frozen base weights in 4-bit NF4, LoRA adapters trained in higher precision
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_dtype(use_bf16))
        kwargs["device_map"] = {"": 0}
    return AutoModel.from_pretrained(cfg.name, **kwargs)


def build_model(cfg: ModelConfig, use_bf16: bool = True) -> NewsReturnModel:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    backbone = _load_backbone(cfg, use_bf16)
    if cfg.load_in_4bit:
        backbone = prepare_model_for_kbit_training(
            backbone, use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    elif cfg.gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.enable_input_require_grads()
    if hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.lora_target, bias="none")
    backbone = get_peft_model(backbone, lora)
    # keep trainable LoRA weights in fp32 for stable optimisation; compute runs under autocast
    for p in backbone.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model = NewsReturnModel(backbone, backbone.config.hidden_size, cfg.pooling)
    return model


def save_model(model: NewsReturnModel, cfg: ModelConfig, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(out_dir)  # LoRA adapter only
    torch.save(model.head.state_dict(), out_dir / HEAD_FILE)
    (out_dir / META_FILE).write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")


def load_model(ckpt_dir: str | Path, use_bf16: bool = True) -> tuple[NewsReturnModel, ModelConfig]:
    from peft import PeftModel

    ckpt_dir = Path(ckpt_dir)
    cfg = ModelConfig(**json.loads((ckpt_dir / META_FILE).read_text(encoding="utf-8")))
    base = _load_backbone(cfg, use_bf16)
    backbone = PeftModel.from_pretrained(base, ckpt_dir)
    model = NewsReturnModel(backbone, base.config.hidden_size, cfg.pooling)
    model.head.load_state_dict(torch.load(ckpt_dir / HEAD_FILE, map_location="cpu"))
    return model, cfg
