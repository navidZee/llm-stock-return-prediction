"""Sequence representations from token-level hidden states (paper Sec. 3.2).

* bottleneck (Eq. 4): the hidden state at one position -- the appended ``[MASK]`` token for
  encoder LLMs, the last real token for decoder LLMs. The collator supplies its index.
* aggregated (Eq. 5): the average of all (non-padding) token representations.
"""
from __future__ import annotations

import torch


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def index_pool(hidden: torch.Tensor, pool_index: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[batch, pool_index]


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor, pool_index: torch.Tensor,
         method: str) -> torch.Tensor:
    if method == "aggregated":
        return mean_pool(hidden, attention_mask)
    if method == "bottleneck":
        return index_pool(hidden, pool_index)
    raise ValueError(f"Unknown pooling method: {method}")
