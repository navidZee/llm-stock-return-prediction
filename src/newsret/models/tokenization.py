"""Tokenization and batching for the return model.

Long inputs are truncated from the left so the most recent news is kept (the paper never
needed truncation; with ``max_length`` 512 only a small fraction of instances is affected).

Bottleneck token:
* encoder: ``[CLS] text [MASK] [SEP]`` -- the paper's EOS token for encoders is the mask
  token used in pre-training; its position is returned as ``pool_index``.
* decoder: ``<bos> text`` -- the last real token summarises the sequence (no extra EOS).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(name: str, arch: str, trust_remote_code: bool = False) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    tok.truncation_side = "left"
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if arch == "encoder" and tok.mask_token_id is None:
        raise ValueError(f"Encoder tokenizer {name} has no mask token")
    return tok


PROMPT_PREFIX = "Stock news headlines from the past week:\n"
PROMPT_SUFFIX = "\nNext month stock return direction (Up or Down):"


def resolve_up_down_token_ids(tok: PreTrainedTokenizerBase) -> tuple[int, int]:
    def _pick(candidates: list[str]) -> int:
        for c in candidates:
            ids = tok.encode(c, add_special_tokens=False)
            if len(ids) == 1:
                return ids[0]
        return tok.encode(candidates[0], add_special_tokens=False)[-1]

    return _pick([" Up", "Up", " up", "up"]), _pick([" Down", "Down", " down", "down"])


def encode_prompt(tok: PreTrainedTokenizerBase, text: str, max_length: int) -> list[int]:
    prefix_ids = tok.encode(PROMPT_PREFIX, add_special_tokens=True)
    suffix_ids = tok.encode(PROMPT_SUFFIX, add_special_tokens=False)
    budget = max(1, max_length - len(prefix_ids) - len(suffix_ids))
    body_ids = tok.encode(text, add_special_tokens=False)
    if len(body_ids) > budget:
        body_ids = body_ids[-budget:]  # keep newest headlines
    return prefix_ids + body_ids + suffix_ids


def encode(tok: PreTrainedTokenizerBase, text: str, arch: str, pooling: str, max_length: int) -> list[int]:
    if arch == "encoder" and pooling == "bottleneck":
        ids = tok(text, truncation=True, max_length=max_length - 1)["input_ids"]
        return ids[:-1] + [tok.mask_token_id] + ids[-1:]  # insert [MASK] before [SEP]
    return tok(text, truncation=True, max_length=max_length)["input_ids"]


@dataclass
class Collator:
    pad_token_id: int
    arch: str
    pooling: str
    mask_token_id: int | None = None

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), width), dtype=torch.long)
        pool_index = torch.zeros(len(batch), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            att[i, :n] = 1
            if self.arch == "encoder" and self.pooling == "bottleneck":
                pool_index[i] = n - 2  # the [MASK] just before [SEP]
            else:
                pool_index[i] = n - 1  # last real token
        out = {"input_ids": ids, "attention_mask": att, "pool_index": pool_index}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.float32)
        return out


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: list[list[int]], labels: list[float] | None = None):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict:
        item = {"input_ids": self.input_ids[i]}
        if self.labels is not None:
            item["labels"] = float(self.labels[i])
        return item


class LengthGroupedSampler(torch.utils.data.Sampler):
    """Shuffle, then sort by length inside mega-batches to reduce padding."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0, mega: int = 50):
        self.lengths, self.batch_size, self.seed, self.mega = lengths, batch_size, seed, mega
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        size = self.batch_size * self.mega
        chunks = [sorted(idx[i:i + size], key=lambda j: -self.lengths[j]) for i in range(0, len(idx), size)]
        batches = [c[i:i + self.batch_size] for c in chunks for i in range(0, len(c), self.batch_size)]
        rng.shuffle(batches)
        for b in batches:
            yield from b


class DateGroupedSampler(torch.utils.data.Sampler):
    """Group mini-batches by date so cross-sectional ranking / IC loss operates on same-date stocks.

    When ``lengths`` is supplied, items inside each date are sorted by length before slicing into
    mini-batches to minimize padding and avoid OOM on long sequences.
    """

    def __init__(self, dates: list, batch_size: int, seed: int = 0, lengths: list[int] | None = None):
        self.batch_size = batch_size
        self.seed = seed
        self.lengths = lengths
        self.epoch = 0
        self.groups: list[list[int]] = []
        by_date: dict = {}
        for i, d in enumerate(dates):
            by_date.setdefault(str(d), []).append(i)
        self.groups = list(by_date.values())
        self._n = len(dates)

    def __len__(self) -> int:
        return self._n

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        batches: list[list[int]] = []
        for g in self.groups:
            items = list(g)
            rng.shuffle(items)
            if self.lengths is not None:
                items.sort(key=lambda j: -self.lengths[j])
            for i in range(0, len(items), self.batch_size):
                batches.append(items[i:i + self.batch_size])
        rng.shuffle(batches)
        for b in batches:
            yield from b
