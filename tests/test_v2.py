import numpy as np
import pandas as pd
import torch

from newsret.models.tokenization import DateGroupedSampler
from newsret.train import compute_loss, transform_targets


def test_date_grouped_sampler_groups_same_date():
    dates = ["2020-01-02"] * 4 + ["2020-01-09"] * 4 + ["2020-01-16"] * 4
    sampler = DateGroupedSampler(dates, batch_size=4, seed=0)
    idx = list(sampler)
    assert sorted(idx) == list(range(12))
    for i in range(0, 12, 4):
        batch_dates = {dates[j] for j in idx[i:i + 4]}
        assert len(batch_dates) == 1


def test_transform_targets_modes():
    df = pd.DataFrame({
        "date": ["2020-01-02"] * 3 + ["2020-01-09"] * 3,
        "target": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
    })
    raw = transform_targets(df, "raw")
    exc = transform_targets(df, "excess")
    z = transform_targets(df, "zscore")
    assert np.allclose(raw, [1, 2, 3, 10, 20, 30])
    assert np.allclose(exc[:3], [-1, 0, 1])
    assert np.allclose(exc[3:], [-10, 0, 10])
    assert np.allclose(z[:3], z[3:])
    assert np.isclose(z[:3].mean(), 0.0, atol=1e-6)


def test_compute_loss_ic_prefers_same_order():
    y = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    good = compute_loss(y * 0.5, y, "mse_ic")
    bad = compute_loss(-y * 0.5, y, "mse_ic")
    assert good < bad
    assert compute_loss(y, y, "ic").item() < 1e-5


def test_date_grouped_sampler_sorts_by_length():
    from newsret.config import load_config

    dates = ["2020-01-02"] * 8 + ["2020-01-09"] * 8
    lengths = [10, 500, 20, 480, 30, 460, 40, 440, 15, 300, 25, 290, 35, 280, 45, 270]
    sampler = DateGroupedSampler(dates, batch_size=4, seed=0, lengths=lengths)
    idx = list(sampler)
    assert sorted(idx) == list(range(16))
    for i in range(0, 16, 4):
        b = idx[i:i + 4]
        assert len({dates[j] for j in b}) == 1
        bl = [lengths[j] for j in b]
        assert bl == sorted(bl, reverse=True)
    cfg = load_config("configs/v2/v2_mistral_prompt_lora.yaml")
    assert cfg.model.head_type == "prompt_logit"
    assert cfg.train.loss_type == "ic"
    assert cfg.train.per_device_batch_size == 8
