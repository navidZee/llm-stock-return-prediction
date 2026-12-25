import torch

from newsret.models.pooling import index_pool, mean_pool
from newsret.models.tokenization import Collator


def test_mean_pool_ignores_padding():
    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(mean_pool(h, mask), torch.tensor([[2.0, 2.0]]))


def test_index_pool_picks_row():
    h = torch.arange(12, dtype=torch.float32).view(2, 3, 2)
    out = index_pool(h, torch.tensor([2, 0]))
    assert torch.equal(out, torch.tensor([[4.0, 5.0], [6.0, 7.0]]))


def test_collator_pool_index_encoder_bottleneck_points_at_mask():
    mask_id, sep_id, cls_id = 7, 2, 1
    col = Collator(pad_token_id=0, arch="encoder", pooling="bottleneck", mask_token_id=mask_id)
    batch = col([{"input_ids": [cls_id, 5, 6, mask_id, sep_id], "labels": 1.0},
                 {"input_ids": [cls_id, 5, mask_id, sep_id], "labels": -1.0}])
    idx = batch["pool_index"]
    for i in range(2):
        assert batch["input_ids"][i, idx[i]] == mask_id
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 1, 0]


def test_collator_pool_index_decoder_last_real_token():
    col = Collator(pad_token_id=0, arch="decoder", pooling="bottleneck")
    batch = col([{"input_ids": [1, 5, 6, 9]}, {"input_ids": [1, 8]}])
    assert batch["pool_index"].tolist() == [3, 1]
    assert "labels" not in batch
