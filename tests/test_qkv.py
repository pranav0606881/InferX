from types import SimpleNamespace

import pytest
import torch

from app.qkv import project_qkv, split_heads


def test_qkv_by_hand():
    attention = SimpleNamespace(
        q_proj=SimpleNamespace(weight=torch.tensor([[4., -1.], [1., 2.]]),
                               bias=torch.tensor([0.5, -1.])),
        k_proj=SimpleNamespace(weight=torch.tensor([[1., -2.]]), bias=torch.tensor([1.])),
        v_proj=SimpleNamespace(weight=torch.tensor([[2., 1.]]), bias=torch.tensor([0.5])),
    )
    q, k, v = project_qkv(torch.tensor([[[2., 3.]]]), attention)
    torch.testing.assert_close(q, torch.tensor([[[5.5, 7.]]]))
    torch.testing.assert_close(k, torch.tensor([[[-3.]]]))
    torch.testing.assert_close(v, torch.tensor([[[7.5]]]))


def test_heads_keep_batch_and_position_order():
    x = torch.arange(48).reshape(2, 3, 8)
    heads = split_heads(x, 4)
    assert heads.shape == (2, 4, 3, 2)
    for head in range(4):
        assert torch.equal(heads[:, head], x[:, :, 2 * head:2 * head + 2])


@pytest.mark.parametrize("count", [0, 3])
def test_invalid_head_count(count):
    with pytest.raises(ValueError):
        split_heads(torch.zeros(1, 2, 8), count)
