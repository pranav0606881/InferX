from types import SimpleNamespace

import pytest
import torch

from app import transformer as tx


def test_rotary_pairs_and_norm():
    x = torch.tensor([[[[1., 2., 3., 4.], [1., 2., 3., 4.]]]])
    tables = tx.rotary_tables(torch.tensor([[0, 1]]), 4, 10000, x.dtype)
    rotated = tx.rotate(x, *tables)
    torch.testing.assert_close(rotated[:, :, 0], x[:, :, 0])
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
    angle = torch.tensor(1.)
    torch.testing.assert_close(rotated[0, 0, 1, 0], angle.cos() - 3 * angle.sin())


def test_grouped_attention_masks_and_order():
    mask = tx.causal_mask(torch.tensor([[0, 1, 1, 0]]))
    q = torch.zeros(1, 4, 4, 1)
    v = torch.tensor([[[[99.], [2.], [4.], [99.]], [[99.], [8.], [12.], [99.]]]])
    result = tx.grouped_attention(q, torch.zeros_like(v), v, mask)
    expected = torch.tensor([[0., 2., 3., 3.], [0., 8., 10., 10.]])
    torch.testing.assert_close(result[0, :, :, 0], expected.repeat_interleave(2, dim=0))


def test_last_real_position():
    logits = torch.arange(12).reshape(2, 3, 2)
    mask = torch.tensor([[1, 0, 0], [0, 1, 1]])
    assert tx.last_logits(logits, mask).tolist() == [[0, 1], [10, 11]]


@pytest.mark.parametrize("limit, stops, context, count", [
    (0, [], 10, 0), (3, [1], 10, 1), (3, [], 10, 3), (3, [], 2, 1),
])
def test_greedy_stops(monkeypatch, limit, stops, context, count):
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=context))
    monkeypatch.setattr(tx, "forward_logits", lambda *args: torch.tensor([[[0., 1.]]]))
    ids = torch.tensor([[2, 0]])
    assert tx.greedy_ids(model, ids, ids.ne(0), limit, stops) == [1] * count


def test_empty_prompt_rejected():
    ids = torch.zeros(1, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="at least one"):
        tx.forward_logits(None, ids, ids)
