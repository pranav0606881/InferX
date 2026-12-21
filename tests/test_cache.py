from types import SimpleNamespace

import pytest
import torch

from app import transformer as tx
from app.sampling import Sampling


@pytest.fixture
def model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return Qwen2ForCausalLM(config).eval()


def test_cache_growth_and_last_logits(model):
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    cache = None
    for end in range(3, 6):
        prefix = ids[:, :end]
        full = tx.forward_logits(model, prefix, torch.ones_like(prefix))
        step, cache = tx.cached_logits(model, prefix if cache is None else prefix[:, -1:], cache)
        torch.testing.assert_close(step, full[:, -1:])
        assert len(cache) == 2
        for k, v in cache:
            assert k.shape == v.shape == (1, 2, end, 4)
    with pytest.raises(ValueError):
        tx.cached_logits(model, ids, cache)


@pytest.mark.parametrize("sampling", [None, Sampling(0.8, 10, 0.9)])
def test_replay_and_context_limit(model, sampling):
    ids = torch.tensor([[0, 3, 4, 0]])

    def run(cached):
        return tx.generate_ids(model, ids, ids.ne(0), 10, [], sampling=sampling,
                               generator=torch.Generator().manual_seed(7), use_cache=cached)

    expected = run(False)
    assert len(expected) == 6
    assert run(True) == run(True) == expected


def test_cached_inputs_eos_and_callback(monkeypatch):
    seen, emitted = [], []

    def fake(model, ids, cache):
        seen.append((ids.tolist(), cache))
        return torch.eye(3)[len(seen)].reshape(1, 1, 3), "past"

    monkeypatch.setattr(tx, "cached_logits", fake)
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=10))
    ids = torch.tensor([[3, 4]])
    args = (model, ids, torch.ones_like(ids))
    assert tx.greedy_ids(*args, 0, [], use_cache=True) == []
    assert tx.greedy_ids(*args, 5, [2], use_cache=True, on_token=emitted.append) == [1, 2]
    assert emitted == [1, 2]
    assert seen == [([[3, 4]], None), ([[1]], "past")]
