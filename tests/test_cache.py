from types import SimpleNamespace

import pytest
import torch

from app import transformer as tx
from app.prefix_cache import PrefixPool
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


def test_fragmented_pages_and_exhaustion(model):
    pool = tx.PagedPool(model, 3, 2)
    ids = torch.tensor([[3, 4, 5]])
    with pool.request() as a, pool.request() as b:
        tx.cached_logits(model, ids[:, :2], a)
        tx.cached_logits(model, ids[:, 1:], b)
        with pytest.raises(MemoryError):
            a.reserve(5)
        assert pool.available == 1 and a.length == 2
        actual, _ = tx.cached_logits(model, ids[:, -1:], a)
        assert a._blocks == [0, 2]
        torch.testing.assert_close(actual, tx.cached_logits(model, ids)[0])
        with pytest.raises(MemoryError):
            tx.cached_logits(model, ids[:, :1], b)
        assert pool.available == 0
    assert pool.available == 3
    with pytest.raises(ValueError):
        tx.cached_logits(model, ids[:, :1], a)


@pytest.mark.parametrize("sampling", [None, Sampling(0.8, 10, 0.9)])
def test_paged_reuse(model, sampling):
    pool = tx.PagedPool(model, 4, 2)
    pool.storage.fill_(float("nan"))
    ids = torch.tensor([[0, 3, 4, 0]])

    def run(mode, stops):
        return tx.generate_ids(model, ids, ids.ne(0), 10, stops, sampling=sampling,
                               generator=torch.Generator().manual_seed(7), use_cache=mode)

    expected = run(True, [])
    assert run(pool, []) == expected
    assert run(pool, expected[:1]) == expected[:1]
    assert run(pool, []) == expected
    assert pool.available == 4


def test_paged_cleanup(model):
    pool = tx.PagedPool(model, 1, 2)
    ids = torch.tensor([[3, 4]])
    args = model, ids, ids.ne(0), 3, []

    def cancel(token):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        tx.generate_ids(*args, use_cache=pool, on_token=cancel)
    assert pool.available == 1
    with pytest.raises(MemoryError):
        tx.generate_ids(*args, use_cache=pool)
    assert pool.available == 1

@pytest.mark.parametrize("size,expected", [(1, 5), (2, 4), (3, 3), (8, 0)])
def test_prefix_parity(model, size, expected):
    pool = PrefixPool(model, 12, size)
    for i, last in enumerate([8, 9, 9]):
        ids = torch.tensor([[3, 4, 5, 6, 7, last]])
        with pool.request() as cache:
            actual, _ = tx.cached_logits(model, ids, cache)
            assert pool.last_reused == (expected if i else 0)
            torch.testing.assert_close(actual, tx.cached_logits(model, ids)[0])
            assert cache.length == 6
        assert pool.available == 12


def test_prefix_ownership(model):
    pool = PrefixPool(model, 4, 2)
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with pool.request() as a:
        tx.cached_logits(model, ids, a)
        with pool.request() as b:
            tx.cached_logits(model, ids, b)
            assert a._blocks == [0, 1, 2] and b._blocks == [0, 1, 3]
            assert pool.refs == [2, 2, 1, 1]
            tx.cached_logits(model, torch.tensor([[8]]), b)
            with pool.request() as c, pytest.raises(MemoryError):
                tx.cached_logits(model, ids, c)
        assert pool.refs == [1, 1, 1, 0]
        actual, _ = tx.cached_logits(model, torch.tensor([[9]]), a)
        full = torch.tensor([[3, 4, 5, 6, 7, 9]])
        torch.testing.assert_close(actual, tx.cached_logits(model, full)[0])
    assert pool.available == 4


def test_prefix_eviction_and_ancestry(model):
    pool = PrefixPool(model, 3, 2)
    for tokens, reused in [([1, 2, 3, 4], 0), ([5, 6, 3, 4], 0),
                           ([1, 2, 3, 4, 5], 2), ([5, 6, 3, 4], 0)]:
        ids = torch.tensor([tokens])
        with pool.request() as cache:
            actual, _ = tx.cached_logits(model, ids, cache)
            assert pool.last_reused == reused
            torch.testing.assert_close(actual, tx.cached_logits(model, ids)[0])


@pytest.mark.parametrize("sampling", [None, Sampling(0.8, 10, 0.9)])
def test_prefix_generation(model, sampling):
    ids = torch.tensor([[0, 3, 4, 5, 6, 7]])
    pool = PrefixPool(model, 4, 2)

    def run(mode, callback=None, stops=()):
        return tx.generate_ids(model, ids, ids.ne(0), 3, stops, sampling=sampling,
                               generator=torch.Generator().manual_seed(7),
                               use_cache=mode, on_token=callback)

    expected = run(True)
    assert run(tx.PagedPool(model, 4, 2)) == run(pool) == run(pool) == expected
    assert pool.last_reused == 4
    assert run(pool, stops=expected[:1]) == expected[:1]
    with pytest.raises(ZeroDivisionError):
        run(pool, lambda token: 1 / 0)
    assert pool.available == 4


def test_prefix_failed_prefill(model, monkeypatch):
    pool = PrefixPool(model, 2, 2)

    def fail(*args, **kwargs):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(tx, "project", fail)
    with pool.request() as cache, pytest.raises(RuntimeError):
        tx.cached_logits(model, torch.tensor([[1, 2, 3, 4]]), cache)
    assert not pool.index and pool.available == len(pool._free) == 2


def test_prefix_slot_failure(model, monkeypatch):
    pool = PrefixPool(model, 2, 2)

    def fail(*args, **kwargs):
        raise RuntimeError("slot allocation failed")

    monkeypatch.setattr(torch, "tensor", fail)
    with pool.request() as cache, pytest.raises(RuntimeError, match="slot allocation"):
        cache.reserve(4)
    assert pool.refs == [0, 0]
    assert sorted(pool._free) == [0, 1]
