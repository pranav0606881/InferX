from contextlib import ExitStack

import pytest
import torch

from app import transformer as tr
from app.paged_cache import PackedBatch, PagedPool
from app.prefix_cache import PrefixPool
from app.sampling import Sampling
from app.token_scheduler import TokenScheduler
from tests.test_decode_scheduler import model, submit


def scheduler(pool, budget=4, chunk=3, width=3, eos=()):
    return TokenScheduler(pool, width, eos, token_budget=budget, chunk_size=chunk)


@pytest.mark.parametrize("pool_type", [PagedPool, PrefixPool])
def test_packed_mask_and_logits(model, monkeypatch, pool_type):
    pool = pool_type(model, 9, 2)
    pool.storage.fill_(float("nan"))
    with ExitStack() as stack:
        a, b, c = [stack.enter_context(pool.request()) for _ in range(3)]
        tr.cached_logits(model, torch.tensor([[1, 2]]), a)
        tr.cached_logits(model, torch.tensor([[5]]), c)
        original = tr.decoder_block
        calls = []

        def record(x, layer, tables, allowed, **kwargs):
            calls.append(x.shape)
            mask = allowed[0, 0].int().tolist()
            assert mask == [
                [1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 1],
            ]
            return original(x, layer, tables, allowed, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(tr, "decoder_block", record)
            chunks = [torch.tensor([row]) for row in ([3], [4, 7], [6])]
            actual = tr.mixed_logits(model, chunks, [a, b, c], [True, False, True])
        assert calls == [(1, 4, 16)] * 2
        assert [a.length, b.length, c.length] == [3, 2, 2]
        suffix = tr.mixed_logits(model, [torch.tensor([[8, 9]])], [b], [True])
        for logits, tokens in zip([*actual, suffix[0]], [[1, 2, 3], [5, 6], [4, 7, 8, 9]]):
            ids = torch.tensor([tokens])
            expected = tr.forward_logits(model, ids, torch.ones_like(ids))[0, -1]
            torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
    assert pool.available == 9


@pytest.mark.parametrize("budget,chunk", [(1, 4), (2, 1), (4, 2), (9, 8)])
@pytest.mark.parametrize("pool_type", [PagedPool, PrefixPool])
def test_budget_and_sampling(model, budget, chunk, pool_type):
    pool = pool_type(model, 12, 2)
    cases = [((0, 1, 2, 3, 4, 5), 3), ((1, 2, 6), 4), ((9,), 2)]
    settings = Sampling(0.8, 12, 0.9)
    with scheduler(pool, budget, chunk) as s:
        states = [submit(s, str(i), n, tokens, sampling=settings if i else None,
                         generator=torch.Generator().manual_seed(i))
                  for i, (tokens, n) in enumerate(cases)]
        trace = []
        while s.pending:
            s.step()
            assert 0 < sum(n for _, _, n in s.last_plan) <= budget
            assert all(0 < n <= (1 if kind == "decode" else chunk)
                       for _, kind, n in s.last_plan)
            trace.extend(key for key, _, _ in s.last_plan)
            assert len(trace) <= 20
        if budget == 1:
            assert trace[:6] == list("012012")
        for i, (tokens, n) in enumerate(cases):
            ids = torch.tensor([tokens])
            assert states[i].generated_ids == tr.generate_ids(
                model, ids, ids.ne(0), n, [], sampling=settings if i else None,
                generator=torch.Generator().manual_seed(i), use_cache=True)
        assert s.step() == [] and s.last_plan == [] and not s.reserved
    assert pool.available == 12


def test_late_prompt_and_reuse(model):
    pool = PrefixPool(model, 9, 2)
    with scheduler(pool, 3, 2) as s:
        a = submit(s, "A", 4, (1,))
        s.step()
        b = submit(s, "B", 2, (3, 4, 5, 6, 7))
        assert [key for key, _ in s.step()] == ["A"]
        assert s.last_plan == [("A", "decode", 1), ("B", "prefill", 2)]
        assert b.first_token is None and not pool.index
        s.step()
        assert [key for key, _ in s.step()] == ["A", "B"]
        assert a.reason == "limit" and len(pool.index) == 2
        c = submit(s, "C", 4, (3, 4, 5, 6, 7))
        s.step()
        assert s.last_plan == [("B", "decode", 1), ("C", "prefill", 1)]
        assert c.generated_ids == b.generated_ids[:1] and c.cache.length == 5
        while s.pending:
            s.step()
        assert c.reason == "context"
    assert pool.available == 9


def test_partial_cancel_eos_and_capacity(model):
    pool = PrefixPool(model, 3, 2)
    with scheduler(pool, 2, 2, eos=range(32)) as s:
        a = submit(s, "A", 3)
        b = submit(s, "B", 2)
        assert s.step() == [] and b.status == "waiting"
        assert not a.generated_ids and not pool.index
        s.cancel("A")
        assert s.step() == []
        assert len(s.step()) == 1 and b.reason == "eos"
    assert pool.available == 3


def test_failure_releases_selected_only(model, monkeypatch):
    pool = PrefixPool(model, 9, 2)
    with scheduler(pool, 2) as s:
        states = [submit(s, k, 3) for k in "ABC"]
        original = PackedBatch.write_layer

        def fail(self, *args):
            original(self, *args)
            raise RuntimeError("partial")

        with monkeypatch.context() as patch:
            patch.setattr(PackedBatch, "write_layer", fail)
            with pytest.raises(RuntimeError, match="partial"):
                s.step()
        assert [r.status for r in states] == ["failed", "failed", "running"]
        assert pool.available == 9 and s.reserved == 3
        while s.pending:
            s.step()
    assert pool.available == 9


def test_validation(model):
    pool = PagedPool(model, 3)
    for args in [(0, 2), (1, False), (1.5, 1), (2, -1)]:
        with pytest.raises(ValueError):
            scheduler(pool, *args)
    with pool.request() as cache:
        ids = torch.ones(1, 1, dtype=torch.long)
        with pytest.raises(ValueError):
            tr.mixed_logits(model, [ids, ids], [cache, cache], [True, True])
        assert pool.available == 3
