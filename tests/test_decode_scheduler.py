import pytest
import torch

from app import decode_scheduler as ds
from app.paged_cache import PagedPool
from app.prefix_cache import PrefixPool
from app.sampling import Sampling
from app.transformer import generate_ids


@pytest.fixture
def model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return Qwen2ForCausalLM(config).eval()


def submit(s, key, n, tokens=(3, 4, 5), **kwargs):
    ids = torch.tensor([tokens])
    return s.submit(key, ids, ids.ne(0), n, **kwargs)


@pytest.mark.parametrize("pool_type", [PagedPool, PrefixPool])
@pytest.mark.parametrize("sampling", [None, Sampling(0.8, 10, 0.9)])
def test_interleave(model, pool_type, sampling):
    pool = pool_type(model, 6, 2)
    ids = torch.tensor([[0, 3, 4, 5]])
    with ds.DecodeScheduler(pool, 2) as s:
        states = []
        for key, n in zip("ABC", [3, 1, 2]):
            states.append(submit(s, key, n, (0, 3, 4, 5), sampling=sampling,
                                 generator=torch.Generator().manual_seed(n)))
        assert [[k for k, _ in s.step()] for _ in range(3)] == [
            ["A", "B"], ["A", "C"], ["A", "C"]]
        assert not s.pending and s.reserved == 0 and s.step() == []
        for state in states:
            assert state.generated_ids == generate_ids(
                model, ids, ids.ne(0), state.limit, [], sampling=sampling,
                generator=torch.Generator().manual_seed(state.limit), use_cache=True)
            assert state.arrival <= state.admitted <= state.first_token <= state.finished
            assert state.status == "finished" and state.cache is None
    assert pool.available == 6


def test_capacity_fifo_and_late_arrival(model):
    pool = PagedPool(model, 4, 2)
    with ds.DecodeScheduler(pool, 3) as s:
        a = submit(s, "A", 4)
        s.step()
        assert s.reserved == 3 and pool.available == 2
        b = submit(s, "B", 2)
        c = submit(s, "C", 1, (1,))
        s.step()
        assert b.status == c.status == "waiting"
        s.step()
        s.step()
        assert a.reason == "limit" and pool.available == 4
        assert [key for key, _ in s.step()] == ["B", "C"]
        assert b.status == "running"
    assert b.status == "cancelled" and pool.available == 4


def test_limits_and_validation(model):
    with ds.DecodeScheduler(PagedPool(model, 4, 2), 1) as s:
        assert submit(s, "A", 0).reason == "limit"
        assert submit(s, "A", 1, (1,) * 8).reason == "context"
        for n, tokens in [(-1, (1,)), (1, (0,))]:
            with pytest.raises(ValueError):
                submit(s, "A", n, tokens)
        state = submit(s, "A", 20, (1,) * 7)
        with pytest.raises(ValueError):
            submit(s, "A", 1)
        s.step()
        assert len(state.generated_ids) == 1 and state.reason == "context"
    with ds.DecodeScheduler(PagedPool(model, 1, 2), 1) as s:
        with pytest.raises(ValueError):
            submit(s, "A", 1)
        assert not s.pending


def test_eos_and_cancel(model):
    pool = PrefixPool(model, 6, 2)
    with ds.DecodeScheduler(pool, 1, range(32)) as s:
        a = submit(s, "A", 3)
        b = submit(s, "B", 2)
        s.cancel("B")
        s.step()
        assert a.reason == "eos" and len(a.generated_ids) == 1
        assert b.reason == "cancelled" and b.first_token is None
    assert pool.available == 6


def test_failure_releases_shared_blocks(model, monkeypatch):
    pool = PrefixPool(model, 6, 2)
    with pytest.raises(RuntimeError, match="decode"), ds.DecodeScheduler(pool, 2) as s:
        a = submit(s, "A", 3)
        b = submit(s, "B", 3)
        s.step()
        assert max(pool.refs) == 2

        def fail(*args):
            raise RuntimeError("decode")

        monkeypatch.setattr(ds, "select_token", fail)
        s.step()
    assert a.reason == "failed" and b.reason == "cancelled"
    assert pool.available == 6 and not s.pending and not s.reserved


@pytest.mark.parametrize("pool_type", [PagedPool, PrefixPool])
def test_ragged_forward(model, pool_type, monkeypatch):
    from app import transformer as tr

    pool = pool_type(model, 8, 2)
    pool.storage.fill_(float("nan"))
    prompts = [torch.tensor([[3, 4, 5]]), torch.tensor([[3, 4, 6, 7, 8]])]
    with pool.request() as a, pool.request() as b:
        for ids, cache in zip(prompts, (a, b)):
            tr.cached_logits(model, ids, cache)
        with pytest.raises(ValueError):
            tr.batched_decode_logits(model, torch.ones(2, 1, dtype=torch.long), [a, a])
        for step in range(2):
            tokens = torch.tensor([[9 + step], [11 + step]])
            prompts = [torch.cat((ids, row[None]), 1) for ids, row in zip(prompts, tokens)]
            expected = torch.cat([
                tr.forward_logits(model, ids, torch.ones_like(ids))[:, -1:] for ids in prompts
            ])
            calls = []
            original = tr.decoder_block

            def record(x, layer, tables, allowed, **kwargs):
                calls.append(x.shape)
                assert allowed.shape == (2, 1, 1, 6 + step)
                assert allowed.sum(-1).flatten().tolist() == [4 + step, 6 + step]
                return original(x, layer, tables, allowed, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(tr, "decoder_block", record)
                actual = tr.batched_decode_logits(model, tokens, [a, b])
            assert calls == [(2, 1, 16)] * 2
            assert actual.shape == (2, 1, 32)
            assert [a.length, b.length] == [4 + step, 6 + step]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert pool.available == 8


def test_dynamic_batch(model, monkeypatch):
    calls = []
    original = ds.batched_decode_logits

    def record(model, ids, caches):
        calls.append([c.length for c in caches])
        return original(model, ids, caches)

    monkeypatch.setattr(ds, "batched_decode_logits", record)
    pool = PrefixPool(model, 10, 2)
    with ds.DecodeScheduler(pool, 2) as s:
        a = submit(s, "A", 5)
        b = submit(s, "B", 2, (1,))
        s.step()
        c = submit(s, "C", 3, (3, 4, 6))
        assert [k for k, _ in s.step()] == ["A", "B"]
        assert b.reason == "limit" and c.status == "waiting"
        s.step()
        s.step()
        s.cancel("A")
        assert [k for k, _ in s.step()] == ["C"]
        assert a.reason == "cancelled" and not s.reserved
        assert calls == [[3, 1], [5, 3]]
    assert pool.available == 10


def test_partial_batch_write_failure(model, monkeypatch):
    from app.paged_cache import DecodeBatch

    pool = PrefixPool(model, 6, 2)
    with ds.DecodeScheduler(pool, 2) as s:
        states = [submit(s, key, 3, (3, 4)) for key in "ABC"]
        s.step()
        original = DecodeBatch.write_layer

        def fail(self, *args):
            original(self, *args)
            raise RuntimeError("partial write")

        monkeypatch.setattr(DecodeBatch, "write_layer", fail)
        with pytest.raises(RuntimeError, match="partial write"):
            s.step()
        assert [r.status for r in states] == ["failed", "failed", "waiting"]
        assert not s.reserved and pool.available == 6
        assert s.step()[0][0] == "C"
    assert pool.available == 6


@pytest.mark.parametrize("batched", [False, True])
def test_mixed_sampling_and_retirement(model, batched):
    pool = PrefixPool(model, 12, 2)
    with ds.DecodeScheduler(pool, 3, batched=batched) as s:
        cases = [((3, 4, 5), 5, None), ((3, 4, 6, 7), 2, Sampling(0.7, 8, 0.9)),
                 ((8,), 4, Sampling(1.2, 16, 0.8))]
        states = [submit(s, str(i), n, tokens, sampling=settings,
                         generator=torch.Generator().manual_seed(i))
                  for i, (tokens, n, settings) in enumerate(cases)]
        while s.pending:
            s.step()
        for i, (tokens, n, settings) in enumerate(cases):
            ids = torch.tensor([tokens])
            assert states[i].generated_ids == generate_ids(
                model, ids, ids.ne(0), n, [], sampling=settings,
                generator=torch.Generator().manual_seed(i), use_cache=True)
    assert pool.available == 12
