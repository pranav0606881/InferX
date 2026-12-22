"""Time CPU prefill including prefix lookup, projection and release."""
from statistics import median
from time import perf_counter

import torch

from app.model_loader import ModelLoader
from app.paged_cache import PagedPool
from app.prefix_cache import PrefixPool
from app.transformer import cached_logits


def prefill(model, ids, pool):
    if pool is None:
        return cached_logits(model, ids)[0]
    with pool.request() as cache:
        return cached_logits(model, ids, cache)[0]


def benchmark(model, tokenizer):
    ids = tokenizer("The capital of France is Paris. " * 32,
                    return_tensors="pt").input_ids[:, :128].to(model.device)
    expected = prefill(model, ids, None)
    print("CPU threads", torch.get_num_threads(), "tokens", ids.size(1), flush=True)
    for size in (8, 16):
        blocks = 256 // size
        modes = {"dense": None, "paged": PagedPool(model, blocks, size), "cold": None}
        for matched in (64, 128):
            seed = ids.clone()
            if matched < ids.size(1):
                seed[:, matched] = 0 if ids[0, matched] else 1
            modes[matched] = seed
        samples = {name: [] for name in modes}
        order = list(modes)
        for trial in range(6):
            for name in order:
                pool = modes[name]
                if name == "cold":
                    pool = PrefixPool(model, blocks, size)
                elif isinstance(name, int):
                    # Reset outside timing so each trial has the same overlap.
                    seed = pool
                    pool = PrefixPool(model, blocks, size)
                    prefill(model, seed, pool)
                start = perf_counter()
                actual = prefill(model, ids, pool)
                elapsed = 1000 * (perf_counter() - start)
                torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)
                if isinstance(pool, PrefixPool):
                    target = min(name, ids.size(1) - 1) // size * size if name != "cold" else 0
                    assert pool.last_reused == target
                if trial:
                    samples[name].append(elapsed)
            order = order[1:] + order[:1]
        for name, times in samples.items():
            reused = min(name, ids.size(1) - 1) // size * size if isinstance(name, int) else 0
            print(size, name, "reused", reused, "median ms", round(median(times), 2), flush=True)


if __name__ == "__main__":
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    benchmark(loader.model, loader.tokenizer)
