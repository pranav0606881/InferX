"""Compare single-prompt CPU generation with and without KV caching."""

from statistics import median
from time import perf_counter

import torch

from app.paged_cache import PagedPool
from app.generation import stop_ids
from app.model_loader import ModelLoader
from app.transformer import greedy_ids


def metrics(times):
    if not times:
        return {}
    result = {"TTFT ms": times[0] * 1000, "total ms": times[-1] * 1000}
    if len(times) > 1:
        tpot = (times[-1] - times[0]) / (len(times) - 1)
        result["TPOT ms"] = tpot * 1000
        if tpot > 0:
            result["decode tokens/s"] = 1 / tpot
    return result


def benchmark(model, tokenizer, prompt, max_new_tokens):
    batch = tokenizer(prompt, return_tensors="pt").to(model.device)
    args = (model, batch.input_ids, batch.attention_mask, max_new_tokens, stop_ids(model))
    expected = greedy_ids(*args)
    print("Prompt tokens:", batch.input_ids.shape[1], "CPU threads:", torch.get_num_threads())
    print("Generated:", expected, repr(tokenizer.decode(expected, skip_special_tokens=True)))
    if not expected:
        return

    pool = PagedPool(model, 64, 4)
    modes = {"uncached": False, "dense": True, "paged": pool}
    runs = {name: [] for name in modes}
    for mode in (True, pool):
        if greedy_ids(*args, use_cache=mode) != expected:
            raise AssertionError("Cached warm-up differed from uncached IDs")
    names = list(modes)
    for trial in range(5):
        for name in names:
            runs[name].append(time_generation(args, expected, modes[name]))
        names = names[1:] + names[:1]
    for name, samples in runs.items():
        print("Mode:", name)
        for name in samples[0]:
            values = [run[name] for run in samples]
            print(name, [round(value, 3) for value in values], "median", round(median(values), 3))


def time_generation(args, expected, cached):
    times = []

    def record_token(token):
        times.append(perf_counter() - start)

    start = perf_counter()
    generated = greedy_ids(*args, on_token=record_token, use_cache=cached)
    if generated != expected or len(times) != len(expected):
        raise AssertionError("Timed run differed from warm-up")
    return metrics(times)


if __name__ == "__main__":
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    benchmark(loader.model, loader.tokenizer, "The capital of France is", 8)
