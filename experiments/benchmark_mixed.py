"""Time a late prompt while a short request is streaming."""
from statistics import median
from time import perf_counter

from app.decode_scheduler import DecodeScheduler
from app.model_loader import ModelLoader
from app.prefix_cache import PrefixPool
from app.token_scheduler import TokenScheduler
from app.transformer import generate_ids


def run(model, jobs, chunk):
    pool = PrefixPool(model, 32, 8)
    scheduler = (TokenScheduler(pool, 2, token_budget=chunk + 1, chunk_size=chunk)
                 if chunk else DecodeScheduler(pool, 2))
    with scheduler as s:
        start = perf_counter()
        a = s.submit("A", *jobs[0])
        s.step()
        times = [a.first_token]
        b = s.submit("B", *jobs[1])
        rounds = 1
        mixed = 0
        while s.pending:
            events = s.step()
            rounds += 1
            if chunk:
                assert sum(n for _, _, n in s.last_plan) <= chunk + 1
                mixed += len({kind for _, kind, _ in s.last_plan}) == 2
            if any(key == "A" for key, _ in events):
                times.append(perf_counter())
        elapsed = perf_counter() - start
    assert pool.available == 32
    return [a.generated_ids, b.generated_ids], (
        sum(len(r.generated_ids) for r in (a, b)) / elapsed,
        1000 * max(y - x for x, y in zip(times, times[1:])),
        1000 * (b.first_token - b.arrival), 1000 * elapsed, rounds, mixed)


if __name__ == "__main__":
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    model = loader.model
    jobs = []
    for prompt, limit in [("The capital of France is", 8),
                          ("Water flows downhill. " * 20 + "Why?", 3)]:
        data = loader.tokenizer(prompt, return_tensors="pt")
        jobs.append((data.input_ids, data.attention_mask, limit))
    print("prompt lengths", [ids.size(1) for ids, _, _ in jobs], flush=True)
    expected = [generate_ids(model, ids, mask, n, [], use_cache=True) for ids, mask, n in jobs]
    samples = {0: [], 16: [], 32: []}
    for trial in range(4):
        for chunk in (samples if trial % 2 == 0 else reversed(samples)):
            outputs, metrics = run(model, jobs, chunk)
            assert outputs == expected, (chunk, outputs, expected)
            if trial:
                samples[chunk].append(metrics)
    print("chunk (0=Phase12), output tok/s, max A event gap ms, B TTFT ms, total ms, rounds, mixed")
    for chunk, rows in samples.items():
        print(chunk, *(round(median(column), 2) for column in zip(*rows)))
