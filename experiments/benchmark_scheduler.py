"""Compare serial and interleaved CPU generation on the same burst."""
from statistics import mean, median
from time import perf_counter

from app.decode_scheduler import DecodeScheduler
from app.model_loader import ModelLoader
from app.prefix_cache import PrefixPool
from app.transformer import generate_ids


def run(model, jobs, width, batched=False):
    pool = PrefixPool(model, 8, 4)
    with DecodeScheduler(pool, width, batched=batched) as scheduler:
        start = perf_counter()
        states = [scheduler.submit(name, ids, mask, limit)
                  for name, ids, mask, limit in jobs]
        rounds = []
        while scheduler.pending:
            rounds.append("".join(key for key, _ in scheduler.step()))
        elapsed = perf_counter() - start
    assert pool.available == 8
    tokens = sum(len(s.generated_ids) for s in states)
    return states, rounds, (
        tokens / elapsed,
        1000 * mean(s.admitted - s.arrival for s in states),
        1000 * mean(s.first_token - s.arrival for s in states),
        1000 * mean(s.finished - s.arrival for s in states),
        100 * tokens / (width * len(rounds)),
    )


def benchmark(model, tokenizer):
    jobs = []
    for name, topic, limit in zip("ABC", ("France", "India", "Japan"), (6, 2, 4)):
        data = tokenizer("The capital city of " + topic + " is", return_tensors="pt")
        jobs.append((name, data.input_ids, data.attention_mask, limit))
    expected = [generate_ids(model, ids, mask, n, [], use_cache=True)
                for _, ids, mask, n in jobs]
    samples = {"serial": [], "phase11": [], "phase12": []}
    for trial in range(4):
        for mode in (samples if trial % 2 == 0 else reversed(samples)):
            states, rounds, metrics = run(model, jobs, 1 if mode == "serial" else 2, mode == "phase12")
            assert [s.generated_ids for s in states] == expected
            if trial:
                samples[mode].append(metrics)
            else:
                print(mode, rounds, flush=True)
    print("mode  tok/s  mean_wait_ms  mean_TTFT_ms  mean_latency_ms  slot_use_%")
    for width, rows in samples.items():
        print(width, *(round(median(col), 2) for col in zip(*rows)))


if __name__ == "__main__":
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    benchmark(loader.model, loader.tokenizer)
