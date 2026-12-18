"""Compare a pure Python CPU workload with the simulated waits in baseline.py."""

import sys
from statistics import median
from time import perf_counter

from app.request import Request
from experiments.concurrency.baseline import run_burst

LIMIT = 500_000
CHUNKS = 16
EXPECTED = 41_538


def count_primes(start: int, stop: int) -> int:
    """Count primes in [start, stop) using trial division."""
    count = 0
    for n in range(max(2, start), stop):
        divisor = 2
        while divisor * divisor <= n:
            if n % divisor == 0:
                break
            divisor += 1
        else:
            count += 1
    return count


def run_once(workers: int, limit: int = LIMIT) -> tuple[float, list[int]]:
    requests = [Request(str(i), "") for i in range(CHUNKS)]
    counts = [0] * CHUNKS

    def compute(request: Request) -> None:
        i = int(request.request_id)
        counts[i] = count_primes(i * limit // CHUNKS, (i + 1) * limit // CHUNKS)

    start = perf_counter()
    run_burst(requests, compute, workers)
    return (perf_counter() - start) * 1000, counts


def main() -> None:
    print(f"Python {sys.version.split()[0]} GIL enabled: {sys._is_gil_enabled()}")
    reference = None
    for workers in (1, 2, 4):
        samples = []
        for _ in range(5):
            elapsed, counts = run_once(workers)
            if reference is None:
                reference = counts
            if sum(counts) != EXPECTED or counts != reference:
                raise RuntimeError(f"Unexpected counts: {counts}")
            samples.append(elapsed)
        middle = median(samples)
        if workers == 1:
            baseline = middle
        print(f"{workers} workers | {sum(counts)} primes | median {middle:.2f} ms "
              f"[{min(samples):.2f}, {max(samples):.2f}] | {baseline/middle:.2f}x")


if __name__ == "__main__":
    main()
