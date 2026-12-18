"""Run with python -m experiments.concurrency.compare."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from app.request import Request
from .baseline import Timing, delays, print_results, run_burst, simulate
from .cpu_bound import CHUNKS, EXPECTED, LIMIT, count_primes, run_once


async def async_burst(requests):
    arrival = perf_counter()

    async def process(request):
        start = perf_counter()
        await asyncio.sleep(delays[request.request_id])
        return Timing(request.request_id, start - arrival, perf_counter() - start)

    return await asyncio.gather(*(process(request) for request in requests))


def process_counts(workers, limit=LIMIT):
    bounds = [i * limit // CHUNKS for i in range(CHUNKS + 1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(count_primes, bounds[:-1], bounds[1:]))


def main():
    requests = [Request(key, "") for key in delays]
    for workers in (1, 3):
        print("Wait workers", workers)
        print_results(run_burst(requests, simulate, workers))
    print("asyncio")
    print_results(asyncio.run(async_burst(requests)))

    elapsed, reference = run_once(1)
    if sum(reference) != EXPECTED:
        raise RuntimeError("Incorrect serial count")
    print(f"Serial {elapsed:.2f} ms", flush=True)
    for workers in (1, 2, 4):
        start = perf_counter()
        counts = process_counts(workers)
        duration = (perf_counter() - start) * 1000
        if counts != reference:
            raise RuntimeError("Process chunk mismatch")
        print(f"{workers} processes {duration:.2f} ms, {sum(counts)} primes", flush=True)


if __name__ == "__main__":
    main()
