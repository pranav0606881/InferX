"""Run from the project root with python -m experiments.concurrency.baseline"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

from app.request import Request
from app.scheduler import RequestQueue


delays = {"A": 0.30, "B": 0.05, "C": 0.10}


class Timing:
    def __init__(self, request_id, wait, service):
        self.request_id = request_id
        self.wait = wait
        self.service = service
        self.latency = wait + service


def simulate(request):
    seconds = delays[request.request_id]
    sleep(seconds)


def process(request, work, arrival, clock):
    start = clock()
    work(request)
    finish = clock()

    wait = start - arrival
    service = finish - start
    return Timing(request.request_id, wait, service)


def run_burst(requests, work, workers=1, clock=perf_counter):
    if workers < 1:
        raise ValueError("workers must be positive")

    queue = RequestQueue()
    for request in requests:
        queue.enqueue(request)

    results = []
    arrival = clock()

    if workers == 1:
        # Finish one request before starting the next.
        while not queue.is_empty():
            request = queue.dequeue()
            result = process(request, work, arrival, clock)
            results.append(result)
    else:
        # Submit all requests before waiting for any results.
        jobs = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while not queue.is_empty():
                request = queue.dequeue()
                job = pool.submit(process, request, work, arrival, clock)
                jobs.append(job)

            for job in jobs:
                result = job.result()
                results.append(result)

    return results


def print_results(results):
    elapsed = 0
    for result in results:
        print("Request", result.request_id)
        print("  Wait (ms)", round(result.wait * 1000, 1))
        print("  Service (ms)", round(result.service * 1000, 1))
        print("  Latency (ms)", round(result.latency * 1000, 1))

        if result.latency > elapsed:
            elapsed = result.latency

    if elapsed > 0:
        throughput = len(results) / elapsed
        print("Total time (ms)", round(elapsed * 1000, 1))
        print("Requests per second", round(throughput, 2))


def main():
    requests = []
    for request_id in delays:
        request = Request(request_id, "Simulated wait")
        requests.append(request)

    print("One worker")
    results = run_burst(requests, simulate, 1)
    print_results(results)

    print("Three workers")
    results = run_burst(requests, simulate, 3)
    print_results(results)


if __name__ == "__main__":
    main()
