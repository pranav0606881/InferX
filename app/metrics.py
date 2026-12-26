"""Per-engine counters. Only the serving event loop updates or reads them."""
from collections import deque
from math import ceil
from time import monotonic


def percentiles(samples):
    values = sorted(samples)
    return {"count": len(values), **{
        f"p{p}": values[ceil(p * len(values) / 100) - 1] if values else None
        for p in (50, 95, 99)
    }}


class Metrics:
    def __init__(self, capacity, clock=monotonic):
        self.clock = clock
        self.capacity = capacity
        self.used = self.reserved = self.active = self.tokens = 0
        self.outcomes = dict(completed=0, cancelled=0, overloaded=0, invalid=0,
                             failed=0, unavailable=0, slow_consumer=0)
        self.latency = deque(maxlen=1024)
        self.ttft = deque(maxlen=1024)
        self.buckets = deque()

    def _expire(self, second):
        while self.buckets and self.buckets[0][0] <= second - 10:
            self.buckets.popleft()

    def observe(self, job, count):
        if count <= job.observed:
            return
        now = self.clock()
        if not job.observed:
            self.ttft.append((now - job.start) * 1000)
        delta = count - job.observed
        job.observed = count
        self.tokens += delta
        second = int(now)
        self._expire(second)
        if not self.buckets or self.buckets[-1][0] != second:
            self.buckets.append([second, 0])
        self.buckets[-1][1] += delta

    def finish(self, job, outcome):
        if job.finished:
            return
        job.finished = True
        self.outcomes[outcome] += 1
        if outcome == "completed":
            self.latency.append((self.clock() - job.start) * 1000)

    def snapshot(self, queued):
        self._expire(int(self.clock()))
        return dict(queue_depth=queued, active_requests=self.active,
                    outcomes=self.outcomes.copy(), output_tokens=self.tokens,
                    output_tokens_per_second=sum(n for _, n in self.buckets) / 10,
                    ttft_ms=percentiles(self.ttft), latency_ms=percentiles(self.latency),
                    kv_cache=dict(total_blocks=self.capacity, used_blocks=self.used,
                                  reserved_blocks=self.reserved,
                                  utilization=self.used / self.capacity))
