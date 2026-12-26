from app.engine import Job
from app.metrics import Metrics, percentiles


def test_nearest_rank():
    assert percentiles([]) == dict(count=0, p50=None, p95=None, p99=None)
    assert percentiles(range(100, 0, -1)) == dict(count=100, p50=50, p95=95, p99=99)


def test_clock_and_windows():
    now = 100
    metrics = Metrics(256, lambda: now)
    job = Job(None, 1, False, metrics)
    metrics.observe(job, 0)
    now += .25
    metrics.observe(job, 1)
    metrics.observe(job, 1)
    now += 1
    metrics.observe(job, 4)
    metrics.finish(job, "completed")
    metrics.finish(job, "cancelled")
    result = metrics.snapshot(2)
    assert result["ttft_ms"] == dict(count=1, p50=250, p95=250, p99=250)
    assert result["latency_ms"]["p99"] == 1250
    assert result["output_tokens_per_second"] == .4
    assert result["outcomes"]["cancelled"] == 0
    now = 110
    assert metrics.snapshot(0)["output_tokens_per_second"] == .3
    now += 1
    assert metrics.snapshot(0)["output_tokens_per_second"] == 0
    assert metrics.tokens == 4
    metrics.latency.extend(range(2000))
    assert len(metrics.latency) == 1024 and metrics.latency[0] == 976
