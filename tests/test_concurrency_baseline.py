from threading import Barrier

import pytest

from app.request import Request
from experiments.concurrency.baseline import run_burst


def test_sequential_wait_accumulates():
    ticks = iter([0, 0, 3, 3, 4, 4, 6])
    seen = []
    rows = run_burst(
        [Request(key, "") for key in "ABC"],
        lambda request: seen.append(request.request_id),
        clock=lambda: next(ticks),
    )
    assert seen == list("ABC")
    assert [r.wait for r in rows] == [0, 3, 4]
    assert [r.service for r in rows] == [3, 1, 2]
    assert [r.latency for r in rows] == [3, 4, 6]


def test_workers_overlap_and_return_submission_order():
    # Both workers must reach the barrier before either can finish.
    barrier = Barrier(2, timeout=5)
    rows = run_burst([Request(key, "") for key in "AB"], lambda _: barrier.wait(), 2)
    assert [r.request_id for r in rows] == ["A", "B"]


def test_empty_burst_and_invalid_worker_count():
    assert run_burst([], lambda _: None) == []
    with pytest.raises(ValueError):
        run_burst([], lambda _: None, workers=0)
