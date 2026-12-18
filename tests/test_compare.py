import asyncio

from app.request import Request
from experiments.concurrency.compare import async_burst, process_counts
from experiments.concurrency.cpu_bound import run_once


def test_async_waits():
    assert asyncio.run(async_burst([])) == []
    rows = asyncio.run(async_burst([Request(key, "") for key in "CB"]))
    assert [row.request_id for row in rows] == ["C", "B"]


def test_process_chunks():
    assert process_counts(2, 101) == run_once(1, 101)[1]
