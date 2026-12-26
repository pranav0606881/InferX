from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.benchmark_serving import stream, verify
from experiments.report_serving import render, summarize


def frame(text, finish=None):
    choice = dict(text=text, finish_reason=finish)
    return b"data: " + json.dumps(dict(choices=[choice])).encode() + b"\n"


DONE = b"data: [DONE]\n"


def test_client_clock_excludes_empty_frames():
    lines = [frame(""), b"\n", frame(" Pa"), frame("ris"), frame("", "length"), DONE]
    assert stream(lines, 10, iter([10.125, 11]).__next__) == dict(
        text=" Paris", first_ms=125, ms=1000)


@pytest.mark.parametrize("lines", [
    [frame("x"), DONE], [frame("x", "stop")], [frame("", "stop"), DONE],
    [frame("x", "length"), frame("extra"), DONE], [b"broken"],
])
def test_incomplete_stream_fails(lines):
    with pytest.raises(ValueError):
        stream(lines, 0)


def test_outcomes_and_cache_cleanup():
    before = dict(outcomes=dict(completed=4, overloaded=1, failed=0), output_tokens=12)
    after = dict(outcomes=dict(completed=5, overloaded=2, failed=0), output_tokens=16,
                 active_requests=0, queue_depth=0, kv_cache=dict(used_blocks=0, reserved_blocks=0))
    replies = [dict(ms=23), dict(rejected_ms=2)]
    assert verify(before, after, replies) == 4
    for section, key in [("outcomes", "failed"), ("outcomes", "completed"),
                         ("kv_cache", "used_blocks"), ("kv_cache", "reserved_blocks")]:
        bad = deepcopy(after)
        bad[section][key] += 1
        with pytest.raises(AssertionError):
            verify(before, bad, replies)


def test_rates_use_elapsed_time_and_exclude_rejections_from_latency():
    def row(seconds, duration):
        return dict(seconds=seconds, tokens=4, polls=[], engine_ttft_ms=[100],
                    engine_latency_ms=[duration-1],
                    replies=[dict(ms=duration, first_ms=120), dict(rejected_ms=5)])
    s = summarize([row(1, 900), row(3, 2900)])
    assert s["tps"] == 2 and s["rps"] == .5
    assert s["ok"] == s["rejected"] == 2
    assert s["latency"] == dict(count=2, p50=900, p95=2900, p99=2900)


def test_published_report_matches_raw_samples():
    path = Path(__file__).parents[1] / "docs" / "benchmarks" / "phase20.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for case in data["scenarios"]:
        rows = [r for r in data["bursts"] if r["case"] == case["case"]]
        assert sorted(r["trial"] for r in rows) == list(range(1, data["environment"]["repeats"]+1))
        for row in rows:
            assert len(row["replies"]) == case["clients"]
            assert len(row["engine_ttft_ms"]) == len(row["engine_latency_ms"]) == sum(
                "ms" in r for r in row["replies"])
            assert bool(row["polls"]) == case["monitored"]
    assert render(data) == path.with_suffix(".md").read_text(encoding="utf-8")
