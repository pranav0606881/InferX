"""Phase 20. Run locally with python -m experiments.benchmark_serving."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import platform
import socket
from threading import Barrier, Event, Thread
from time import perf_counter, sleep

import psutil
import torch
import transformers
import uvicorn

from app.generation import stop_ids
from app.main import MODEL, app
from app.token_scheduler import TokenScheduler
from app.transformer import greedy_ids

SHORT = "The capital of France is"
LONG = " hello" * 64 + " " + SHORT
# name, simultaneous clients, prompt, output ceiling, concurrent metrics reader
CASES = [(f"burst-{n}", n, SHORT, 4, False) for n in (1, 2, 4, 8, 12)] + [
    ("long-input", 1, LONG, 4, False),
    ("long-output", 1, SHORT, 8, False),
    ("poll-4", 4, SHORT, 4, True),
]


def rss():
    return psutil.Process().memory_info().rss / 2**20


@contextmanager
def serve():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        start = perf_counter()
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive() or perf_counter() - start > 300:
                    raise RuntimeError("Startup failed or timed out")
                sleep(.02)
            if app.state.engine is None:
                raise RuntimeError("Model unavailable")
            yield sock.getsockname()[1], app.state.engine, perf_counter() - start
        finally:
            server.should_exit = True
            thread.join(60)
            if thread.is_alive():
                raise RuntimeError("Server did not shut down")


def metrics(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Metrics unavailable")
        return json.load(response)
    finally:
        conn.close()


def stream(lines, start, clock=perf_counter):
    first = None
    parts = []
    finished = False
    for line in lines:
        if not line.strip():
            continue
        if line.strip() == b"data: [DONE]":
            if not finished or first is None:
                raise ValueError("Incomplete or empty test completion")
            return dict(text="".join(parts), first_ms=first, ms=(clock()-start)*1000)
        if not line.startswith(b"data: ") or finished:
            raise ValueError("Unexpected stream frame")
        choice = json.loads(line[6:])["choices"][0]
        if choice["text"] and first is None:
            first = (clock()-start)*1000
        parts.append(choice["text"])
        finished = choice["finish_reason"] in ("length", "stop")
    raise ValueError("Missing DONE")


def client(port, body, barrier):
    conn = HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        barrier.wait(timeout=30)
        start = perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 503 and json.load(response)["error"]["code"] == "overloaded":
            return dict(rejected_ms=(perf_counter()-start)*1000)
        if response.status != 200:
            raise RuntimeError(f"Unexpected HTTP {response.status}")
        return stream(response, start)
    finally:
        conn.close()


def poll(port, stop):
    samples = []
    while not stop.is_set():
        start = perf_counter()
        snapshot = metrics(port)
        samples.append(dict(ms=(perf_counter()-start)*1000,
                            queue=snapshot["queue_depth"], used=snapshot["kv_cache"]["used_blocks"]))
        stop.wait(max(0, 1 - (perf_counter()-start)))
    return samples


def verify(before, after, replies):
    successes = sum("ms" in r for r in replies)
    delta = {k: v-before["outcomes"][k] for k, v in after["outcomes"].items()}
    if not successes or delta.pop("completed") != successes or (
            delta.pop("overloaded") != len(replies)-successes or any(delta.values())):
        raise AssertionError("Outcome mismatch")
    cache = after["kv_cache"]
    if after["active_requests"] or after["queue_depth"] or cache["used_blocks"] or cache["reserved_blocks"]:
        raise AssertionError("Engine did not drain")
    return after["output_tokens"] - before["output_tokens"]


def burst(port, engine, case, trial, reference=None):
    name, width, prompt, limit, monitored = case
    body = json.dumps(dict(model=MODEL, prompt=prompt, temperature=0,
                           max_tokens=limit, stream=True))
    before = metrics(port)
    stop = Event()
    times = []
    barrier = Barrier(width + 1, action=lambda: times.append(perf_counter()))
    with ThreadPoolExecutor(width+1) as pool:
        jobs = [pool.submit(client, port, body, barrier) for _ in range(width)]
        reader = pool.submit(poll, port, stop) if monitored else None
        try:
            barrier.wait(timeout=30)
            replies = [job.result() for job in jobs]
            seconds = perf_counter() - times[0]
        finally:
            stop.set()
        samples = reader.result() if reader else []
    after = metrics(port)
    tokens = verify(before, after, replies)
    good = [r for r in replies if "ms" in r]
    if width <= engine.waiting and len(good) != width:
        raise AssertionError("Unexpected overload within waiting capacity")
    if reference is not None:
        text, count = reference
        if tokens != count * len(good) or any(r["text"] != text for r in good):
            raise AssertionError(f"Output mismatch in {name}: {replies}")
    # No other clients on this ephemeral server. Both deques are stable after drain.
    return dict(case=name, trial=trial, seconds=seconds, tokens=tokens, replies=replies,
                engine_ttft_ms=list(engine.metrics.ttft)[-len(good):],
                engine_latency_ms=list(engine.metrics.latency)[-len(good):],
                rss_mib=rss(), polls=samples)


def direct(engine, repeats):
    model = engine.scheduler.pool.model
    pool = engine.scheduler.pool
    batch = engine.tokenizer(SHORT, return_tensors="pt")
    ids, mask = batch.input_ids, batch.attention_mask
    expected = greedy_ids(model, ids, mask, 8, [])
    rows = []
    modes = ["uncached", "dense", "paged", "serial", "batched"]
    for trial in range(repeats+1):
        for mode in modes:
            start = perf_counter()
            if mode in ("serial", "batched"):
                width = 1 if mode == "serial" else 2
                with TokenScheduler(pool, width, token_budget=64, chunk_size=32) as scheduler:
                    states = [scheduler.submit(str(i), ids, mask, n)
                              for i, n in enumerate((6, 2, 4, 4))]
                    while scheduler.pending:
                        scheduler.step()
                result = [s.generated_ids for s in states]
                target = [expected[:n] for n in (6, 2, 4, 4)]
            else:
                cache = {"uncached": False, "dense": True, "paged": pool}[mode]
                result = [greedy_ids(model, ids, mask, 8, [], use_cache=cache)]
                target = [expected]
            seconds = perf_counter()-start
            if result != target or pool.available != engine.metrics.capacity:
                raise AssertionError(f"Parity or cleanup failure in {mode}")
            rows.append(dict(mode=mode, trial=trial, seconds=seconds,
                             tokens=sum(map(len, result)), rss_mib=rss()))
            print(mode, trial, round(seconds, 3), flush=True)
        modes.reverse()
    return expected, rows


def run(repeats):
    info = dict(utc=datetime.now(timezone.utc).isoformat(), model=MODEL,
                python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, os=platform.platform(),
                cpu=platform.processor(), threads=torch.get_num_threads(),
                precision=os.getenv("INFERX_PRECISION", "fp32"), repeats=repeats,
                rss_before_mib=rss())
    with serve() as (port, engine, startup):
        pool = engine.scheduler.pool
        info.update(startup_s=startup, rss_loaded_mib=rss(), pool_mib=pool.storage.nbytes/2**20,
                    blocks=pool.available, block_size=pool.block_size,
                    slots=engine.scheduler.max_active, waiting=engine.waiting)
        cold = burst(port, engine, CASES[0], 0)
        print("first request", cold, flush=True)
        references = {}
        scenarios = []
        for name, width, prompt, limit, monitored in CASES:
            batch = engine.tokenizer(prompt, return_tensors="pt")
            if (prompt, limit) not in references:
                ids = greedy_ids(pool.model, batch.input_ids, batch.attention_mask, limit,
                                 stop_ids(pool.model), use_cache=True)
                references[prompt, limit] = (engine.tokenizer.decode(ids, skip_special_tokens=True), len(ids))
            scenarios.append(dict(case=name, clients=width, prompt=prompt, prompt_ids=batch.input_ids.size(1),
                                  limit=limit, monitored=monitored))
        if (cold["replies"][0]["text"], cold["tokens"]) != references[SHORT, 4]:
            raise AssertionError("First response mismatch")
        expected, comparisons = direct(engine, repeats)
        bursts = []
        for trial in range(1, repeats+1):
            for case in (CASES if trial % 2 else reversed(CASES)):
                row = burst(port, engine, case, trial, references[case[2], case[3]])
                bursts.append(row)
                print(case[0], trial, row["tokens"], round(row["seconds"], 3), flush=True)
        return dict(environment=info, first=cold, scenarios=scenarios, greedy_ids=expected,
                    direct=comparisons, bursts=bursts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("build/serving.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    result = run(args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
