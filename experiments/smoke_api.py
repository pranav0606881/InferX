"""Run a real local HTTP server and compare its internal IDs to dense KV inference."""
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from urllib.error import HTTPError
from time import monotonic, sleep
from urllib.request import Request, urlopen

import uvicorn

from app.generation import stop_ids
from app.main import MODEL, app
from app.transformer import generate_ids


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 180
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("Startup failed")
                sleep(.05)
            with urlopen(base + "/health", timeout=10) as response:
                print(json.load(response))
            engine = app.state.engine

            def snapshot():
                with urlopen(base + "/metrics", timeout=5) as response:
                    data = json.load(response)
                    print(data)
                    return data

            assert snapshot()["output_tokens"] == 0
            model = engine.scheduler.pool.model
            tok = engine.tokenizer
            seen = {}
            scheduler = engine.scheduler
            step = scheduler.step

            def record():
                for key, token in step():
                    seen.setdefault(key, []).append(token)

            scheduler.step = record
            messages = [{"role": "user", "content": "What is 2 + 2?"}]
            jobs = [("/v1/completions", dict(prompt="The capital of France is")),
                    ("/v1/chat/completions", dict(messages=messages))]

            def request(job, **options):
                path, fields = job
                data = dict(model=MODEL, temperature=0, max_tokens=4, **fields)
                data.update(options)
                return Request(base + path, json.dumps(data).encode(),
                               {"Content-Type": "application/json"})

            def send(job):
                with urlopen(request(job), timeout=120) as response:
                    return json.load(response)

            with ThreadPoolExecutor(2) as clients:
                replies = list(clients.map(send, jobs))

            def stream(job):
                start = monotonic()
                chunks = []
                with urlopen(request(job, stream=True), timeout=120) as response:
                    assert response.headers.get_content_type() == "text/event-stream"
                    for line in response:
                        if line.strip() == b"data: [DONE]":
                            break
                        if line.strip():
                            assert line.startswith(b"data: ")
                            chunks.append(json.loads(line[6:]))
                            if len(chunks) == 1:
                                first = monotonic() - start
                    else:
                        raise AssertionError("Missing DONE")
                key = chunks[0]["id"]
                assert all(c["id"] == key for c in chunks)
                choices = [c["choices"][0] for c in chunks]
                text = "".join(c.get("text", c.get("delta", {}).get("content", ""))
                               for c in choices)
                print(key, "first frame / total ms", round(first*1000), round((monotonic()-start)*1000))
                return seen[key], text, choices[-1]["finish_reason"]

            with ThreadPoolExecutor(2) as clients:
                streams = list(clients.map(stream, jobs))
            for (_, fields), reply, streamed in zip(jobs, replies, streams):
                chat = "messages" in fields
                batch = (tok.apply_chat_template(messages, add_generation_prompt=True,
                         tokenize=True, return_dict=True, return_tensors="pt")
                         if chat else tok(fields["prompt"], return_tensors="pt"))
                ids = generate_ids(model, batch.input_ids, batch.attention_mask, 4,
                                   stop_ids(model), use_cache=True)
                choice = reply["choices"][0]
                text = choice["message"]["content"] if chat else choice["text"]
                assert streamed == (ids, text, choice["finish_reason"])
                assert ids == seen[reply["id"]]
                assert text == tok.decode(ids, skip_special_tokens=True)
                assert reply["usage"]["prompt_tokens"] == batch.input_ids.size(1)
                assert reply["usage"]["completion_tokens"] == len(ids)
                print(reply["object"], ids, repr(text), reply["usage"])
            assert snapshot()["latency_ms"]["count"] == 4
            # Pause the second forward so disconnect and overload are deterministic.
            gate, entered, cancelled = Event(), Event(), Event()
            cancel = scheduler.cancel
            engine.waiting = 1

            def blocked():
                if scheduler.active:
                    entered.set()
                    assert gate.wait(30)
                record()

            def observe(key):
                cancel(key)
                cancelled.set()

            scheduler.step = blocked
            scheduler.cancel = observe
            with ThreadPoolExecutor(1) as client:
                try:
                    with urlopen(request(jobs[0], stream=True, max_tokens=64), timeout=120) as response:
                        first = json.loads(response.readline()[6:])
                        assert entered.wait(10) and scheduler.reserved > 0
                        pending = client.submit(send, jobs[1])
                        deadline = monotonic() + 10
                        while not engine.queue:
                            assert monotonic() < deadline
                            sleep(.01)
                        try:
                            stream(jobs[0])
                        except HTTPError as exc:
                            assert exc.code == 503 and exc.headers["Retry-After"] == "1"
                            assert json.load(exc)["error"]["code"] == "overloaded"
                        else:
                            raise AssertionError("Expected overload")
                        busy = snapshot()
                        assert busy["queue_depth"] == busy["active_requests"] == 1
                        assert busy["kv_cache"]["used_blocks"] > 0
                finally:
                    gate.set()
                assert cancelled.wait(30)
                assert pending.result(timeout=120)["choices"] == replies[1]["choices"]
            assert len(seen[first["id"]]) < 64
            assert not engine.queue and scheduler.reserved == 0
            assert scheduler.pool.available == 256 and not scheduler.pending
            final = snapshot()
            assert final["outcomes"]["completed"] == 5
            assert final["outcomes"]["cancelled"] == final["outcomes"]["overloaded"] == 1
            assert final["output_tokens"] == sum(map(len, seen.values()))
            assert final["kv_cache"]["used_blocks"] == final["active_requests"] == 0
            print("503, disconnect after", len(seen[first["id"]]), "generated IDs, queued chat OK, 256 free")
        finally:
            server.should_exit = True
            thread.join(30)
            assert not thread.is_alive()


if __name__ == "__main__":
    main()
