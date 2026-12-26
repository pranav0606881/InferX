"""Run a real local HTTP server and compare its internal IDs to dense KV inference."""
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from threading import Thread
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
            model = engine.scheduler.pool.model
            tok = engine.tokenizer
            seen = {}
            original = engine.generate

            async def record(key, body):
                result = await original(key, body)
                seen[key] = result.ids
                return result

            engine.generate = record
            messages = [{"role": "user", "content": "What is 2 + 2?"}]
            jobs = [("/v1/completions", dict(prompt="The capital of France is")),
                    ("/v1/chat/completions", dict(messages=messages))]

            def send(job):
                path, fields = job
                data = dict(model=MODEL, temperature=0, max_tokens=4, **fields)
                req = Request(base + path, json.dumps(data).encode(),
                              {"Content-Type": "application/json"})
                with urlopen(req, timeout=120) as response:
                    return json.load(response)

            with ThreadPoolExecutor(2) as clients:
                replies = list(clients.map(send, jobs))
            for (_, fields), reply in zip(jobs, replies):
                chat = "messages" in fields
                batch = (tok.apply_chat_template(messages, add_generation_prompt=True,
                         tokenize=True, return_dict=True, return_tensors="pt")
                         if chat else tok(fields["prompt"], return_tensors="pt"))
                ids = generate_ids(model, batch.input_ids, batch.attention_mask, 4,
                                   stop_ids(model), use_cache=True)
                choice = reply["choices"][0]
                text = choice["message"]["content"] if chat else choice["text"]
                assert ids == seen[reply["id"]]
                assert text == tok.decode(ids, skip_special_tokens=True)
                assert reply["usage"]["prompt_tokens"] == batch.input_ids.size(1)
                assert reply["usage"]["completion_tokens"] == len(ids)
                print(reply["object"], ids, repr(text), reply["usage"])
            assert engine.scheduler.pool.available == 256 and not engine.scheduler.pending
        finally:
            server.should_exit = True
            thread.join(30)
            assert not thread.is_alive()


if __name__ == "__main__":
    main()
