from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from app.engine import Engine
from app.main import MODEL, app
from tests.test_decode_scheduler import model

URL = "/v1/completions"
CHAT = "/v1/chat/completions"
BODY = dict(model=MODEL, prompt="Hello", max_tokens=3, temperature=0)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True)
        return "user:" + messages[0]["content"]

    def __call__(self, prompt, add_special_tokens, return_tensors):
        assert add_special_tokens == (prompt == "Hello")
        ids = torch.tensor([[3, 4] if add_special_tokens else [1, 3, 4]])
        return SimpleNamespace(input_ids=ids, attention_mask=ids.ne(0))

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(65 + i) for i in ids)


@pytest.fixture
def client(monkeypatch, model):
    model.generation_config.eos_token_id = None
    engine = Engine(model, Tokenizer())
    monkeypatch.setattr(Engine, "load", lambda: engine)
    with TestClient(app) as http:
        yield http
    assert engine.scheduler.closed
    assert not engine.scheduler.pending and engine.scheduler.pool.available == 256


def test_metrics(client):
    initial = client.get("/metrics")
    assert initial.headers["cache-control"] == "no-store"
    assert initial.json()["latency_ms"]["p95"] is None
    reply = client.post(URL, json=BODY).json()
    with client.stream("POST", URL, json=dict(BODY, stream=True)) as response:
        assert b"[DONE]" in response.read()
    data = client.get("/metrics").json()
    assert data["outcomes"]["completed"] == 2
    assert data["ttft_ms"]["count"] == data["latency_ms"]["count"] == 2
    assert data["output_tokens"] >= reply["usage"]["completion_tokens"] + 1
    assert data["active_requests"] == data["queue_depth"] == 0
    assert data["kv_cache"] == dict(total_blocks=256, used_blocks=0,
                                    reserved_blocks=0, utilization=0)


def test_routes(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == MODEL
    reply = client.post(URL, json=BODY).json()
    assert reply["id"].startswith("cmpl-") and reply["object"] == "text_completion"
    assert reply["usage"] == dict(prompt_tokens=2, completion_tokens=3, total_tokens=5)
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "length" and choice["text"] != "Hello"
    legacy = client.post("/generate", json={k: v for k, v in BODY.items() if k != "model"})
    assert legacy.json() == {"text": choice["text"]}
    app.state.engine.scheduler.eos = set(range(32))
    response = client.post(CHAT, json=dict(model=MODEL, max_tokens=2,
                           messages=[dict(role="user", content="Hi")])).json()
    assert response["choices"][0]["message"]["role"] == "assistant"
    assert response["choices"][0]["finish_reason"] == "stop"
    assert response["usage"] == dict(prompt_tokens=3, completion_tokens=1, total_tokens=4)


@pytest.mark.parametrize("change", [
    dict(prompt="  "), dict(prompt=["hi"]), dict(max_tokens=True), dict(max_tokens=0),
    dict(max_tokens=7), dict(temperature=2.1), dict(top_p=0), dict(top_k=-1),
    dict(seed=-1), dict(stream="true"), dict(n=2), dict(stop="!"), dict(max_tokens="1"),
])
def test_invalid(client, change):
    response = client.post(URL, json=BODY | change)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_errors(client):
    assert client.post(URL, json=BODY | dict(model="other")).status_code == 404
    assert client.post("/generate", json={}).status_code == 422
    assert client.post(URL, content="{", headers={"content-type": "application/json"}).status_code == 400
    for messages in ([], [dict(role="tool", content="hi")], [dict(role="user", content=" ")]):
        assert client.post(CHAT, json=dict(model=MODEL, messages=messages)).status_code == 400


def test_concurrent_seeded(client):
    body = BODY | dict(seed=42, temperature=.8, top_k=8, top_p=.9)
    with ThreadPoolExecutor(4) as workers:
        replies = list(workers.map(lambda _: client.post(URL, json=body).json(), range(4)))
    assert len({r["id"] for r in replies}) == 4
    assert all(r["choices"] == replies[0]["choices"] for r in replies)


def test_forward_failure(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("private detail")

    with monkeypatch.context() as patch:
        patch.setattr("app.token_scheduler.mixed_logits", fail)
        response = client.post(URL, json=BODY)
        assert response.status_code == 500 and "private detail" not in response.text
    assert client.post(URL, json=BODY).status_code == 200


def test_unavailable(monkeypatch):
    def fail():
        raise RuntimeError("private detail")

    monkeypatch.setattr(Engine, "load", fail)
    with TestClient(app) as http:
        assert http.get("/health").status_code == 503
        assert http.get("/metrics").status_code == 503
        assert http.post(URL, json=BODY).status_code == 503


@pytest.mark.parametrize("path", [URL, CHAT])
@pytest.mark.parametrize("stop", [True, False])
def test_stream(client, path, stop):
    import json

    body = BODY.copy()
    if path == CHAT:
        body["messages"] = [dict(role="user", content=body.pop("prompt"))]
    if stop:
        app.state.engine.scheduler.eos = set(range(32))
    expected = client.post(path, json=body).json()["choices"][0]
    response = client.post(path, json=body | dict(stream=True))
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.split("\n\n")
    assert frames[-2:] == ["data: [DONE]", ""]
    chunks = [json.loads(f.removeprefix("data: ")) for f in frames[:-2]]
    assert len({(c["id"], c["created"], c["object"]) for c in chunks}) == 1
    choices = [c["choices"][0] for c in chunks]
    assert choices[-1]["finish_reason"] == ("stop" if stop else "length")
    assert all(c["finish_reason"] is None for c in choices[:-1])
    if path == CHAT:
        assert chunks[0]["object"] == "chat.completion.chunk"
        assert choices[0]["delta"]["role"] == "assistant" and choices[-1]["delta"] == {}
        assert "".join(c["delta"].get("content", "") for c in choices) == expected["message"]["content"]
    else:
        assert chunks[0]["object"] == "text_completion"
        assert "".join(c["text"] for c in choices) == expected["text"]


def test_stream_errors(client, monkeypatch):
    from threading import Event
    from app.main import events

    body = BODY | dict(stream=True)
    assert client.post(URL, json=body | dict(max_tokens=7)).status_code == 400
    with monkeypatch.context() as patch:
        started = Event()

        async def observe(*args):
            async for frame in events(*args):
                yield frame
                started.set()

        def fail(*args):
            assert started.wait(10)
            raise RuntimeError("private detail")

        patch.setattr("app.main.events", observe)
        patch.setattr("app.token_scheduler.batched_decode_logits", fail)
        response = client.post(URL, json=body)
        assert started.is_set()
        assert response.status_code == 200 and "inference_error" in response.text
        assert "private detail" not in response.text and response.text.endswith("data: [DONE]\n\n")
    assert client.post(URL, json=body).status_code == 200


def test_fragment(client, monkeypatch):
    tok = app.state.engine.tokenizer
    monkeypatch.setattr(tok, "decode", lambda ids, **kw: ["\ufffd", "\u732b", "\u732b!"][len(ids)-1])
    text = client.post(URL, json=BODY | dict(stream=True)).text
    assert "\\ufffd" not in text and "\\u732b" in text


def test_limits_and_shutdown(model):
    import asyncio
    from app.engine import Overloaded, SlowConsumer, Unavailable
    from app.schemas import CompletionRequest

    async def exercise():
        engine = Engine(model, Tokenizer(), waiting=2, buffer=1)
        engine.scheduler.eos = set()
        body = CompletionRequest(**BODY, stream=True)
        async with engine.serving():
            async with engine.submit("a", body) as slow, engine.submit("b", body) as fast:
                with pytest.raises(Overloaded):
                    await engine.generate("c", body)
                while isinstance(await fast.read(), str):
                    pass
                with pytest.raises(SlowConsumer):
                    await slow.read()
            async with engine.submit("cancelled", body):
                pass
            assert not engine.queue
            task = asyncio.create_task(engine.generate("shutdown", body))
            await asyncio.sleep(0)
        with pytest.raises(Unavailable):
            await task
        with pytest.raises(Unavailable):
            await engine.generate("closed", body)
        assert not engine.scheduler.pending and engine.scheduler.pool.available == 256

    asyncio.run(exercise())


@pytest.mark.parametrize("shutdown", [False, True])
def test_cancel_during_forward(model, shutdown):
    import asyncio
    from threading import Event
    from app.engine import Unavailable
    from app.schemas import CompletionRequest

    async def exercise():
        engine = Engine(model, Tokenizer())
        scheduler = engine.scheduler
        scheduler.eos = set()
        step = scheduler.step
        entered, release = Event(), Event()

        def hold():
            step()
            entered.set()
            assert release.wait(10)

        scheduler.step = hold
        async with engine.serving():
            task = asyncio.create_task(engine.generate("active", CompletionRequest(**BODY)))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                if not shutdown:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                assert scheduler.reserved == 1 and scheduler.pool.available == 255
            finally:
                release.set()
        if shutdown:
            with pytest.raises(Unavailable):
                await task
        assert scheduler.closed and not scheduler.pending
        assert scheduler.reserved == 0 and scheduler.pool.available == 256

    asyncio.run(exercise())
