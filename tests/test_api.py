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
        return str(ids)


@pytest.fixture
def client(monkeypatch, model):
    model.generation_config.eos_token_id = None
    engine = Engine(model, Tokenizer())
    monkeypatch.setattr(Engine, "load", lambda: engine)
    with TestClient(app) as http:
        yield http
    assert engine.scheduler.closed
    assert not engine.scheduler.pending and engine.scheduler.pool.available == 256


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
    dict(seed=-1), dict(stream=True), dict(n=2), dict(stop="!"), dict(max_tokens="1"),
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
        assert http.post(URL, json=BODY).status_code == 503
