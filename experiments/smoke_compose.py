"""Check a running deployment after a one-request load test."""
import json
from urllib.request import Request, urlopen

API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:3000"


def read(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def main():
    model = read(API + "/health")["model"]
    with urlopen(WEB, timeout=15) as page:
        assert b"InferX" in page.read()
    results = read(WEB + "/api/load-test")
    assert results["completed"] == results["total"] == 1
    assert results["rows"][0]["tokens"] > 0
    before = read(API + "/metrics")["output_tokens"]
    body = dict(model=model, prompt="Hello", stream=True, temperature=0, max_tokens=4)
    request = Request(API + "/v1/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as stream:
        assert stream.headers.get_content_type() == "text/event-stream"
        events = [line[5:].strip() for line in stream if line.startswith(b"data:")]
    assert len(events) >= 2 and events[-1] == b"[DONE]"
    assert json.loads(events[-2])["choices"][0]["finish_reason"] in ("length", "stop")
    assert read(WEB + "/api/metrics")["output_tokens"] > before
    print("Dashboard, load results, streaming and metrics passed")


if __name__ == "__main__":
    main()
