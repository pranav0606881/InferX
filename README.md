# InferX

[![InferX CI](https://github.com/pranav0606881/InferX/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pranav0606881/InferX/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)](requirements.txt)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED)](compose.yaml)

**A CPU inference engine for Qwen2.5-0.5B-Instruct.** InferX loads pretrained weights through Hugging Face and implements the decoder forward pass, KV cache management and request scheduling in PyTorch. A FastAPI service streams generated text while a Next.js dashboard shows what happens inside the engine.

[Run locally](#run-locally) · [Explore the engine](app/README.md) · [Benchmark report](docs/benchmarks/phase20.md) · [Debugging case study](docs/troubleshooting.md) · [Implementation guide](docs/walkthrough.md)

![InferX dashboard showing throughput, request latency, queue depth and KV cache usage](docs/dashboard.png)

*Dashboard preview using simulated traffic from the [browser test](dashboard/tests/browser.mjs). The measurements below come from local CPU inference.*

## What happens when traffic doubles?

Going from **two to four clients** barely changed throughput, but P95 completion time nearly doubled. The engine has two active slots. Additional requests can wait in the queue while those slots are busy.

| Concurrent clients | Completed | Output tokens/s | P95 completion |
|---:|---:|---:|---:|
| 1 | 3/3 | 6.13 | 700 ms |
| 2 | 6/6 | 8.65 | 954 ms |
| 4 | 12/12 | 8.68 | 1,896 ms |
| 8 | 24/24 | 8.03 | 4,176 ms |
| 12 | 30/36 | 7.79 | 5,547 ms |

Intel Core Ultra 7 155H · CPU FP32 · four PyTorch threads · three bursts per row · five input tokens and four output tokens per request. Six overload responses are excluded from completion latency. These short bursts illustrate queueing behavior. Sustained capacity and production tail latency remain unmeasured.

Two separate experiments help explain the design.

- **Caching.** Dense KV caching reduced median generation time from 1,083.5 ms to 697.3 ms for eight output tokens (**1.55×**). Paged caching took 1,167.2 ms. It costs time on this short workload but lets requests allocate and return memory in blocks.
- **Batching.** Two scheduler slots processed a fixed four-job workload in 2,079.4 ms versus 2,507.1 ms with one slot (**1.21×** speedup).

[Raw trials](docs/benchmarks/phase20.json) · [Reproduce the measurements](experiments/README.md) · [Report generation tests](tests/test_benchmark_serving.py)

## Inside a request

```mermaid
flowchart LR
    Client -->|HTTP| API[FastAPI]
    API --> Queue[Bounded queue]
    Queue --> Scheduler[Token scheduler]
    Scheduler --> Decoder[Qwen decoder]
    Decoder <--> Cache[Paged KV cache]
    Decoder -->|Token events| API
    API -->|SSE| Client
    Dashboard[Next.js] -->|GET /metrics| API
    Load[Load client] -->|Chat requests| API
    Load --> Snapshot[JSON snapshot]
    Snapshot --> Dashboard
```

1. [FastAPI](app/main.py) validates a text or chat request and hands it to the [engine](app/engine.py). One worker owns the model, queue and metrics.
2. The [scheduler](app/token_scheduler.py) splits long prompts into chunks so active streams can keep decoding. Each forward pass has a budget of 64 new token positions.
3. The [decoder](app/transformer.py) reads and writes attention state in a [paged cache](app/paged_cache.py). The engine releases blocks as requests finish or disconnect.
4. The client receives JSON or server-sent events. The [dashboard](dashboard/README.md) tracks first-token latency, completion percentiles, cache use and request outcomes.

## Run locally

Use PowerShell from the repository root with Docker Desktop running Linux containers and Compose v2. The first build downloads dependencies. Inference runs offline using an existing Hugging Face model cache.

<details>
<summary>First run without a model cache</summary>

With Python 3.13 installed, download the model files once. This uses the default Hugging Face cache outside the repository.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install huggingface_hub
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json','*.safetensors','merges.txt'])"
```

</details>

```powershell
$env:INFERX_MODEL_CACHE = "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
Get-Content "$env:INFERX_MODEL_CACHE/refs/main"
docker compose up --build -d --wait --wait-timeout 210
Invoke-RestMethod http://127.0.0.1:8000/health
```

Open the [dashboard](http://127.0.0.1:3000) and send a streaming request. The final event should contain `[DONE]`.

```powershell
$body = @{
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt = "The capital of France is"
    max_tokens = 8
    temperature = 0
    stream = $true
} | ConvertTo-Json -Compress
$body | curl.exe -N -H "Content-Type: application/json" --data-binary "@-" http://127.0.0.1:8000/v1/completions
```

To populate **LLM Responses**, run [load_test.py](load_test.py) with Python 3.13. Each run replaces the previous local snapshot in `build/load_test.json`.

```powershell
py -3.13 load_test.py --requests 4 --workers 2 --max-tokens 64
docker compose down
```

[Native Windows setup](docs/engineering-log.md#phase-19--nextjs-monitoring-dashboard) · [API reference](app/README.md#http-interface) · [Troubleshooting](docs/troubleshooting.md)

## Verification and scope

| Environment | Evidence |
|---|---|
| Windows, real cached Qwen | [158 Python tests, three dashboard tests, production build and live Edge check](docs/walkthrough.md#30-phase-21-local-deployment-and-continuous-integration) |
| Linux, disposable model | [152 tests passed, six Windows-specific tests skipped, both images built and integration passed](https://github.com/pranav0606881/InferX/actions/runs/52065283433) |

The [CI workflow](.github/workflows/ci.yml) uses a tiny randomly initialized Qwen model to test the service without trained weights. The [debugging case study](docs/troubleshooting.md) shows how a successful image build still led to an unhealthy API and what changed in CI.

**Deployment boundary.** This single-host project exposes a subset of the OpenAI completions API. Both ports bind to loopback. The service has no authentication, and local dashboard users can read load-test prompts and answers. Keep it private.

[Testing guide](tests/README.md) · [C++ experiments](cpp/README.md) · [Engineering log](docs/engineering-log.md) · [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
