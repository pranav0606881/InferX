# InferX

## Phase 21 — Local deployment and continuous integration

[Deployment walkthrough](docs/walkthrough.md#30-phase-21-local-deployment-and-continuous-integration) · [Compose](compose.yaml) · [CI](.github/workflows/ci.yml)

Use Docker Desktop with Linux containers and Compose v2. From the repository root in PowerShell, point to the **repository cache** containing `refs` and `snapshots`. The first image build needs network access. Inference uses cached Qwen offline.

```powershell
$env:INFERX_MODEL_CACHE = "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
Get-Content "$env:INFERX_MODEL_CACHE/refs/main"
docker compose config --quiet
docker compose up --build -d --wait --wait-timeout 210
Invoke-RestMethod http://127.0.0.1:8000/health
Start-Process http://127.0.0.1:3000
```

To refresh **LLM Responses**, run the following in the same shell. This replaces the previous local load-test snapshot. Save it first if needed.

```powershell
.\.venv\Scripts\python.exe load_test.py --requests 1 --workers 1 --max-tokens 4
.\.venv\Scripts\python.exe -m experiments.smoke_compose
docker compose down
```

Both published ports bind to IPv4 loopback. Keep this unauthenticated demo local. Windows verification passed 158 Python tests, three dashboard unit tests, the production Next.js build and a real offline Qwen browser check. Docker was unavailable on the Windows host. [Actions](https://github.com/pranav0606881/InferX/actions) builds both images and exercises a tiny untrained model.

[Verified Linux run](https://github.com/pranav0606881/InferX/actions/runs/52064951427) · Both images built, 152 Python tests passed and six optional native tests skipped. Both containers became healthy. One chat request succeeded and the dashboard, load results, streaming and metrics checks passed.

## Phase 20 — Inference performance benchmarks

[Measured report](docs/benchmarks/phase20.md) · [Raw trials](docs/benchmarks/phase20.json) · [Walkthrough](docs/walkthrough.md#29-phase-20-inference-performance-benchmarks) · [Runner](experiments/benchmark_serving.py) · [Tests](tests/test_benchmark_serving.py)

**Two concurrent clients gave nearly the same throughput as four, with much lower tail latency.** On the Core Ultra 7 155H, offline Qwen2.5-0.5B-Instruct CPU FP32, four PyTorch threads, five prompt IDs and four generated IDs per stream, three synchronized bursts at each width gave the following results.

| Clients per burst | Completed / attempted | Output IDs/s | Client P95 to DONE |
|---:|---:|---:|---:|
| 1 | 3 / 3 | 6.13 | 700 ms |
| 2 | 6 / 6 | 8.65 | 954 ms |
| 4 | 12 / 12 | 8.68 | 1,896 ms |
| 8 | 24 / 24 | 8.03 | 4,176 ms |
| 12 | 30 / 36 | 7.79 | 5,547 ms |

Across all eight workloads, 93 streams completed and six returned overload. Every burst released its cache blocks. The direct eight-ID comparison measured 1.55× dense KV speedup and 0.93× paged speedup relative to uncached generation. The mixed-length four-job comparison measured 1.21× throughput with two scheduler slots versus one. These small samples describe local bursts. They cannot establish sustained capacity or production P99.

Run from the repository root with dependencies installed and Qwen cached. The benchmark starts and closes its own server. Run it separately from the test suite.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
$env:INFERX_PRECISION="fp32"
$py = ".\.venv\Scripts\python.exe"
& $py -m experiments.benchmark_serving --repeats 3 --output build/serving.json
& $py -m experiments.report_serving build/serving.json
```

This writes local JSON and Markdown under build. The [report generator](experiments/report_serving.py) also works on saved JSON without model weights. 158 Python tests and three dashboard unit tests passed. **Why separate overloads?** A fast rejection delivers no answer. Mixing it into completion latency rewards dropping work.

## Phase 19 — Next.js monitoring dashboard

[Walkthrough and tests](docs/walkthrough.md#28-phase-19-nextjs-monitoring-dashboard) · [Dashboard](dashboard/app/page.jsx) · [Metrics proxy](dashboard/app/api/metrics/route.js) · [Live check](experiments/smoke_dashboard.py)

Watch output rate, queue depth, active jobs, P50/P95/P99 completion and first-token times, KV cache usage and request outcomes. Pause the display or switch between one and five minutes of browser history. A stale warning preserves the last reading during outages.

![InferX dashboard with simulated test traffic](docs/dashboard.png)

*Simulated browser test data. The live offline Qwen check recorded four tokens, 430.30 ms to first token and 885.05 ms to completion. One request cannot establish tail performance.*

From the repository root with the Python environment and cached model ready, start one API worker in PowerShell.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal use Node.js (tested on 22.20.0) and npm.

```powershell
Set-Location dashboard
npm.cmd ci
npm.cmd run build
npm.cmd start
```

Open [the dashboard](http://127.0.0.1:3000) and [submit a request](docs/walkthrough.md#follow-one-request-through-the-code). For development use `npm.cmd run dev` instead of building and starting. To change the upstream, set `$env:INFERX_API_URL="http://127.0.0.1:8000"` to the desired API origin before starting Next.js. Keep both services local.

149 Python tests, three dashboard unit tests, the production build and Edge browser checks passed. **Why a proxy?** The page can read validated snapshots from its own origin without enabling cross-origin access on FastAPI. Each open tab adds about one upstream request per second.

**Phase 18 — Live inference metrics.** [Walkthrough](docs/walkthrough.md#27-phase-18-live-inference-metrics) · [Collector](app/metrics.py) · [Engine](app/engine.py) · [HTTP check](experiments/smoke_api.py)

Poll `GET /metrics` once a second from the Phase 19 dashboard server. One JSON snapshot reports waiting and active jobs, first-token and completion times, output IDs per second, outcomes and KV block use. Empty percentiles are null. Counters reset with the engine. Use one worker for a consistent view.

149 tests passed. Offline CPU FP32 HTTP verification recorded five completed jobs, one cancellation, one overload and 22 output IDs. All 256 blocks were free afterward. Median completion was 63.50 s in this unusually slow run with overlapping tests. Treat this as a correctness check. **Why count cancelled tokens?** They consumed compute even when the client left.

With dependencies installed and Qwen cached, run in PowerShell.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal run `Invoke-RestMethod http://127.0.0.1:8000/metrics | ConvertTo-Json -Depth 4`. The [walkthrough](docs/walkthrough.md#27-phase-18-live-inference-metrics) includes a request, verification commands and measured results.

**Phase 17 — Intel GPU and NPU feasibility.** [Walkthrough and results](docs/walkthrough.md#26-phase-17-intel-gpu-and-npu-feasibility) · [Backend](app/intel.py) · [Benchmark](experiments/benchmark_intel.py) · [Tests](tests/test_intel.py)

Intel Arc and AI Boost both ran the full offline Qwen2.5-0.5B-Instruct forward pass. OpenVINO reported GPU.0 and NPU.0 respectively. All four modes generated the same eight IDs. Each Intel device agreed with CPU FP32 on 22 of 23 teacher-forced predictions.

Median warm time for eight IDs was 0.586 s on NPU, 0.751 s on GPU, 1.469 s on CPU FP32 and 119.189 s on CPU INT8. This experiment recomputes a fixed 16-token window. Compilation alone took 19.25 s on the repeat NPU run and 15.93 s on GPU. Allow several minutes for the INT8 benchmark. See the walkthrough for memory, startup variation and quality.

Use the opt-in CLI for short greedy prompts. The API and existing generation commands stay on CPU. After installing project requirements and caching Qwen, run in PowerShell.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install openvino==2026.5.1
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $py -m experiments.benchmark_intel probe
& $py -m experiments.benchmark_intel export
& $py -m experiments.benchmark_intel GPU --once --prompt "The capital of France is" --tokens 8
foreach ($mode in "fp32","int8","GPU","NPU") {
    & $py -m experiments.benchmark_intel $mode
}
```

**Interview question — Why keep CPU serving?** The static graph recomputes 16 positions per step, requires compilation and has no KV reuse. The server needs variable histories, continuous batching and cancellation. This feasibility test measures one short request at a time.

**Phase 16 — CPU weight-only INT8.** [Math and measurements](docs/walkthrough.md#25-phase-16-weight-only-int8) · [Implementation](app/quantization.py) · [Benchmark](experiments/benchmark_quantization.py)

FP32 stays the default. On cached Qwen, quantizing 168 decoder projections reduced logical model storage from 1,884.59 to 862.00 MiB. Eight greedy IDs matched, but median latency rose from 1.23 to 4.00 seconds. Use INT8 for lower steady-state memory when slower generation is acceptable. Startup still loads FP32. Tested with PyTorch 2.15.0+cpu using a private CPU operator.

After installing the requirements and caching Qwen, run from PowerShell.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m app.run_generation --precision int8 --paged --max-new-tokens 8
.\.venv\Scripts\python.exe -m experiments.benchmark_quantization fp32
.\.venv\Scripts\python.exe -m experiments.benchmark_quantization int8
$env:INFERX_PRECISION = "int8"
.\.venv\Scripts\python.exe -m experiments.smoke_api
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use the same requests below. Stop with Ctrl+C and set `$env:INFERX_PRECISION = "fp32"` before restarting to restore default serving. The generation CLI takes its own flag.

**Phase 15 — Streaming, cancellation and backpressure.** [Walkthrough](docs/walkthrough.md#24-phase-15-streaming-and-cancellation) · [Routes](app/main.py) · [Engine](app/engine.py) · [Tests](tests/test_api.py) · [HTTP verification](experiments/smoke_api.py)

One FastAPI process loads Qwen2.5-0.5B-Instruct once on CPU FP32. Both OpenAI-style completion routes support JSON or server-sent events (SSE). The scheduler runs up to two sequences and the engine holds eight waiting jobs. Keep it on localhost. There is no authentication or raw request size limit.

### Run Phase 15 on Windows

Install dependencies with ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt` before going offline. With the weights already cached, run these commands from the repository root.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window try the following.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
$model = (Invoke-RestMethod "$base/v1/models").data[0].id
$body = @{model=$model; prompt="The capital of France is"; temperature=0; max_tokens=4}
$reply = Invoke-RestMethod "$base/v1/completions" -Method Post -ContentType application/json -Body ($body | ConvertTo-Json)
$reply.choices[0].text
$reply.usage
$chat = @{model=$model; messages=@(@{role="user"; content="What is 2 + 2?"}); temperature=0; max_tokens=4}
(Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType application/json -Body ($chat | ConvertTo-Json -Depth 5)).choices[0].message.content

# Stream both replies. Pass JSON through stdin to preserve quotes on Windows.
$body.stream = $true
$chat.stream = $true
$body | ConvertTo-Json -Compress | curl.exe -sS -N -H "Content-Type: application/json" --data-binary "@-" "$base/v1/completions"
$chat | ConvertTo-Json -Depth 5 -Compress | curl.exe -sS -N -H "Content-Type: application/json" --data-binary "@-" "$base/v1/chat/completions"
```

Read `choices[0].text` for text or `choices[0].delta.content` for chat. Check for an error before reading choices. A successful stream ends with a finish reason and `[DONE]`. To try cancellation, raise `$body.max_tokens` to 128 and press Ctrl+C in the client during generation.

**Why bound both queues?** A full waiting queue returns HTTP 503 with Retry-After. A stalled client can also fill its own eight-item output queue. The engine aborts that job and reports `slow_consumer` if the connection is still writable. Other sequences can continue. Disconnects release queued work immediately and active KV memory at a safe scheduler boundary.

**Phase 15 verification.** Concurrent offline SSE text and chat matched JSON and dense cached inference on eight IDs. A forced overload returned 503. Closing a live stream left the queued chat intact and all 256 blocks free after completion. See the walkthrough for measurements and limits.

Stop with Ctrl+C. In the first shell run ` .\.venv\Scripts\python.exe -m experiments.smoke_api` for an isolated HTTP parity check and ` .\.venv\Scripts\python.exe -m pytest -q` for the suite. See Phase 13 below for the optional DLL setup.

**Interview question — Why share one scheduler?** A single owner can pack multiple clients into one forward and prevent simultaneous writes to the same KV allocator. A separate Uvicorn worker would load another copy of the weights.

**[Phase 14 baseline](docs/walkthrough.md#23-phase-14-http-serving).** 127 tests passed with the native DLL available. Two concurrent offline HTTP calls matched dense cached generation on all eight output IDs. The five-token France prompt returned `" Paris. It is"`. The 37-token formatted chat returned `"2 + 2"` at the four-token limit. All 256 cache blocks were free afterward.

**Phase 13 complete.** [Profiling, math and results](docs/walkthrough.md#22-phase-13-python-and-c-integration) · [Python binding](app/rmsnorm.py) · [C++ kernel](cpp/rms.cpp) · [Tests](tests/test_native_rms.py)

Native RMSNorm reduced the isolated single-row median from 92.74 to 28.15 µs. The matched Phase 12.5 workload took 2338.92 ms with PyTorch and 2342.34 ms with C++. All eleven output IDs matched. PyTorch remains the default. Use the native_rms() context manager around inference to opt in.

### Reproduce Phase 13 on Windows x64

Use the project virtual environment and locally cached Qwen weights. Extract [LLVM-MinGW 20240619 x86_64 UCRT](https://github.com/mstorsjo/llvm-mingw/releases/tag/20240619) under build. The build script also accepts -Compiler with a full clang++.exe path. Only load trusted local builds.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:Path = "$PWD\build\llvm-mingw-20240619-ucrt-x86_64\bin;$env:Path"
.\cpp\build_rms.ps1
.\.venv\Scripts\python.exe -m pytest -q
foreach ($name in "test_block_allocator","test_thread_pool") {
    clang++.exe -std=c++17 "tests/$name.cpp" -o "build/$name.exe"
    if ($LASTEXITCODE) { throw "Compile failed" }
    & "./build/$name.exe"
    if ($LASTEXITCODE) { throw "Check failed" }
}
.\.venv\Scripts\python.exe -m experiments.benchmark_native
.\.venv\Scripts\python.exe -c "import pstats; pstats.Stats('build/phase13.prof').strip_dirs().sort_stats('cumtime').print_stats(30)"
```

Verified 109 Python tests with the DLL present and both standalone C++ checks. Six native tests skip without the DLL. The benchmark writes a separate reference profile after timing.

**Phase 12.5 complete.** [TokenScheduler](app/token_scheduler.py) splits prompts into chunks and packs them with ongoing decode work under a per-round query budget. Use this scheduler explicitly for mixed work. The Phase 11 and 12 paths remain available. [Worked example and measurements](docs/walkthrough.md#21-phase-125-mixed-batching) · [Tests](tests/test_token_scheduler.py)

On the local Qwen late-arrival test, a chunk cap of 32 and budget of 33 reduced the longest streaming gap from 1,554 to 608 ms. The arriving prompt waited 1,708 ms for its first token, up from 1,070 ms.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m experiments.benchmark_mixed
```

**Phase 12 complete.** The [scheduler](app/decode_scheduler.py) batches returning rows in one [forward](app/transformer.py) with individual positions and masked KV histories. Prefill stays separate. On the local Qwen burst, Phase 12 reached 7.65 tokens/s versus 6.68 for Phase 11 with four threads. Default settings reversed the result (1.06 versus 2.63). [Trace, measurements and limitations](docs/walkthrough.md#20-phase-12-continuous-batching) · [Tests](tests/test_decode_scheduler.py)

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m experiments.benchmark_scheduler
```

**Phase 11 complete.** Run `.\.venv\Scripts\python.exe -m experiments.benchmark_scheduler` from the project root. The [decode scheduler](app/decode_scheduler.py) admits requests in FIFO order, budgets KV blocks and advances each active sequence once per round. [Walkthrough](docs/walkthrough.md#19-phase-11-request-scheduling) · [Tests](tests/test_decode_scheduler.py)

**Phase 10 complete.** Run `.\.venv\Scripts\python.exe -m app.run_generation --prefix --block-size 2` to prime a pool and reuse four of five prompt tokens. Dense caching remains the default. See the [shared pool](app/prefix_cache.py), [prefill benchmark](experiments/benchmark_prefix.py) and [walkthrough](docs/walkthrough.md#18-phase-10-shared-prefix-caching).

**Phase 9 complete.** Run `.\.venv\Scripts\python.exe -m app.run_generation --paged --blocks 64 --block-size 16` for paged KV storage. Phase 8 remains the default. See the [walkthrough](docs/walkthrough.md#17-phase-9-paged-kv-cache), [PyTorch pool](app/paged_cache.py) and [standalone C++ allocator](cpp/block_allocator.h).

**Phase 8 complete.** The offline CLI caches keys and values across decode steps. Add `--no-cache` for the baseline. Python callers opt in with `use_cache=True`. All 60 tests passed. Median decode time fell from 366.27 to 143.26 ms per token on the five-token CPU example. [Cache walkthrough and verification](docs/walkthrough.md#16-phase-8-kv-cache)

**Phase 7 complete.** Offline generation supports temperature, top-k, top-p and seeded multinomial draws. Greedy remains the default. [Sampling walkthrough](docs/walkthrough.md#15-phase-7-sampling) · [Implementation](app/sampling.py)

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m app.run_generation --temperature 0.8 --top-k 40 --top-p 0.9 --seed 7 --max-new-tokens 12
```

InferX is a learning project for building an LLM inference server with pretrained Qwen weights. The original planning conversations called it **TinyServe**. The engineering question is how to serve several users efficiently when model compute and memory are shared.

**Phase 6 complete.** [Generate text offline](app/run_generation.py) with the [single-prompt wrapper](app/generation.py). All 39 Python tests passed and four greedy IDs matched Qwen. [Trace two passes and reproduce the benchmark](docs/walkthrough.md#14-phase-6-uncached-generation).

For `The capital of France is`, the [CPU benchmark](experiments/benchmark_generation.py) generated eight tokens in a median 1,728.91 ms across five warm runs. Median time to first token was 156.85 ms and subsequent tokens averaged 220.37 ms apart in the median run (4.54 tokens/s). Timing starts after tokenization.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m app.run_generation
.\.venv\Scripts\python.exe -m experiments.benchmark_generation
```

**Phase 5 complete.** [InferX's decoder](app/transformer.py) runs all 24 layers with Qwen's pretrained weights. [Run the offline comparison](docs/walkthrough.md#13-phase-55-through-59) for logits and uncached greedy decoding.

**Phase 5.4 complete — Query, key and value projections.** [InferX QKV](app/qkv.py) uses layer 0's trained weights and biases. All three projections and head layouts matched Qwen within FP32 tolerance on a single prompt and a padded batch. [Math, measurements and commands](docs/walkthrough.md#12-phase-54-qkv-projections)

**Phase 5.3 — RMSNorm.** [InferX RMSNorm](app/rmsnorm.py) matched Qwen's first input normalization on a single prompt and a padded batch. Maximum absolute error was zero on CPU in FP32. [Dry run and verification](docs/walkthrough.md#11-phase-53-rmsnorm)

**Phase 5.2 complete.** The [inspector](app/model_inspector.py) decodes Qwen token IDs, batches two prompts and verifies every embedding against the learned weights. [Follow the CPU run](docs/walkthrough.md#10-phase-52-tokenization-and-tensors) or [review the architecture](docs/walkthrough.md#9-phase-51-inspecting-qwen).

**Phase 4 complete.** The bounded [RequestQueue](cpp/request_queue.h) and [ThreadPool](cpp/thread_pool.h) support concurrent submission, sleeping workers and graceful shutdown. [Results and commands](#phase-4-progress) · [Worker pool walkthrough](docs/walkthrough.md#8-phase-4-worker-pool)

**What works end to end today?** Offline and HTTP generation return the continuation. Legacy `POST /generate` accepts a prompt and sampling options and returns `{"text":"..."}`.

## How to use this guide

**[Open the detailed code walkthrough](docs/walkthrough.md)** alongside the source in VS Code. Use Ctrl+G to jump to a line. Phase 5 notes are in English.

| If you want to understand… | Start here |
|---|---|
| Which file runs first and where Qwen fits | [Day 1 to Day 3](docs/walkthrough.md#1-entry-points) |
| How one request moves through the queue and thread pool | [Python baseline](docs/walkthrough.md#2-python-baseline) |
| Why we ran the same computation in Python and C++ | [CPU work and the GIL](docs/walkthrough.md#3-python-cpu-work) |
| How the 159-line C++ benchmark runs | [OpenMP walkthrough](docs/walkthrough.md#4-cpp-and-openmp) |
| How to defend the numbers and debug failures | [Results and interview practice](docs/walkthrough.md#5-results-and-interview-practice) |
| Why two workers can lose an update or compete for the last request | [Race conditions and synchronization](docs/walkthrough.md#6-race-conditions-and-synchronization) |

Use the [implementation notes](#implementation-notes) to understand the code, the [experiment log](#phase-4-experiment-log) to reproduce results, and the [roadmap](#milestone-roadmap) to choose the next task. Progress follows working milestones without a fixed deadline.

## Implementation notes

### Phase 1 — Represent and queue requests

[Request](app/request.py) pairs a prompt with a request ID. Two users can send identical prompts, so the ID lets us distinguish their work. [RequestQueue](app/scheduler.py) appends to a deque and removes from the left. Both operations take O(1) time. Removing the first element of a Python list would shift the remaining elements.

FIFO gives us a simple ordering rule. A long request can delay shorter requests behind it. Also, the current empty check followed by removal is a compound operation. Two consumers could both observe a nonempty queue before one removes the last item. Only one thread drains this queue in the baseline.

**Interview question — Does FIFO guarantee completion order?** It controls dispatch order. With two workers, the second request may finish first.

### Phase 2 — Validate inputs and understand tokenization

[Schemas](app/schemas.py) validate the public request before expensive work begins. [FastAPI](app/main.py) forwards validated requests to the [engine](app/engine.py).

| Field | Accepted input | Default |
|---|---|---|
| prompt | Nonblank string up to 32,768 characters | Required |
| max_tokens | Integer from 1 through 2,048 subject to the combined context limit | 100 |
| temperature | 0 through 2 inclusive | 0.7 |

The [learning tokenizer](app/tokenizer.py) lowercases and splits words, then maps them to IDs. Unknown words and IDs raise errors. This makes vocabulary lookup easy to inspect, but loses capitalization and original spacing. Phase 14 uses Qwen's tokenizer and passes sampling settings to the scheduler.

**Interview question — Why use a second tokenizer for Qwen?** Each model embedding row corresponds to a specific token ID learned during training. Our word IDs have different meanings. Qwen needs its matching tokenizer.

### Phase 3 — Load pretrained weights

[ModelLoader](app/model_loader.py) loads Qwen/Qwen2.5-0.5B-Instruct and its tokenizer on CPU in float32, sets evaluation mode and clears both references on failure. CPU provides a baseline before Intel acceleration experiments.

The historical Day 3 run of [test_model_run.py](tests/test_model_run.py) reported 494,032,768 parameters and 151,665 tokenizer entries. This script checks loading and prints metadata. It does not generate a token. The weights alone require roughly 1.84 GiB at four bytes per parameter, before activations, caches and runtime overhead.

**Interview question — Is eval() enough for inference?** It changes training-sensitive layer behavior such as dropout. Gradient tracking is a separate concern. Use an inference context when implementing the forward pass.

### Target request path

1. Validate the prompt and generation limits, assign an ID and apply admission limits.
2. Tokenize using Qwen's vocabulary and queue the request.
3. Select a batch that fits the available compute and KV cache budget.
4. Process the prompt once (prefill), then decode successive tokens using cached keys and values.
5. Stream output, stop on completion or cancellation, release memory and record metrics.

The first integrated milestone is to submit two prompts, generate text for each and return each result to the correct caller.

## Phase 4 experiment log

### Experiment 1 — How much latency comes from waiting?

Run the following from the repository root in PowerShell using the existing Windows virtual environment.

```powershell
.\.venv\Scripts\python.exe -m experiments.concurrency.baseline
.\.venv\Scripts\python.exe -m pytest -q tests/test_scheduler.py tests/test_tokenizer.py tests/test_concurrency_baseline.py
```

For a fresh environment, [requirements.txt](requirements.txt) includes model, serving and test dependencies.

**Setup.** The [benchmark](experiments/concurrency/baseline.py) preloads A, B and C with simulated waits of 300, 50 and 100 ms. All share one arrival timestamp. The sequential run calls each task directly. The threaded run uses three ThreadPoolExecutor workers. The submitting thread drains the FIFO in both cases.

**Measurement.** A monotonic performance counter measures elapsed time including waits. Queue construction is excluded. Thread startup is included. Results appear in submission order, so the burst ends at the maximum finish time across all requests.

| Metric | Calculation |
|---|---|
| Wait | Start minus arrival, including dispatch overhead |
| Service | Finish minus start |
| Latency | Wait plus service |
| Burst throughput | Completed requests divided by seconds until the last completion |

**Recorded run.** Windows, Python 3.13.14, Intel Core Ultra 7 155H, 16 physical cores and 22 logical processors. All times below are milliseconds.

| Request | Sequential wait | Service | Latency | Threaded wait | Service | Latency |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.0 | 300.4 | 300.4 | 0.3 | 300.3 | 300.6 |
| B | 300.4 | 50.3 | 350.7 | 0.5 | 50.3 | 50.8 |
| C | 350.7 | 100.3 | 451.0 | 0.5 | 100.2 | 100.7 |

| Metric | Sequential | Three workers |
|---|---:|---:|
| Burst duration | 451.0 ms | 300.6 ms |
| Mean latency | 367.4 ms | 150.7 ms |
| Throughput | 6.65 requests/s | 9.98 requests/s |

**Interpretation.** B spent about 50 ms in service in both runs. Its latency fell by almost 300 ms because it could start while A waited. This illustrates head-of-line blocking. The longest task sets a 300 ms lower bound on the burst, so ideal speedup for these indivisible tasks is 450 / 300 = 1.5×.

**Limits.** Sleep releases the GIL on standard CPython. These results show that waits overlap. A single three-request burst cannot establish sustained throughput, tail latency or Qwen speedup. Native PyTorch operations can use their own worker threads. Additional request threads may compete for cores and memory bandwidth.

**Verification.** The recorded run passed 11 tests across the [queue](tests/test_scheduler.py), [tokenizer](tests/test_tokenizer.py) and [concurrency](tests/test_concurrency_baseline.py) suites. A fake clock verifies exact wait calculations. A barrier requires both workers to arrive before either can proceed, avoiding a fragile timing threshold. Empty input and invalid worker counts are covered.

### Experiment 2 — Can threads speed up CPU work?

1. **Fix the workload.** [Python](experiments/concurrency/cpu_bound.py) reuses the burst harness. [C++](cpp/experiments/cpu_bound.cpp) runs the same trial division algorithm. Divide [0, 500000) into 16 disjoint ranges regardless of worker count. A composite number has a factor at most its square root, so testing stops when the divisor squared exceeds the candidate. This simple kernel keeps computation visible.
2. **Control shared state.** Each task counts locally and writes one distinct result slot. Python waits for the executor and C++ waits at the end of the parallel region before reading results. Concurrent increments of one ordinary C++ counter would be a data race with undefined behavior. A lock on every prime would serialize frequent updates.
3. **Schedule the work.** Larger candidates can require more divisions. OpenMP's dynamic schedule assigns a new chunk to a free worker. Smaller chunks improve balance at the cost of more dispatch operations. The runtime manages workers for this experiment.
4. **Check correctness before timing conclusions.** Every timed run verified 41,538 primes and matched its language's single-worker counts per chunk. C++ checked actual team sizes. [Python tests](tests/test_cpu_bound.py) cover squares, boundaries and uneven splits. All 15 tests in the four listed suites passed.

#### Reading the C++ benchmark

Start at `main()`. The outer loop picks 1, 2 or 4 workers. The inner loop repeats that configuration five times. Inside the OpenMP loop, follow one chunk into `count_primes()`, then one number into `is_prime()`. For example, chunk 0 checks 0 through 31,249. Chunk 1 begins at 31,250.

After the parallel block, the main thread adds the 16 counts and checks them against the first one-worker run. After five runs it sorts the times, takes the middle value and divides the one-worker median by that value to calculate speedup.

The readability rewrite passed all 15 runs with 41,538 primes each. Median times were 120 ms (1 worker), 67 ms (2 workers) and 33 ms (4 workers). The earlier comparison below remains a separate measurement. Timing varies between runs.

#### Reproduce from the repository root

Use PowerShell with the existing Python 3.13 environment and MinGW on PATH. Run the benchmarks separately on an idle machine.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_scheduler.py tests/test_tokenizer.py tests/test_concurrency_baseline.py tests/test_cpu_bound.py
.\.venv\Scripts\python.exe -m experiments.concurrency.cpu_bound
New-Item -ItemType Directory -Force build | Out-Null
g++ -std=c++14 -O2 -Wall -Wextra -fopenmp -c cpp/experiments/cpu_bound.cpp -o build/cpu_bound.o
g++ build/cpu_bound.o -lgomp -o build/cpu_bound.exe
.\build\cpu_bound.exe
```

Local MinGW GCC 6.3.0 uses the Win32 thread model. The default OpenMP link requested a missing pthread import library, so the commands above link directly to the GNU OpenMP runtime. This compiler also failed the std::thread and std::mutex probes. The [C++ queue](docs/walkthrough.md#7-cpp-request-and-requestqueue) passed with portable LLVM-MinGW instead.

#### Recorded run on the same Intel CPU

Times are milliseconds, median [minimum, maximum] of five runs per configuration. Speedup divides the one-worker median by the current median within each language.

| Workers | CPython 3.13.14 | Speedup | C++ OpenMP | Speedup |
|---|---:|---:|---:|---:|
| 1 | 3986.27 [3839.41, 4089.45] | 1.00× | 114 [108, 123] | 1.00× |
| 2 | 4121.59 [3941.49, 4160.43] | 0.97× | 56 [54, 60] | 2.04× |
| 4 | 4355.86 [4138.87, 4539.13] | 0.92× | 29 [28, 34] | 3.93× |

**Interview question — Why did sleep scale while prime counting slowed down?** The Global Interpreter Lock protects CPython interpreter state. This run reported `sys._is_gil_enabled() == True`. Sleeping releases the lock. The trial division loop continuously needs it, so threads take turns executing Python bytecode. Scheduling, executor overhead and lock handoffs can add time. The measurements do not isolate those individual costs.

**Why compare speedups within each language?** Native OpenMP workers can execute arithmetic on multiple cores simultaneously. Compiled integer operations also have different costs from Python operations. Python timings include queue setup and pool teardown, with a fresh executor for each threaded run. OpenMP times the parallel region and can reuse runtime threads. Cold and warm startup costs were not measured separately. Small deviations such as 2.04× on two workers warrant more trials.

**InferX decision.** Keep C++ concurrency as a project component. Use a bounded C++ worker queue to study synchronization, backpressure and shutdown. Profile actual tokenization and model operations before wiring the pool into serving. PyTorch can release the GIL and use native threads internally. Extra workers could oversubscribe the CPU. These prime timings establish no Qwen throughput claim.

**Interview prediction — Will 100 threads run simultaneously on 22 logical processors?** The OS can schedule up to 22 hardware execution contexts at once on this machine. Other runnable threads wait for CPU time. On GIL-enabled CPython, only one thread at a time executes Python bytecode in a shared interpreter.

### Experiment 3 — Can two atomic operations lose an update?

[OpenMP example](cpp/experiments/lost_update.cpp) · [Hinglish dry run and build commands](docs/walkthrough.md#6-race-conditions-and-synchronization)

Two workers each incremented two counters starting at 10. A barrier forced both workers to read the first counter before either wrote back. Separate atomic reads and writes produced 11. One atomic increment per worker produced 12 on the second counter. Both checks passed. This demonstrates a logical error without introducing a C++ data race.

## Phase 4 progress

| Milestone | Status | Evidence or remaining work |
|---|---|---|
| Python concurrency and GIL | Complete | Compared simulated waits with CPU-bound prime counting |
| C++ OpenMP | Complete | Verified per-chunk results and 41,538 primes with 1, 2 and 4 workers |
| Race conditions and synchronization | Complete | Reproduced a lost update and verified the atomic fix |
| Thread-safe C++ FIFO | Complete | Four producers and four consumers removed 20,000 unique IDs exactly once in a local run |
| Blocking dequeue and bounded submission | Complete | Workers wait on a condition variable. Full and closed queues reject work. |
| Worker pool and shutdown | Complete | Verified idle shutdown, draining, repeated shutdown, overload and handler failure recovery |
| Python processes and asyncio | Complete | [Comparison](experiments/concurrency/compare.py) verified all 16 prime chunks and measured asynchronous waits |

[Pool verification](tests/test_thread_pool.cpp) recorded 20,000 unique tasks exactly once in 28.40 ms with four producers, four workers and 128 waiting slots. This single run includes startup, retries, bookkeeping and shutdown. It measures synthetic tasks only. The five Python suites below passed 17 tests.

One Windows run measured waits of 451.4 ms sequential, 301.4 ms threaded and 306.9 ms asyncio. Serial prime counting took 2055.23 ms. Fresh process pools with 1, 2 and 4 workers took 2566.07, 1454.20 and 1173.88 ms including startup and teardown. All returned 41,538 primes.

Use [LLVM-MinGW 20240619](https://github.com/mstorsjo/llvm-mingw/releases/tag/20240619) x86_64 UCRT unpacked under build for the worker pool. The local VS Code build task and IntelliSense configuration use this compiler. Both build and .vscode are ignored by Git. Keep assertions enabled for the test.

```powershell
.\build\llvm-mingw-20240619-ucrt-x86_64\bin\clang++.exe -std=c++14 -Wall -Wextra -static tests/test_thread_pool.cpp -o build/test_thread_pool.exe
.\build\test_thread_pool.exe
.\.venv\Scripts\python.exe -m experiments.concurrency.compare
.\.venv\Scripts\python.exe -m pytest -q tests/test_compare.py tests/test_scheduler.py tests/test_tokenizer.py tests/test_concurrency_baseline.py tests/test_cpu_bound.py
```

## Milestone roadmap

| Phase | Work | Evidence of completion |
|---|---|---|
| 1–3 | Foundations, validation and model loading | Queue, tokenizer and API validation covered. Model load recorded. |
| 4 | Concurrency, synchronization, processes, asyncio and C++ thread pool | Compare workloads, reproduce and fix a race, verify bounded submission and graceful shutdown |
| 5–6 | Transformer and uncached greedy generation | Offline text, reference comparison and stopping tests passed |
| 7 | Sampling | Temperature, top-k and top-p verified |
| 8 | KV cache | Cached logits, greedy and seeded IDs verified and CPU latency measured |
| 9 | Paged allocation | Block reclamation, reuse and Phase 8 parity verified |
| 10 | Prefix reuse | Shared ownership, cleanup, eviction and suffix parity verified |
| 11 | Request scheduling | Interleaved generation, KV reservations, cleanup and latency verified |
| 12 | Continuous batching | Variable histories, batched decode, dynamic membership and sampling parity verified |
| 12.5 | Mixed batching | Chunked prefill, token budgets, packed attention and late-arrival performance verified |
| 13 | Python and C++ integration | Profiled mixed inference and verified opt-in C++ RMSNorm parity and overhead |
| 14 | API compatibility and serving | Text and chat completions, validation, concurrent requests and offline HTTP parity |
| 15 | Streaming, cancellation and backpressure | Verified SSE parity, overload, disconnects, shutdown and KV reclamation |
| 16 | CPU weight-only INT8 | Verified memory, latency, quality probes and streaming |
| 17 | Intel GPU and NPU feasibility | Verified offline Qwen on Arc and AI Boost against FP32 and INT8 CPU controls |
| 18 | Inference metrics | JSON snapshots, streaming, overload, disconnect and cache recovery |
| 19 | Next.js dashboard | Verified live Qwen metrics, browser controls, failure recovery and responsive layout |
| 20 | Performance benchmarking | Verified generation parity, streaming load, overload, latency, memory and metrics polling across three rounds |
| 21–22 | Deployment, CI and final review | Reproduce the service and tests from a clean checkout and review limitations |

Potential follow-ups include speculative decoding, chunked prefill, SIMD, custom kernels and distributed serving. Prioritize them when profiling identifies a specific bottleneck.

## Keeping the guide current

When changing code, update the [walkthrough](docs/walkthrough.md) in the same change. Check the line references against the current source, follow one concrete input through the program, and label example values separately from observed results.

Update this file alongside each milestone. Move the checkpoint, link the code, explain the problem and alternatives, record commands and measured results, and identify what remains unverified. Include an interview question that tests the decision. Keep earlier measurements with their workload and hardware so future comparisons remain meaningful.
