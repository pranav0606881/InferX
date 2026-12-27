# Performance experiments

[Published report](../docs/benchmarks/phase20.md) · [Raw trials](../docs/benchmarks/phase20.json) · [Methodology](../docs/walkthrough.md#29-phase-20-inference-performance-benchmarks)

## Reproduce the serving benchmark

Use the [Python environment](../tests/README.md) with Qwen cached locally. Run this from the repository root, separately from tests and other CPU-heavy work. The runner starts and stops its own loopback server.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:INFERX_PRECISION = "fp32"
$py = ".\.venv\Scripts\python.exe"
& $py -m experiments.benchmark_serving --repeats 3 --output build/serving.json
& $py -m experiments.report_serving build/serving.json
```

The second command writes Markdown beside the JSON. To review the published measurements without loading Qwen, open the linked report and compare its tables with [the calculation code](report_serving.py).

## Choose an experiment

| Question | Entry point |
|---|---|
| When does caching pay off? | [Generation](benchmark_generation.py) · [Shared prefixes](benchmark_prefix.py) |
| How does scheduling affect latency? | [Scheduling](benchmark_scheduler.py) · [Mixed batches](benchmark_mixed.py) |
| What changes with different compute paths? | [INT8](benchmark_quantization.py) · [Native kernel](benchmark_native.py) · [Intel devices](benchmark_intel.py) |
| What does a client experience? | [HTTP benchmark](benchmark_serving.py) · [Interactive load client](../load_test.py) |

Report the model revision, precision, thread count, prompt length, output limit, concurrency and failures alongside throughput. Client time to first visible text can differ from engine time to first token because some tokens do not yet form displayable text.
