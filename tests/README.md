# Verification guide

[CI workflow](../.github/workflows/ci.yml) · [Docker integration](../experiments/smoke_compose.py) · [Native tests](../cpp/README.md)

## Python suite

Run from the repository root in PowerShell. Skip environment creation if the project environment already exists.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $py -m pytest -q -rs
```

The suite uses small local model configurations. The optional [native RMSNorm tests](test_native_rms.py) require a Windows DLL. Use the skip summary to distinguish unavailable native coverage from failed assertions.

| Risk | Coverage |
|---|---|
| Changed token output or cache state | [Transformer](test_transformer.py) · [Cache](test_cache.py) · [Sampling](test_sampling.py) |
| Unfair scheduling or incorrect batching | [Decode scheduler](test_decode_scheduler.py) · [Token scheduler](test_token_scheduler.py) |
| Disconnects, overload, shutdown and stream errors | [HTTP lifecycle](test_api.py) · [Metrics](test_metrics.py) |
| Incorrect performance claims | [Benchmark arithmetic and report regeneration](test_benchmark_serving.py) |

## End-to-end checks

- **Browser** — Follow the [dashboard setup](../dashboard/README.md) to build and test the UI. With Edge and cached Qwen available, run `& $py -m experiments.smoke_dashboard` from the root for a live inference check.
- **Containers** — Start [Compose](../README.md#run-locally). The commands below replace the current load-test snapshot with one result. The check expects that exact workload.

```powershell
& $py load_test.py --requests 1 --workers 1 --max-tokens 4
& $py -m experiments.smoke_compose
```

CI creates a [tiny untrained model](../experiments/ci_model.py) for service checks. Its output validates the protocol only. Use trained weights for quality or performance measurements.
