# Native CPU experiments

[Project overview](../README.md) · [Build instructions](../docs/engineering-log.md#reproduce-phase-13-on-windows-x64) · [Profiling results](../docs/walkthrough.md#22-phase-13-python-and-c-integration)

The default HTTP service runs with PyTorch. These C++ experiments isolate concurrency, block ownership and the cost of calling a native normalization kernel from Python.

| Component | Question | Verification |
|---|---|---|
| [Request queue](request_queue.h) and [worker pool](thread_pool.h) | How should workers wait and shut down safely? | [Thread pool tests](../tests/test_thread_pool.cpp) |
| [Block allocator](block_allocator.h) | How can a fixed pool reclaim reusable blocks? | [Allocator tests](../tests/test_block_allocator.cpp) |
| [RMSNorm](rms.cpp) | What does an explicit native call cost? | [Python binding](../app/rmsnorm.py) · [Parity tests](../tests/test_native_rms.py) |
| [OpenMP benchmark](experiments/cpu_bound.cpp) | How does parallelism affect a CPU-bound workload? | [Measurements](../docs/engineering-log.md#phase-4-experiment-log) |

The [Windows build script](build_rms.ps1) accepts a compiler path through `-Compiler` and writes the DLL under `build/`. The [lost-update demonstration](experiments/lost_update.cpp) illustrates why individual atomic operations do not guarantee a correct multi-step update.
