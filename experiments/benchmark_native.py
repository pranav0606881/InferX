"""Paired Phase 12.5 and Phase 13 comparison."""
import cProfile
from contextlib import nullcontext
from statistics import median
from timeit import repeat

import torch

from app.rmsnorm import native_rms, rms_norm
from experiments.benchmark_mixed import ModelLoader, generate_ids, run


def micros(call):
    call()
    return median(repeat(call, number=1000, repeat=5)) * 1000


@torch.inference_mode()
def micro():
    for rows in (1, 33):
        x, w = torch.randn(1, rows, 896), torch.randn(896)

        def call():
            return rms_norm(x, w, 1e-6)

        ref = call()
        base = micros(call)
        with native_rms() as fn:
            torch.testing.assert_close(call(), ref)
            wrapped = micros(call)
            out = torch.empty_like(x)
            args = (x.data_ptr(), w.data_ptr(), out.data_ptr(), rows, 896, 1e-6)
            raw = micros(lambda: fn(*args))
            invalid = micros(lambda: fn(None, *args[1:]))
            print(rows, "us reference/wrapped/raw/null rejection", base, wrapped, raw, invalid)


if __name__ == "__main__":
    micro()
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    model = loader.model
    jobs = []
    for prompt, limit in [("The capital of France is", 8),
                          ("Water flows downhill. " * 20 + "Why?", 3)]:
        data = loader.tokenizer(prompt, return_tensors="pt")
        jobs.append((data.input_ids, data.attention_mask, limit))
    expected = [generate_ids(model, ids, mask, n, [], use_cache=True) for ids, mask, n in jobs]
    print(torch.get_num_threads(), [x.size(1) for x, _, _ in jobs], expected)
    samples = {nullcontext: [], native_rms: []}
    for trial in range(7):
        for mode in (samples if trial % 2 == 0 else reversed(samples)):
            with mode():
                outputs, metrics = run(model, jobs, 32)
            assert outputs == expected
            if trial:
                samples[mode].append(metrics)
    for mode, rows in samples.items():
        print(mode.__name__, [round(r[3]) for r in rows],
              [round(median(c), 3) for c in zip(*rows)])
    cProfile.run("run(model, jobs, 32)", "build/phase13.prof")
