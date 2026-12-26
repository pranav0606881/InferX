"""Offline Intel feasibility and matched CPU controls."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from transformers import AutoTokenizer

from app.intel import IR, WIDTH, IntelLogits, StaticQwen, export, verify_device
from app.model_loader import ModelLoader

PROMPT = "The capital of France is"


def probe(core, target):
    import openvino as ov
    op = ov.opset13
    x = op.parameter([1, 64], np.float32)
    weights = op.constant(np.eye(64, dtype=np.float32) * 2)
    graph = ov.Model([op.matmul(x, weights, False, False)], [x])
    compiled = core.compile_model(graph, target)
    data = np.arange(64, dtype=np.float32)[None]
    np.testing.assert_allclose(compiled([data])[0], data * 2)
    devices = compiled.get_property("EXECUTION_DEVICES")
    verify_device(target, devices)
    print(devices, core.get_property(target, "FULL_DEVICE_NAME"), "matmul passed")


def generate(logits, prompt, count):
    if not prompt or count < 1 or len(prompt) + count - 1 > WIDTH:
        raise ValueError("Need nonempty prompt, positive count and prompt + count <= 17")
    ids = list(prompt)
    start = perf_counter()
    for step in range(count):
        ids.append(logits(ids)[-1].argmax().item())
        if step == 0:
            first = perf_counter()
    return ids[len(prompt):], ((first - start)*1000, (perf_counter() - start)*1000)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export", "probe", "GPU", "NPU", "fp32", "int8"])
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--once", action="store_true", help="Generate once without benchmarking")
    args = parser.parse_args()
    if args.mode == "export":
        with torch.inference_mode(False):
            export()
        return
    if args.mode in ("fp32", "int8"):
        loader = ModelLoader(precision=args.mode)
        if not loader.load_model():
            raise SystemExit(1)
        tokenizer = loader.tokenizer
        model = StaticQwen(loader.model)

        def logits(ids):
            padded = torch.zeros(1, WIDTH, dtype=torch.int32)
            padded[0, :len(ids)] = torch.tensor(ids)
            return model(padded)[0, :len(ids)]
    else:
        import openvino as ov
        core = ov.Core()
        print(ov.__version__, core.available_devices)
        if args.mode == "probe":
            failed = False
            for target in ("GPU", "NPU"):
                try:
                    probe(core, target)
                except Exception as error:
                    print(target, error)
                    failed = True
            raise SystemExit(int(failed))
        tokenizer = AutoTokenizer.from_pretrained(ModelLoader.MODEL_NAME, local_files_only=True)
        start = perf_counter()
        logits = IntelLogits(core, args.mode)
        print("compile seconds", perf_counter() - start, "IR MiB",
              IR.with_suffix(".bin").stat().st_size / 2**20)

    prompt = tokenizer.encode(args.prompt)
    expected, _ = generate(logits, prompt, args.tokens)
    print(expected, repr(tokenizer.decode(expected)))
    if args.once:
        return
    times = []
    for _ in range(5):
        ids, elapsed = generate(logits, prompt, args.tokens)
        if ids != expected:
            raise RuntimeError(f"Unstable IDs {ids}")
        times.append(elapsed)
    print("median first/total ms", list(map(median, zip(*times))))
    print("warm RSS MiB", psutil.Process().memory_info().rss / 2**20)
    losses, predictions = [], []
    for sentence in ("The capital of France is Paris.",
                     "Water freezes at zero degrees Celsius.",
                     "A triangle has three sides.",
                     "Python lists can store multiple values."):
        ids = tokenizer.encode(sentence)
        scores = logits(ids)[:-1]
        predictions.extend(scores.argmax(-1).tolist())
        losses.append(torch.nn.functional.cross_entropy(
            scores, torch.tensor(ids[1:]), reduction="none"))
    print("teacher-forced top IDs", predictions)
    print("mean NLL", torch.cat(losses).mean().item())


if __name__ == "__main__":
    main()
