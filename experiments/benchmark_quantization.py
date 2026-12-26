"""Run once per precision in a fresh process."""
import argparse
from statistics import median
from time import perf_counter

import psutil
import torch

from app.model_loader import ModelLoader
from app.quantization import Int8Linear
from app.transformer import forward_logits, greedy_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", choices=["fp32", "int8"])
    loader = ModelLoader(precision=parser.parse_args().precision)
    if not loader.load_model():
        raise SystemExit(1)
    measure(loader.model, loader.tokenizer)


@torch.inference_mode()
def measure(model, tokenizer):
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    mask = torch.ones_like(ids)

    def run():
        stamps = [perf_counter()]
        output = greedy_ids(model, ids, mask, 8, [], use_cache=True,
                            on_token=lambda _: stamps.append(perf_counter()))
        return output, [(stamps[i] - stamps[0]) * 1000 for i in (1, -1)]

    expected, _ = run()
    times = []
    for _ in range(5):
        output, elapsed = run()
        assert output == expected
        times.append(elapsed)
    print("IDs", expected, repr(tokenizer.decode(expected)))
    print("median first/total ms", list(map(median, zip(*times))))
    print("warm RSS MiB", psutil.Process().memory_info().rss / 2**20)
    size = sum(p.nbytes for p in model.parameters())
    packed = [m for m in model.modules() if isinstance(m, Int8Linear)]
    size += sum(b.nbytes for m in packed for b in m.buffers())
    print("INT8 layers", len(packed), "logical MiB", size / 2**20)

    losses, predictions = [], []
    for sentence in ("The capital of France is Paris.",
                     "Water freezes at zero degrees Celsius.",
                     "A triangle has three sides.",
                     "Python lists can store multiple values."):
        x = tokenizer(sentence, return_tensors="pt").input_ids
        logits = forward_logits(model, x, torch.ones_like(x))[0, :-1]
        losses.append(torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none"))
        predictions.extend(logits.argmax(-1).tolist())
    print("teacher-forced top IDs", predictions)
    print("mean NLL", torch.cat(losses).mean().item())


if __name__ == "__main__":
    main()
