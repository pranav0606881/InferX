import numpy as np
import pytest
import torch

from app.intel import IntelLogits, StaticQwen, WIDTH, verify_device
from experiments.benchmark_intel import generate
from tests.test_cache import model


def test_causal_padding(model):
    graph = StaticQwen(model)
    ids = torch.tensor([[2, 3]], dtype=torch.int32)
    padded = torch.tensor([[2, 3, 0, 0]], dtype=torch.int32)
    torch.testing.assert_close(graph(ids), graph(padded)[:, :2])


@pytest.mark.parametrize("devices", [[], ["CPU"], ["GPU.0", "CPU"], ["NPU.0"]])
def test_reject_fallback(devices):
    with pytest.raises(RuntimeError):
        verify_device("GPU", devices)


def test_device_generation():
    class Compiled:
        def get_property(self, key):
            assert key == "EXECUTION_DEVICES"
            return ["NPU.0"]

        def __call__(self, inputs):
            ids, = inputs
            assert ids.shape == (1, WIDTH) and ids.dtype == np.int32
            return [np.eye(4, dtype=np.float32)[ids + 1]]

    class Core:
        def compile_model(self, path, target):
            assert target == "NPU"
            return Compiled()

    logits = IntelLogits(Core(), "NPU")
    assert generate(logits, [1], 2)[0] == [2, 3]
    assert generate(logits, [1] * WIDTH, 1)[0] == [2]
    with pytest.raises(ValueError):
        generate(logits, [1] * WIDTH, 2)
    with pytest.raises(ValueError):
        logits([])
