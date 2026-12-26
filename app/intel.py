"""Optional static, single-request OpenVINO backend."""
from pathlib import Path

import numpy as np
import torch

from app.transformer import forward_logits

WIDTH = 16
IR = Path("build/qwen16.xml")


class StaticQwen(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        return forward_logits(self.model, ids, torch.ones_like(ids))


def export():
    import openvino as ov
    from app.model_loader import ModelLoader

    loader = ModelLoader()
    if not loader.load_model():
        raise RuntimeError("Qwen load failed")
    example = torch.zeros(1, WIDTH, dtype=torch.int32)
    graph = ov.convert_model(StaticQwen(loader.model).eval(),
                             example_input=example, input=[list(example.shape)])
    IR.parent.mkdir(exist_ok=True)
    ov.save_model(graph, str(IR), compress_to_fp16=True)


def verify_device(target, devices):
    if target not in ("GPU", "NPU") or not devices or any(
        d.split(".")[0] != target for d in devices
    ):
        raise RuntimeError(f"Requested {target}, execution devices {devices}")


class IntelLogits:
    def __init__(self, core, target):
        self.compiled = core.compile_model(str(IR), target)
        devices = self.compiled.get_property("EXECUTION_DEVICES")
        verify_device(target, devices)
        print("execution devices", devices)

    def __call__(self, ids):
        if not 1 <= len(ids) <= WIDTH:
            raise ValueError(f"Expected 1..{WIDTH} input tokens")
        padded = np.zeros((1, WIDTH), dtype=np.int32)
        padded[0, :len(ids)] = ids
        scores = self.compiled([padded])[0][0, :len(ids)]
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite logits")
        return torch.from_numpy(scores).float()
